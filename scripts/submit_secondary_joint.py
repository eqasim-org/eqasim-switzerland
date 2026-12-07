"""Bootstrap isolated NN caches from read-only population inputs and submit joint runs."""

import argparse
from datetime import datetime, timezone
import json
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIX = "synthesis.population.spatial.secondary_nn."
FRESH = {
    "synthesis.population.destinations",
    "synthesis.population.destinations_opening_hours",
    "data.osm.secondary_features",
}


def cached_files(source):
    return {
        path.stem: path
        for path in source.glob("*.p")
        if (source / (path.stem + ".cache")).is_dir()
    }


def bootstrap(source, target, settings, required, write=True):
    from synpp.pipeline import process_stages

    definitions = [dict(descriptor=name, config={}, downstream=[]) for name in required]
    registry = process_stages(definitions, settings["config"])
    source_meta = json.loads((source / "pipeline.json").read_text())
    files = cached_files(source)
    by_name = {}
    for key, path in files.items():
        by_name.setdefault(key.split("__")[0], []).append(key)
    executing = set()
    chosen = {}

    def visit(key):
        if key in executing or key in chosen:
            return
        stage = registry[key]
        name = stage["wrapper"].name
        candidates = by_name.get(name, [])
        if (
            name in required
            or name.startswith(PREFIX)
            or name in FRESH
            or not candidates
        ):
            executing.add(key)
            for dependency in stage["dependencies"]:
                visit(dependency)
        else:
            chosen[key] = (
                key
                if key in files
                else max(candidates, key=lambda k: files[k].stat().st_mtime_ns)
            )

    for key, stage in registry.items():
        if "required-index" in stage:
            visit(key)
    names = sorted({registry[key]["wrapper"].name for key in executing})
    # Never rebuild a population or a transport simulation as a side effect of this experiment.
    forbidden = [
        name
        for name in names
        if (
            name.startswith(("matsim.", "sumo.", "mode_choice."))
            or (
                name.startswith("synthesis.population.")
                and not name.startswith(PREFIX)
                and name not in FRESH
                and name != "synthesis.population.spatial.secondary.locations"
            )
        )
    ]
    if forbidden:
        raise ValueError(
            "Missing cached population prerequisite(s): " + ", ".join(forbidden)
        )
    # Freeze consumed boundaries so fresh NN destinations cannot invalidate cached primary locations.
    from scripts.run_secondary_joint import frozen_inputs, check_registry

    frozen_names = sorted({registry[key]["wrapper"].name for key in chosen})
    with frozen_inputs(frozen_names):
        planned_registry = process_stages(
            [dict(descriptor=name, config={}, downstream=[]) for name in names],
            settings["config"],
        )
        check_registry(planned_registry, names)
    plan = dict(
        executing=names,
        reused={registry[k]["wrapper"].name: v for k, v in chosen.items()},
        read_only_source=str(source),
    )
    if not write:
        return plan
    target.mkdir(parents=True, exist_ok=True)
    if (target / "pipeline.json").exists():
        raise ValueError("Use a fresh NN working directory: " + str(target))
    metadata = {}
    # Restore orphaned metadata in the isolated copy only; source pipeline.json is never edited.
    stage_by_name = {stage["wrapper"].name: stage for stage in registry.values()}
    for key, path in files.items():
        name = key.split("__")[0]
        if name in names or name.startswith(PREFIX):
            continue
        for suffix in [".p", ".cache"]:
            os.symlink(source / (key + suffix), target / (key + suffix))
        item = dict(source_meta.get(key, {}))
        item.setdefault(
            "config", stage_by_name.get(name, {}).get("config", settings["config"])
        )
        item.setdefault("updated", path.stat().st_mtime)
        item.setdefault("dependencies", [])
        item["debug_source_path"] = str(path)
        metadata[key] = item
    # Direct boundary metadata is sufficient to reconstruct every consumed upstream input.
    for expected, actual in chosen.items():
        if actual not in metadata:
            raise ValueError("Boundary excluded by bootstrap: " + actual)
    (target / "pipeline.json").write_text(json.dumps(metadata, indent=2, default=str))
    (target / "pipeline.json").chmod(0o600)
    settings["run"] = names
    settings["debug"] = True
    settings["secondary_nn_frozen_inputs"] = frozen_names
    return plan


def snapshot_inputs(source, target, names):
    """Copy consumed pickles before concurrent source runs can replace or truncate them."""
    target.mkdir(parents=True)
    files = cached_files(source)
    metadata = json.loads((source / "pipeline.json").read_text())
    copied = {}
    for key, path in files.items():
        if key.split("__")[0] not in names:
            continue
        before = path.stat()
        shutil.copy2(path, target / path.name)
        shutil.copytree(
            source / (key + ".cache"), target / (key + ".cache"), symlinks=True
        )
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Source artifact changed during snapshot: " + str(path))
        copied[key] = dict(
            path=str(path), size_bytes=before.st_size, mtime_ns=before.st_mtime_ns
        )
        # The business stage returns small filenames, unlike the in-memory population tables.
        if key.startswith("data.osm.businesses__"):
            with (target / path.name).open("rb") as stream:
                value = pickle.load(stream)
            value = {
                name: str(target / Path(item).relative_to(source))
                if isinstance(item, str) and item.startswith(str(source) + "/")
                else item
                for name, item in value.items()
            }
            with (target / path.name).open("wb") as stream:
                pickle.dump(value, stream, protocol=4)
        print("Frozen input:", key, flush=True)
    for key, identity in copied.items():
        stat = (source / (key + ".p")).stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            identity["size_bytes"],
            identity["mtime_ns"],
        ):
            raise RuntimeError("Source changed while snapshot was built: " + key)
    (target / "pipeline.json").write_text(
        json.dumps(
            {key: item for key, item in metadata.items() if key in copied}, indent=2
        )
    )
    (target / "snapshot.json").write_text(json.dumps(copied, indent=2))
    return target


def reference_copy(source, directory, settings):
    files = cached_files(source)
    source_meta = json.loads((source / "pipeline.json").read_text())
    by_name = {}
    for key, path in files.items():
        by_name.setdefault(key.split("__")[0], []).append(key)
    selected = {
        max(keys, key=lambda key: files[key].stat().st_mtime_ns)
        for keys in by_name.values()
    }
    meta = {key: dict(value) for key, value in source_meta.items() if key in selected}
    directory.mkdir(parents=True, exist_ok=True)
    for key, path in files.items():
        for suffix in [".p", ".cache"]:
            os.symlink(source / (key + suffix), directory / (key + suffix))
        if key in selected and key not in meta:
            meta[key] = dict(
                updated=path.stat().st_mtime,
                dependencies=[],
                config=dict(settings["config"]),
                debug_source_path=str(path),
            )
    roots = [
        key
        for key in files
        if key.startswith("synthesis.population.spatial.secondary.locations__")
    ]
    if len(roots) != 1:
        raise ValueError("Need one completed RDA secondary reference")
    # This manifest explicitly records restored boundaries rather than claiming historical source hashes.
    meta = {
        key: value
        for key, value in meta.items()
        if not key.startswith("synthesis.population.spatial.locations__")
    }
    meta[roots[0]]["dependencies"] = {key: 0 for key in meta if key not in roots}
    meta[roots[0]]["config"] = dict(settings["config"], locations_algorithm="rda")
    meta[roots[0]]["debug"] = True
    (directory / "pipeline.json").write_text(json.dumps(meta, indent=2, default=str))
    (directory / "pipeline.json").chmod(0o600)
    result = dict(
        settings,
        working_directory=str(directory),
        run=["synthesis.population.spatial.secondary.locations"],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=ROOT / "config_dib_10.yml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load(args.base_config.read_text())
    source = Path(settings["working_directory"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "logs" / ("secondary_joint_" + stamp)
    directory.mkdir(parents=True)
    required = [
        PREFIX + "joint_model",
        PREFIX + "locations",
        "synthesis.population.spatial.secondary.locations",
    ]
    if not args.dry_run:
        preview = yaml.safe_load(args.base_config.read_text())
        preview["config"].update(
            locations_algorithm="nn", secondary_nn_joint_training=True
        )
        plan = bootstrap(
            source, source.parent / ("unused_" + stamp), preview, required, write=False
        )
        names = set(plan["reused"]) | {
            "synthesis.population.destinations",
            "synthesis.population.destinations_opening_hours",
            "synthesis.population.spatial.secondary.locations",
            "synthesis.population.spatial.secondary.locations_rda",
            "synthesis.population.spatial.secondary.distance_distributions",
        }
        source = snapshot_inputs(
            source, source.parent / ("cache_secondary_joint_inputs_" + stamp), names
        )
    jobs = []
    for distance, label in [(True, "distance"), (False, "no_distance")]:
        config = yaml.safe_load(args.base_config.read_text())
        target = source.parent / ("cache_secondary_joint_" + label + "_" + stamp)
        config.update(
            working_directory=str(target),
            flowchart_path=str(directory / (label + "_flowchart.json")),
        )
        config["config"].update(
            locations_algorithm="nn",
            secondary_nn_joint_training=True,
            secondary_nn_use_target_distance=distance,
            output_id="secondary_joint_" + label,
            secondary_nn_joint_torch_threads=4,
            secondary_nn_model_min_epochs=30,
            secondary_nn_joint_epochs=120,
        )
        plan = bootstrap(source, target, config, required)
        path = directory / ("config_nn_" + label + ".yml")
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        path.chmod(0o600)
        record = dict(config=str(path), plan=plan, label=label)
        print(label, "stages:", plan["executing"], flush=True)
        if not args.dry_run:
            threads = int(config["config"]["threads"])
            command = [
                "sbatch",
                "--parsable",
                "--job-name=secondary_joint_" + label,
                "--chdir=" + str(ROOT),
                "--cpus-per-task=" + str(threads),
                "--mem-per-cpu=5G",
                "--output=" + str(ROOT / "logs/%x_%j.log"),
                "--error=" + str(ROOT / "logs/%x_%j.log"),
                str(ROOT / "scripts/run_secondary_locations.sh"),
                str(ROOT),
                str(path),
                "--joint-snapshot",
            ]
            record["job_id"] = (
                subprocess.check_output(command, text=True, timeout=60)
                .strip()
                .split(";")[0]
            )
            print(label, "job:", record["job_id"], flush=True)
        jobs.append(record)
        (directory / "submissions.json").write_text(
            json.dumps(dict(created=stamp, runs=jobs), indent=2)
        )
    if not args.no_report:
        ref = reference_copy(source, directory / "rda_reference", settings)
        ref_path = directory / "config_rda_reference.yml"
        ref_path.write_text(yaml.safe_dump(ref, sort_keys=False))
        ref_path.chmod(0o600)
        if not args.dry_run:
            result = subprocess.check_output(
                [
                    "bash",
                    str(ROOT / "analysis/secondary locations/generate_report"),
                    "--slurm",
                    "--after-job",
                    ":".join(job["job_id"] for job in jobs),
                    "--configs",
                    str(ref_path),
                    *[job["config"] for job in jobs],
                ],
                text=True,
                timeout=60,
            ).strip()
            (directory / "report_submission.txt").write_text(result + "\n")
            print(result, flush=True)
    print("Manifest:", directory / "submissions.json", flush=True)


if __name__ == "__main__":
    main()
