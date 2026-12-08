"""Resume/train in an existing NN cache on GPU, then assign on CPU and report."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_secondary_joint import frozen_inputs, check_registry

PREFIX = "synthesis.population.spatial.secondary_nn."


def focused_settings(base, required, produced=()):
    from synpp.pipeline import process_stages

    settings = yaml.safe_load(yaml.safe_dump(base))
    settings["run"] = required
    settings["debug"] = True
    registry = process_stages(
        [dict(descriptor=name, config={}, downstream=[]) for name in required],
        settings["config"],
    )
    executing = {
        key for key, stage in registry.items() if stage["wrapper"].name in required
    }
    boundaries = {
        dependency
        for key in executing
        for dependency in registry[key]["dependencies"]
        if dependency not in executing
    }
    frozen = sorted({registry[key]["wrapper"].name for key in boundaries})
    directory = Path(settings["working_directory"])
    for name in frozen:
        if name in produced:
            continue
        if not any(
            (directory / (file.stem + ".cache")).is_dir()
            for file in directory.glob(name + "*.p")
        ):
            raise ValueError("Missing complete cached prerequisite: " + name)
    settings["secondary_nn_frozen_inputs"] = frozen
    with frozen_inputs(frozen):
        check_registry(
            process_stages(
                [dict(descriptor=name, config={}, downstream=[]) for name in required],
                settings["config"],
            ),
            required,
        )
    return settings


def write_config(path, settings):
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    path.chmod(0o600)


def submit(command):
    return subprocess.check_output(command, text=True, timeout=60).strip().split(";")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--rda-config", type=Path)
    parser.add_argument("--no-distance-config", type=Path)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = yaml.safe_load(args.config.read_text())
    cache = Path(base["working_directory"])
    if not cache.is_dir():
        raise ValueError("The NN working directory must already exist")
    if not any(cache.glob(PREFIX + "joint_inputs*.p")):
        raise ValueError("Use a completed NN input cache, not the RDA cache")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "logs" / ("secondary_gpu_" + stamp)
    directory.mkdir(parents=True)
    base["config"].update(
        secondary_nn_joint_device="auto",
        secondary_nn_joint_resume=True,
        secondary_nn_joint_preload_arrays=True,
        secondary_nn_joint_head_lr_control=True,
    )
    training = focused_settings(base, [PREFIX + "joint_model"])
    training["config"].update(threads=8, secondary_nn_joint_torch_threads=4)
    training["flowchart_path"] = str(directory / "training_flowchart.json")
    assignment = focused_settings(
        base,
        [PREFIX + "locations", "synthesis.population.spatial.secondary.locations"],
        produced=[PREFIX + "joint_model"],
    )
    assignment["config"].update(
        threads=48,
        secondary_nn_inference_device="cpu",
        secondary_nn_assignment_torch_threads=2,
    )
    assignment["flowchart_path"] = str(directory / "assignment_flowchart.json")
    train_path = directory / "training.yml"
    assign_path = directory / "assignment.yml"
    write_config(train_path, training)
    write_config(assign_path, assignment)
    record = dict(
        working_directory=str(cache),
        training_config=str(train_path),
        assignment_config=str(assign_path),
        training_stages=training["run"],
        assignment_stages=assignment["run"],
        source_config=str(args.config.resolve()),
    )
    if not args.dry_run:
        common = [
            "sbatch",
            "--parsable",
            "--chdir=" + str(ROOT),
            "--output=" + str(ROOT / "logs/%x_%j.log"),
            "--error=" + str(ROOT / "logs/%x_%j.log"),
        ]
        gpu = submit(
            common
            + [
                "--job-name=secondary_gpu_training",
                "--mem-per-cpu=4G",
                str(ROOT / "scripts/run_secondary_cuda.sh"),
                str(ROOT),
                str(train_path),
            ]
        )
        record["training_job"] = gpu
        (directory / "submission.json").write_text(json.dumps(record, indent=2))
        cpu = submit(
            common
            + [
                "--dependency=afterok:" + gpu,
                "--job-name=secondary_cpu_assignment",
                "--cpus-per-task=48",
                "--mem-per-cpu=5G",
                "--time=04:00:00",
                str(ROOT / "scripts/run_secondary_locations.sh"),
                str(ROOT),
                str(assign_path),
                "--joint-snapshot",
            ]
        )
        record["assignment_job"] = cpu
        (directory / "submission.json").write_text(json.dumps(record, indent=2))
        if args.rda_config and args.no_distance_config:
            output = args.report_output or ROOT / "analysis/secondary locations" / (
                "results_upper_distance_gpu_" + stamp
            )
            result = subprocess.check_output(
                [
                    "bash",
                    str(ROOT / "analysis/secondary locations/generate_report"),
                    "--slurm",
                    "--after-job",
                    cpu,
                    "--configs",
                    str(args.rda_config.resolve()),
                    str(assign_path),
                    str(args.no_distance_config.resolve()),
                    "--output",
                    str(output),
                ],
                text=True,
                timeout=60,
            ).strip()
            record.update(report_submission=result, report_directory=str(output))
    (directory / "submission.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
