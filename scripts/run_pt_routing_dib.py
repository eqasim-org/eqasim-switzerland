"""Launch isolated PT calibration with routing parallelism owned by Slurm."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys

import yaml

# Direct script execution must resolve local pipeline modules from the repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synpp.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    config = settings["config"].copy()
    cores = int(os.environ["SLURM_CPUS_PER_TASK"])
    if cores < 1:
        raise ValueError("Slurm must allocate at least one core")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < cores:
        raise ValueError(f"Only {len(affinity)} CPU affinity entries for {cores} requested routing workers")
    config["threads"] = cores
    if config.get("pt_routing_dib_backend", "rust") != "rust":
        raise ValueError("This job launcher is configured for the Rust PT calibration")
    root = Path(settings["working_directory"]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / f"launch_{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(dict(
        job_id=os.environ["SLURM_JOB_ID"], threads=cores, cpu_affinity=affinity,
        config=str(args.config.resolve()), backend="rust", reference_rail_utility_per_hour=-1.), indent=2))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Starting PT calibration with %d routing threads and %d affinity CPUs", cores, len(affinity))
    result = run([{"descriptor": "calibration.pt_routing_dib.calibrate", "config": {}}],
                 config=config, working_directory=str(root))
    (root / "calibrated_pt_parameters.json").write_text(json.dumps(result[0], indent=2, allow_nan=False))
    logging.info("PT calibration completed; parameters saved under %s", root)


if __name__ == "__main__":
    main()
