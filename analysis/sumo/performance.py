"""Summarize completed simulation outputs and traffic-count agreement."""

import json
from pathlib import Path

from analysis.sumo import metrics

from sumo import default


def configure(context):
    context.stage("analysis.sumo.counts.inputs")
    context.stage("analysis.sumo.counts")
    context.config("output_path")
    context.config("output_id")
    context.config("sumo_counts_simulation_path", default.sumo_counts_simulation_path)


def execute(context):

    # Read exported simulation outputs and the existing count comparison.

    inputs = context.stage("analysis.sumo.counts.inputs")
    counts = context.stage("analysis.sumo.counts")
    result = metrics.collect(Path(inputs["config"]).parent, Path(counts["directory"]))

    # Cache compact metrics independently of the report and mode-share figures.

    path = Path(context.path()) / "performance.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def validate(context):
    from hashlib import sha256
    from scripts.monitoring.quality import sumo
    from analysis.sumo.counts.tools import file_tokens

    root = context.config("sumo_counts_simulation_path")
    root = Path(root).expanduser() if root else Path(context.config("output_path")) / str(context.config("output_id"))
    return [
        sha256(b"".join(Path(module.__file__).read_bytes() for module in (metrics, sumo))).hexdigest(),
        file_tokens(root / "results" / name for name in (
            "statistics.xml.gz", "tripinfo.xml.gz", "summary.xml.gz", "warnings.log"
        )),
    ]
