"""Compare a completed regional SUMO simulation with observed traffic counts."""

from pathlib import Path

from analysis.sumo.counts import map as counts_map, report, tools
from analysis.counts.matching import plots

from sumo import default


def configure(context):
    context.stage("analysis.sumo.counts.inputs")
    context.stage("analysis.sumo.counts.prepare")
    context.stage("analysis.sumo.counts.matching")
    context.stage("analysis.sumo.counts.flows")
    context.config("output_path")
    context.config("output_id")
    context.config("sumo_region_layer", default.sumo_region_layer)
    context.config("sumo_counts_min_daily_flow", default.sumo_counts_min_daily_flow)


def execute(context):

    # Export reproducible matching audits, comparisons, figures and a local map.

    return report.generate(context)


def validate(context):
    import hashlib

    return [
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (tools, report, counts_map, plots)
    ] + [
        hashlib.sha256(Path(plots.__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("geh_curve.js", "geh_curve.html.template")
    ]
