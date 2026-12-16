"""Stream all-lane regional edge flows from a completed simulation."""

from pathlib import Path

from analysis.sumo.counts import tools

from sumo import default


def configure(context):
    context.stage("analysis.sumo.counts.inputs")
    context.stage("analysis.sumo.counts.matching")
    context.config("sumo_counts_begin", default.sumo_counts_begin)
    context.config("sumo_counts_end", default.sumo_counts_end)


def execute(context):

    # Count edge entries and on-edge departures once, without sampling corrections.

    return tools.flows(context)


def validate(context):
    import hashlib

    return hashlib.sha256(Path(tools.__file__).read_bytes()).hexdigest()
