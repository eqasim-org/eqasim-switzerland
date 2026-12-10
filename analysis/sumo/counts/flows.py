"""Stream all-lane regional edge flows from a completed simulation."""

from pathlib import Path

from analysis.sumo.counts import tools


def configure(context):
    context.stage("analysis.sumo.counts.inputs")
    context.stage("analysis.sumo.counts.matching")
    context.config("sumo_counts_begin", 0.0)
    context.config("sumo_counts_end", 86400.0)


def execute(context):

    # Count edge entries and on-edge departures once, without sampling corrections.

    return tools.flows(context)


def validate(context):
    import hashlib

    return hashlib.sha256(Path(tools.__file__).read_bytes()).hexdigest()
