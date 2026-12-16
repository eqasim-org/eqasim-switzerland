"""Match directional and two-way observations independently of simulated flow."""

from pathlib import Path

from analysis.sumo.counts import tools

from sumo import default


def configure(context):
    context.stage("analysis.sumo.counts.prepare")
    context.config("sumo_counts_search_radius", default.sumo_counts_search_radius)
    context.config("sumo_counts_angle_tolerance", default.sumo_counts_angle_tolerance)


def execute(context):

    # Audit every observation, leaving incomplete detector footprints unmatched.

    return tools.match(context)


def validate(context):
    import hashlib

    from analysis.sumo.counts import sensors
    from analysis.counts.cantons import ch_overrides
    return [hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (tools, sensors, ch_overrides)]
