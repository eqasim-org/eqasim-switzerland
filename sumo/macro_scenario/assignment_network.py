"""Cut the assignment network to the optional buffered region."""

from scripts.monitoring import monitored
from sumo import default
from sumo.functions.config import tools
from sumo.functions.cutter.tools import build_network, load_region
from sumo.functions.macro_scenario import assignment_area
from sumo.functions.scenario import modes
from sumo.functions.scenario.network.tools import read_location


def configure(context):
    assignment_area.configure(context)
    tools.configure_network(context)
    keep_full = context.config("sumo_assignment_keep_full_network", default.sumo_assignment_keep_full_network)
    if not isinstance(keep_full, bool):
        raise ValueError("sumo_assignment_keep_full_network must be boolean")
    if context.config("sumo_assignment_regional") and not keep_full:
        context.config("threads", volatile=True)
        modes.configure(context)
        context.stage("sumo.macro_scenario.assignment_region")
        context.stage("sumo.runtime.sumo")
        context.config("sumo_network_crs", default.sumo_network_crs)


@monitored
def execute(context):

    # Keep the nationwide network unchanged when regional assignment is disabled.

    network = tools.network_path(context)
    if not context.config("sumo_assignment_regional") or context.config("sumo_assignment_keep_full_network"):
        return {"network": network}

    # Preserve all permitted components; endpoint indexing checks mode reachability.

    region = context.stage("sumo.macro_scenario.assignment_region")
    polygon = load_region(region["source"], None, read_location(network), network_crs=context.config("sumo_network_crs"))
    return build_network(context, network, polygon, keep_outside=False,
                         components="all", whole_edges=True)


def validate(context):
    from sumo.functions.source import source_digest

    return [source_digest(name) for name in (
        "sumo.functions.cutter.tools", "sumo.functions.scenario.network.tools",
        "sumo.functions.cutter.network_parallel",
    )]
