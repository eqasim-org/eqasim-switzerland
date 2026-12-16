"""Retain whole loaded network links that intersect the simulation region."""

from sumo import default
from sumo.functions.config.tools import positive
from sumo.functions.cutter.tools import build_network, read_region
from scripts.monitoring import monitored
from sumo.functions.scenario import modes


def configure(context):
    modes.configure(context)
    context.stage("sumo.macro_scenario")
    context.stage("sumo.micro_scenario.region")
    context.stage("sumo.runtime.sumo")
    context.config("threads", volatile=True)
    context.config("sumo_cutter_components", default.sumo_cutter_components)
    context.config("sumo_cutter_min_edge_length", default.sumo_cutter_min_edge_length)
    context.config("sumo_simulation_model", default.sumo_simulation_model)


@monitored
def execute(context):

    # Keep intersecting links whole and retain a connected component by default.

    loaded = context.stage("sumo.macro_scenario")
    region = read_region(context.stage("sumo.micro_scenario.region"))
    return build_network(
        context,
        loaded["network"],
        region,
        keep_outside=False,
        whole_edges=True,
        remove_internal_links=context.config("sumo_simulation_model") == "mesoscopic",
        components=context.config("sumo_cutter_components"),
        minimum_length=positive(
            context.config("sumo_cutter_min_edge_length"), "sumo_cutter_min_edge_length"
        ),
    )


def validate(context):
    from sumo.functions.source import source_digest

    return [source_digest(name) for name in (
        "sumo.functions.cutter.tools", "sumo.functions.cutter.network_parallel",
    )]
