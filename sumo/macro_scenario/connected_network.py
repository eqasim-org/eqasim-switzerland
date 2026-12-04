"""Cache mode-specific endpoint reachability on the full assignment network."""

from sumo.functions.config import tools
from scripts.monitoring import monitored
from sumo.functions.scenario import modes
from sumo.functions.scenario.network import mapping


def configure(context):
    tools.configure_network(context)
    modes.configure(context)
    context.config("sumo_region_geometry", None)
    if context.config("sumo_region_geometry") is not None:
        context.stage("sumo.macro_scenario.assignment_network")


@monitored
def execute(context):

    # Index the exact network that native assignment will use, with intact links.

    network = (
        context.stage("sumo.macro_scenario.assignment_network")["network"]
        if context.config("sumo_region_geometry") is not None
        else tools.network_path(context)
    )
    classes = modes.vehicle_classes(modes.selected(context.config("sumo_modes")))

    # Cache compact columnar endpoint masks instead of a pickled network graph.

    return mapping.build_index(network, context.path(), classes)


def validate(context):
    from sumo.functions.source import source_digest

    return [source_digest(name) for name in (
        "sumo.functions.scenario.network.mapping",
        "sumo.functions.scenario.network.mapping_batch",
        "sumo.functions.parallel",
    )]
