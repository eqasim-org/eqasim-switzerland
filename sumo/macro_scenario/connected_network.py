"""Cache mode-specific endpoint reachability on the full assignment network."""

from scripts.monitoring import monitored
from sumo.functions.scenario import modes
from sumo.functions.scenario.network import mapping


def configure(context):
    context.stage("sumo.macro_scenario.calibrated_network")
    modes.configure(context)


@monitored
def execute(context):

    # Index the exact network that native assignment will use, with intact links.

    network = context.stage("sumo.macro_scenario.calibrated_network")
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
