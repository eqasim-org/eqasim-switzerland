"""Reuse saved road itineraries for optional buffered assignment selection."""

from scripts.monitoring import monitored
from sumo.functions.routing.paths import configure_paths, prepare_paths
from sumo.functions.source import source_digest


def configure(context):
    configure_paths(context, "sumo.macro_scenario.selected")


@monitored
def execute(context):

    # Complete paths for original trips before either spatial cut or upsampling.

    return prepare_paths(context, context.stage("sumo.macro_scenario.selected")["table"])


def validate(context):
    return source_digest("sumo.functions.routing.paths")
