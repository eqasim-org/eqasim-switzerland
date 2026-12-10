"""Cache numeric saved itineraries independently of the assignment buffer."""

from scripts.monitoring import monitored
from sumo.functions.macro_scenario.assignment_native import index_paths
from sumo.functions.native.processing import configure_stage, source_token
from sumo.functions.source import source_digest


def configure(context):
    context.stage("sumo.macro_scenario.selected")
    context.stage("sumo.routing.assignment_paths")
    configure_stage(context, "buffer")


@monitored
def execute(context):

    # Decode and validate original itineraries once, using parallel C++ workers.

    return index_paths(context, context.stage("sumo.macro_scenario.selected"),
                       context.stage("sumo.routing.assignment_paths"))


def validate(context):
    return [source_digest("sumo.functions.macro_scenario.assignment_native"), source_token("buffer")]
