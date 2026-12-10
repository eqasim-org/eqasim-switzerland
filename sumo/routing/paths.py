"""Complete Swiss-crossing paths without changing anyone's mode choice."""

from scripts.monitoring import monitored
from sumo.functions.routing.paths import configure_paths, prepare_paths
from sumo.functions.routing.paths import reusable_routes, completed_routes, start_completion_server
from sumo.functions.source import source_digest


def configure(context):
    configure_paths(context, "sumo.macro_scenario.selected")


@monitored
def execute(context):

    # Reuse saved itineraries and route only missing Swiss-crossing requests.

    raw = context.stage("sumo.macro_scenario.selected")
    return prepare_paths(context, raw["crossing_table"])


def validate(context):
    return source_digest("sumo.functions.routing.paths")
