"""Apply microscopic behavior to a copy of the existing regional routed demand."""

import json
from pathlib import Path

from scripts.monitoring import monitored
from sumo import default
from sumo.functions.micro_scenario.vehicles import DEFAULT_PARAMETERS, prepare_routes
from sumo.functions.source import source_digest


def configure(context):
    context.stage("sumo.micro_scenario.demand")
    context.config("sumo_micro_vehicle_parameters", default.sumo_micro_vehicle_parameters.copy())
    context.config("sumo_micro_action_step_length", default.sumo_micro_action_step_length)


@monitored
def execute(context):

    # Reuse all original vehicle identifiers, departures, routes and endpoints.

    source = context.stage("sumo.micro_scenario.demand")
    directory = Path(context.path()).resolve()
    target = directory / "microscopic.routes.xml.gz"
    parameters = dict(DEFAULT_PARAMETERS, **context.config("sumo_micro_vehicle_parameters"))

    # Keep class-specific acceleration/braking defaults and prepare only type attributes.

    definitions = prepare_routes(source["routes"], target, parameters,
                                 float(context.config("sumo_micro_action_step_length")))
    (directory / "vehicle_types.json").write_text(json.dumps(definitions, indent=2) + "\n")

    # Return the same regional demand contract with a separate microscopic file.

    return dict(source, routes=str(target))


def validate(context):
    return source_digest("sumo.functions.micro_scenario.vehicles")
