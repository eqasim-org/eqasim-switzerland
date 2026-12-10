"""Car time and distance from Java, native CCH or hourly Pandana routing."""
from pathlib import Path
import os
import shutil

import polars as pl

from mode_choice.routing.eqasim.router import configure_mode, car_backend, route_mode, save_costs
from mode_choice.routing.options import input_path
from mode_choice.costs.car import calculate_driving_costs
from dmc.parameters import Parameters
from mode_choice.routing.results import complete_routes
from scripts.monitoring import monitored


def configure(context):
    configure_mode(context, "car")
    if car_backend(context) == 'native':
        context.stage('mode_choice.routing.native.run')
    elif car_backend(context) == "pandana":
        context.stage("matsim.scenario.network.final")
        context.stage("dmc.static_parameters")


@monitored
def execute(context):

    # Native assignment produces the same variables, costs and reusable itineraries.

    if car_backend(context) == 'native':
        artifacts = context.stage('mode_choice.routing.native.run')
        target = Path(context.path()) / 'car_routes.csv'
        target.unlink(missing_ok=True)
        try:
            # Cached outputs are immutable: share their inode on the same filesystem.
            os.link(artifacts['routes'], target)
        except OSError:
            shutil.copyfile(artifacts['routes'], target)
        return save_costs(context, pl.read_parquet(artifacts['variables']), 'car')

    # If the backend is Java, we use the Java routing.

    if car_backend(context) == "java":
        return route_mode(context, "car")

    # Otherwise, pandana routing

    from mode_choice.routing.python.pandana import route
    from mode_choice.routing.eqasim.endpoints import attach

    trips = attach(context, context.stage("mode_choice.data.prepare")).rename({"trip_id": "identifier"})
    if trips.is_empty():
        raise ValueError("No trips eligible for mode choice")

    routes = route(context, trips, context.config("mode_choice_routing_batch_size")).rename({"identifier": "trip_id"})
    routes = complete_routes(trips.rename({"identifier": "trip_id"}), routes, ["car_travel_time_min"])

    # Compute costs locally with DMC, keeping the same artifact contract as Java.

    routes = calculate_driving_costs(routes, Parameters.from_static_context(context), context.stage("dmc.static_parameters").car_cost_model)
    return save_costs(context, routes, "car")


def validate(context):
    if car_backend(context) == 'native':
        return None
    if car_backend(context) == "java" and context.config("use_marouter_in_mode_choice"):
        return None
    path = input_path(context, car_backend(context))
    if path is not None:
        stat = path.stat()
        return [str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino]
