"""Select independent routing backends for walk and bike."""
from pathlib import Path

import polars as pl

from matsim.config import active_modes
from mode_choice.defaults import Defaults, RUN_DEFAULTS, ROUTING_DEFAULTS, ACTIVE_ROUTING_DEFAULTS, ACTIVE_ROUTING_BACKENDS
from mode_choice.routing.eqasim.router import route_mode
from mode_choice.routing import options
from mode_choice.routing.osm import graphhopper, osrm, valhalla
from mode_choice.routing.osm.network import file_signature
from mode_choice.routing_variables import precomputed


def configure(context, mode):
    options.configure(context)
    context.stage("mode_choice.defaults")
    context.stage("mode_choice.data.prepare")
    backend = configure_backend(context, mode)
    if backend == "precomputed":
        context.stage(precomputed.STAGE)
    elif backend == "java":
        context.stage("mode_choice.routing.eqasim.server")
        context.stage("mode_choice.routing.eqasim.requests")
        context.stage("mode_choice.data.facilities")
        context.stage("mode_choice.routing.eqasim.config")
    elif backend == "osrm":
        context.stage(osrm.STAGE, config={"active_osrm_mode": mode}, alias="osm_graph")
    elif backend == "valhalla":
        context.stage(valhalla.STAGE, alias="osm_graph")
    elif backend == "graphhopper":
        context.stage(graphhopper.STAGE, alias="osm_graph")
        graphhopper.configure_resources(context)
        context.config("mode_choice_routing_batch_size", Defaults.mode_choice_routing_batch_size)
    else:
        for name in (f"{mode}_speed_m_per_s", f"{mode}_distance_factor"):
            context.config(name, RUN_DEFAULTS[name])


def execute(context, mode):

    # Read the same precomputed trips used by MATSim when that strategy is selected.

    backend = routing_backend(context, mode)
    if backend == "precomputed":
        return pl.read_parquet(context.stage(precomputed.STAGE), columns=[
            "trip_id", f"{mode}_distance_km", f"{mode}_travel_time_min"])

    # Route with the shared Java server when requested.

    if backend == "java":
        return route_mode(context, mode)

    # Use the selected OSM graph to return trip-keyed travel variables.

    if backend in ("osrm", "valhalla"):
        from mode_choice.routing.osm.router import make_query, route

        trips = context.stage("mode_choice.data.prepare")
        with make_query(backend, context.stage("osm_graph"), mode) as query:
            return route(trips, mode, query)

    # Send all distinct ODs to one JVM for parallel, bounded batches.

    if backend == "graphhopper":
        return graphhopper.route_trips(
            context.stage("mode_choice.data.prepare"), mode, context.stage("osm_graph"), Path(context.path()),
            memory=context.config("active_graphhopper_memory"), threads=context.config("threads"),
            batch_size=context.config("mode_choice_routing_batch_size"),
        )

    # Apply the configured speeds and distance factors for the Python backend.

    from mode_choice.routing.python.active import route

    return route(context, mode)


def validate(context, mode):
    signatures = [file_signature(__file__), file_signature(active_modes.__file__)]
    if routing_backend(context, mode) in ("osrm", "valhalla", "graphhopper"):
        from mode_choice.routing.osm import router

        signatures.append(file_signature(router.__file__))
        if routing_backend(context, mode) == "graphhopper":
            signatures.append(file_signature(graphhopper.__file__))
    return signatures


def configure_backend(context, mode):
    active_modes.configure(context, mode)
    name = f"mode_choice_{mode}_routing_backend"
    context.config(name, ACTIVE_ROUTING_DEFAULTS[name])
    return routing_backend(context, mode)


def routing_backend(context, mode):
    if active_modes.strategy(context, mode) == "precomputed":
        return "precomputed"
    name = f"mode_choice_{mode}_routing_backend"
    backend = context.config(name)
    if backend not in ACTIVE_ROUTING_BACKENDS:
        raise ValueError(f"{name} must be one of {ACTIVE_ROUTING_BACKENDS}")
    return backend
