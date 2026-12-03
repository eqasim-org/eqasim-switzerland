"""Shared Java transport helpers; per-mode stages live in routing_variables."""
from pathlib import Path
import polars as pl
from mode_choice.defaults import ROUTING_DEFAULTS, CAR_ROUTING_BACKENDS, ROUTING_COST_FILENAME
from mode_choice.routing.eqasim.server import ensure_server_started
from mode_choice.routing.eqasim.client import RoutingServer
from mode_choice.routing.results import complete_routes
from mode_choice.routing import options
from mode_choice.routing.eqasim import endpoints


def car_backend(context):
    backend = context.config("mode_choice_car_routing_backend")
    if backend not in CAR_ROUTING_BACKENDS:
        raise ValueError(f"mode_choice_car_routing_backend must be one of {CAR_ROUTING_BACKENDS}")
    return backend


def configure_mode(context, mode):
    options.configure(context)
    context.stage("mode_choice.defaults")
    context.stage("mode_choice.data.prepare")
    for name, default in ROUTING_DEFAULTS.items():
        context.config(name, default)
    if car_backend(context) == "java" or mode == "pt":
        context.stage("mode_choice.routing.eqasim.server")
        context.stage("mode_choice.routing.eqasim.requests")
    if context.config("route_population_once"):
        context.stage("mode_choice.routing.eqasim.preparation")
        context.stage("mode_choice.routing.eqasim.config")
    if mode == "car" and car_backend(context) == 'java' and (context.config("use_marouter_in_mode_choice") or context.config("route_population_once")
                          or options.network_calibration_enabled(context)):
        context.stage("mode_choice.routing.eqasim.road_requests")


def read_results(path, identifier, mapping, *, mode=None):
    try:
        frame = pl.read_csv(path, columns=[identifier, *mapping, *(["mode"] if mode else [])], schema_overrides={identifier: pl.String},
                            null_values=["NaN", "nan", "Infinity"])
    except pl.exceptions.NoDataError:
        frame = pl.DataFrame(schema={identifier: pl.String, **{column: pl.Float64 for column in mapping},
                                     **({"mode": pl.String} if mode else {})})
    if mode:
        frame = frame.filter(pl.col("mode").is_in([mode] if isinstance(mode, str) else mode))
    frame = frame.select(pl.col(identifier).alias("trip_id"),
                         *[pl.col(source).cast(pl.Float64).alias(target) for source, target in mapping.items()])
    if frame["trip_id"].null_count() or frame["trip_id"].n_unique() != frame.height:
        raise ValueError(f"Null or duplicate routing identifiers in {path}")
    return frame


def route_mode(context, mode, *, compute_cost=None):
    trips = context.stage("mode_choice.data.prepare")
    columns = {"travel_time": f"{mode}_travel_time_min", "travel_distance": f"{mode}_distance_km"}
    if compute_cost is None:
        compute_cost = mode in ("car", "pt")
    if compute_cost:
        columns["cost"] = f"{mode}_cost_CHF"
    if trips.is_empty():
        result = trips.select("trip_id").with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in columns.values()])
        return save_costs(context, result, mode) if compute_cost else result
    try:
        ensure_server_started(context)
        output = Path(context.path()) / f"{mode}_routes.csv"
        mixed = mode == "car" and (context.config("use_marouter_in_mode_choice") or context.config("route_population_once")
                                  or options.network_calibration_enabled(context))
        source = context.stage("mode_choice.routing.eqasim.road_requests" if mixed else "mode_choice.routing.eqasim.requests")
        if context.config("route_population_once") and mode != "pt":
            source = endpoints.compatible_requests(context, source, Path(context.path()) / "routable_requests.csv", None if mixed else mode)
        RoutingServer.route_csv(source, output, None if mixed else mode, compute_cost=compute_cost)
        # Non-drivers carry passenger-only results. Ownership availability still
        # forbids driving; the passenger stage can reuse these zero-flow probes.
        result = read_results(output, "identifier", columns, mode=["car", "car_passenger"] if mixed else None).with_columns(
            pl.col(f"{mode}_travel_time_min") / 60, pl.col(f"{mode}_distance_km") / 1000)
        if mixed:
            requested = pl.read_csv(source, columns=["identifier"], schema_overrides={"identifier": pl.String}).rename({"identifier": "trip_id"})
            if result.select("trip_id").join(requested, on="trip_id", how="anti").height:
                raise ValueError("Road router returned unknown trip identifiers")
            # Fixed traffic remains in the route export, not in DMC feature tables.
            result = result.join(trips.select("trip_id"), on="trip_id", how="semi")
        result = complete_routes(trips, result, [f"{mode}_travel_time_min"])
        return save_costs(context, result, mode) if compute_cost else result
    except BaseException:
        RoutingServer.stop_server()
        raise


def save_costs(context, result, mode):
    """Persist monetary output separately; routing stages return only variables."""
    column = f"{mode}_cost_CHF"
    result.select("trip_id", column).write_parquet(Path(context.path()) / ROUTING_COST_FILENAME)
    return result.drop(column)
