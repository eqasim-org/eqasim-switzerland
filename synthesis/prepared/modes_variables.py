"""Walking and cycling travel variables for every prepared trip."""
import gzip
from pathlib import Path

import polars as pl

from matsim.config import active_modes
from mode_choice.defaults import ROUTING_DEFAULTS, RUN_DEFAULTS
from mode_choice.routing.osm import graphhopper, osrm, router, valhalla
from mode_choice.routing.python import active
from synthesis.prepared.tables import implementation_token
from synthesis.prepared.trips import ROAD_MODES, ACTIVE_MODE_LIMITS_M, plan_trip_index

PARQUET_FILENAME = "active_mode_variables.parquet"
PARQUET_ROW_GROUP_SIZE = 100_000
PARQUET_METRICS = tuple(f"{mode}_{metric}" for mode in ("walk", "bike")
                        for metric in ("distance_km", "travel_time_min"))

TRIP_COLUMNS = [
    "person_id", "trip_id", "trip_index", "origin_facility_id", "destination_facility_id",
    *router.COORDINATES,
]
BEELINE_LIMITS_M = ACTIVE_MODE_LIMITS_M
MIN_ROUTE_DISTANCE_M = 10
SLOW_SPEEDS_M_S = {"walk": 0.2, "bike": 0.3}
SLOW_DISTANCE_FACTORS = {"walk": 1.3, "bike": 1.4}


def configure(context):
    context.stage("synthesis.prepared.trips")
    backend = context.config("active_modes_router", "graphhopper")
    external = context.config("include_external_population", True)
    graph_config = {"active_osm_external": True} if external else {}
    context.config("threads", volatile=True)
    for mode in BEELINE_LIMITS_M:
        for name in (f"{mode}_speed_m_per_s", f"{mode}_distance_factor"):
            context.config(name, RUN_DEFAULTS[name])
    if backend == "graphhopper":
        graph_config["active_graphhopper_elevation"] = True
        context.stage(graphhopper.STAGE, config=graph_config, alias="active_graph")
        graphhopper.configure_resources(context)
        context.config("mode_choice_routing_batch_size", ROUTING_DEFAULTS["mode_choice_routing_batch_size"])
    elif backend == "osrm":
        for mode in ("walk", "bike"):
            context.stage(osrm.STAGE, alias=f"{mode}_graph", config={
                **graph_config, "active_osrm_algorithm": "CH", "active_osrm_mode": mode,
            })
    elif backend == "valhalla":
        context.stage(valhalla.STAGE, config=graph_config, alias="active_graph")
    else:
        raise ValueError("active_modes_router must be graphhopper, osrm or valhalla")


def execute(context):

    # Keep the supplied trip order and exclude fixed road and public transport crossings.

    prepared = context.stage("synthesis.prepared.trips")
    excluded = prepared.select((
        pl.col("population_kind").is_in(["crossborder", "background_crossing"]) &
        pl.col("mode").is_in([*ROAD_MODES, "pt"])
    ).fill_null(False)).to_series()
    crossborder_skipped = excluded.sum()
    trips = prepared.select(TRIP_COLUMNS)
    routing_trips = trips.filter(~excluded) if crossborder_skipped else trips

    # Route eligible pairs for each mode and fill in straight-line distances for very short trips.

    backend = context.config("active_modes_router")
    threads = context.config("threads")
    routing_seconds = dict.fromkeys(BEELINE_LIMITS_M, 0.0)
    if backend == "graphhopper":
        routes = graphhopper.route_modes(
            routing_trips, ("walk", "bike"), context.stage("active_graph"), Path(context.path()),
            memory=context.config("active_graphhopper_memory"), threads=threads,
            batch_size=context.config("mode_choice_routing_batch_size"),
            beeline_limits_m=BEELINE_LIMITS_M, excluded_value=None,
            min_route_distance_m=MIN_ROUTE_DISTANCE_M, routing_seconds=routing_seconds,
            endpoint_speeds_m_per_s={mode: context.config(f"{mode}_speed_m_per_s") for mode in BEELINE_LIMITS_M},
        )
    else:
        graphs = {mode: context.stage(f"{mode}_graph" if backend == "osrm" else "active_graph")
                  for mode in ("walk", "bike")}
        routes = router.route_active_modes(
            routing_trips, graphs, backend, threads=threads, beeline_limits_m=BEELINE_LIMITS_M,
            excluded_value=None, min_route_distance_m=MIN_ROUTE_DISTANCE_M,
            routing_seconds=routing_seconds,
        )

    # Use slow finite alternatives beyond the cutoffs; estimate ordinary router failures.

    beeline_squared = router.squared_beeline_distance(*(pl.col(name) for name in router.COORDINATES))
    result = (trips.join(routes, on="trip_id", how="left", maintain_order="left", validate="1:1")
              if crossborder_skipped else pl.concat([trips, routes.drop("trip_id")], how="horizontal"))
    estimates = []
    for mode in BEELINE_LIMITS_M:
        slow = (beeline_squared > BEELINE_LIMITS_M[mode] ** 2) | pl.lit(excluded)
        slow_distance = beeline_squared.sqrt() * SLOW_DISTANCE_FACTORS[mode]
        slow_values = {"distance_km": slow_distance / 1000,
                       "travel_time_min": slow_distance / SLOW_SPEEDS_M_S[mode] / 60}
        distance, duration = active.estimate(context, mode, beeline_squared.sqrt() / 1000)
        for feature, estimate in (("distance_km", distance), ("travel_time_min", duration)):
            name = f"{mode}_{feature}"
            value = pl.when(slow).then(slow_values[feature]).otherwise(pl.col(name).fill_null(estimate))
            estimates.append(value.alias(name))
    result = result.with_columns(estimates)

    # Report route coverage among eligible trips and the routing time for each mode.

    direct = routing_trips.select((beeline_squared < MIN_ROUTE_DISTANCE_M ** 2).sum()).item()
    summary = {}
    for mode, seconds in routing_seconds.items():
        skipped = routing_trips.select((beeline_squared > BEELINE_LIMITS_M[mode] ** 2).sum()).item()
        counts = summarize_routes(routes[f"{mode}_distance_km"], seconds, direct, skipped)
        counts["crossborder_skipped"] = crossborder_skipped
        summary[mode] = counts
        context.logger.info(
            "%s routing took %.3f s. Routed %d/%d eligible trips (%.2f%%). "
            "Estimated %d trips with no route (%.2f%%). Upper cutoff skipped %d trips. "
            "Used straight-line distance for %d trips under %d m.",
            mode, counts["routing_seconds"], counts["routed"], counts["eligible"], counts["routed_pct"],
            counts["no_route"], counts["no_route_pct"], counts["skipped"], counts["direct"], MIN_ROUTE_DISTANCE_M,
        )
    context.logger.info("Skipped %d fixed cross-border trips for both modes.", crossborder_skipped)
    context.set_info("routing_summary", summary)

    # Save compact shared variables, then retain the MATSim CSV output contract.

    result = result.with_columns(plan_trip_index().alias("plan_trip_index"))
    save_mode_variables(result, context.path())
    routing_directory = Path(context.path()) / active_modes.DIRECTORY
    routing_directory.mkdir(exist_ok=True)
    outputs = {}
    for mode in BEELINE_LIMITS_M:
        output = routing_directory / f"{mode}.csv.gz"
        distance = pl.col(f"{mode}_distance_km")
        duration = pl.col(f"{mode}_travel_time_min")
        table = result.select(
            "person_id", pl.col("plan_trip_index").alias("trip_id"), "origin_facility_id", "destination_facility_id",
            (distance * 1000).alias("distance_m"),
            (duration * 60).alias("travel_time_s"),
        )
        with gzip.open(output, "wb", compresslevel=1) as stream:
            table.write_csv(stream, separator=",")
        outputs[mode] = str(output)
    return outputs


def validate(context):
    from . import trips
    path = Path(context.path()) / PARQUET_FILENAME
    stamp = [path.stat().st_size, path.stat().st_mtime_ns] if path.is_file() else None
    return [implementation_token(__file__, trips.__file__, active_modes.__file__, graphhopper.__file__, graphhopper.RUNNER,
                                 router.__file__, active.__file__), stamp]


def save_mode_variables(trips, directory):
    """Persist both modes for Python consumers, keyed by physical plan position."""
    path = Path(directory) / PARQUET_FILENAME
    trips.select(
        pl.col("person_id").cast(pl.String), pl.col("plan_trip_index").cast(pl.Int64),
        *[pl.col(name).cast(pl.Float64) for name in PARQUET_METRICS],
    ).write_parquet(path, compression="zstd", compression_level=1, statistics=True,
                    row_group_size=PARQUET_ROW_GROUP_SIZE)
    return str(path)


def summarize_routes(distance, seconds, direct=0, skipped=0):
    eligible = len(distance) - skipped - direct
    no_route = distance.null_count() - skipped
    routed = eligible - no_route
    return {"eligible": eligible, "routed": routed, "no_route": no_route, "skipped": skipped, "direct": direct,
            "routed_pct": 100 * routed / eligible if eligible else 0.0,
            "no_route_pct": 100 * no_route / eligible if eligible else 0.0,
            "routing_seconds": seconds if eligible else 0.0}
