"""Compare OSRM and Valhalla on identical short active trips from MATSim trip output."""
import json
from pathlib import Path
from time import perf_counter

import polars as pl
from shapely import intersects_xy

from mode_choice.routing.osm import osrm, router, valhalla
from mode_choice.routing.osm.network import file_signature
from scripts.monitoring import monitored
from mode_choice.defaults import Defaults

MODES = ("walk", "bike")
MAX_SAMPLE_KM = 4


def configure(context):
    context.config("active_routing_benchmark_trips")
    context.config("active_routing_benchmark_trips_per_mode", Defaults.active_routing_benchmark_trips_per_mode)
    context.config("random_seed")
    context.stage("data.spatial.swiss_border")
    for mode in MODES:
        context.stage(osrm.STAGE, config={"active_osrm_mode": mode}, alias=f"osrm_{mode}")
    context.stage(valhalla.STAGE)


@monitored
def execute(context):

    # Draw a reproducible sample of completed MATSim walk and bike trips.

    boundary = context.stage("data.spatial.swiss_border").union_all()
    trips, candidates = sample_trips(context.config("active_routing_benchmark_trips"),
                                     context.config("active_routing_benchmark_trips_per_mode"),
                                     context.config("random_seed"), boundary)
    output = Path(context.path())
    output.mkdir(parents=True, exist_ok=True)
    timings = []

    # Route the same endpoints through both engines and time setup and queries separately.

    result = []
    for mode in MODES:
        batch = trips.filter(pl.col("mode") == mode)
        for backend, graph in (("osrm", context.stage(f"osrm_{mode}")),
                               ("valhalla", context.stage(valhalla.STAGE))):
            start = perf_counter()
            with router.make_query(backend, graph, mode) as query:
                ready = perf_counter()
                routes = router.route(batch, mode, query)
                elapsed = perf_counter() - ready
            distance = routes[f"{mode}_distance_km"]
            unique = batch.select(router.COORDINATES).unique().height
            timings.append({"backend": backend, "mode": mode, "trips": batch.height, "unique_pairs": unique,
                            "routed": batch.height - distance.null_count(),
                            "routed_under_4_km": int((distance < 4).sum()),
                            "initialization_s": ready - start, "batch_s": elapsed, "pairs_per_s": unique / elapsed})
            batch = batch.join(routes.rename({f"{mode}_distance_km": f"{backend}_km",
                                              f"{mode}_travel_time_min": f"{backend}_min"}),
                               on="trip_id", validate="1:1", maintain_order="left")
        result.append(batch)

    # Write trip results and paired distributions with explicit coverage and timing.

    routes = pl.concat(result)
    build_times = {**{f"osrm_{mode}": context.get_info(f"osrm_{mode}", "elapsed_seconds") for mode in MODES},
                   "valhalla": context.get_info(valhalla.STAGE, "elapsed_seconds"),
                   "elevation": context.get_info(valhalla.STAGE, "elevation_seconds")}
    summary = {"sample_distance_limit_km": MAX_SAMPLE_KM, "seed": context.config("random_seed"),
               "candidate_counts": candidates, "preprocessing_seconds": build_times, "timings": timings,
               "paired": {mode: summarize(routes.filter(pl.col("mode") == mode)) for mode in MODES}}
    routes_path = output / "routes.csv"
    summary_path = output / "summary.json"
    routes.write_csv(routes_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return {"routes": str(routes_path), "summary": str(summary_path)}


def validate(context):
    return [file_signature(context.config("active_routing_benchmark_trips")), file_signature(router.__file__)]


def sample_trips(filename, per_mode, seed, boundary):
    if not isinstance(per_mode, int) or isinstance(per_mode, bool) or per_mode < 1:
        raise ValueError("active_routing_benchmark_trips_per_mode must be positive")

    source_coordinates = dict(zip(("start_x", "start_y", "end_x", "end_y"), router.COORDINATES))
    dx = pl.col("destination_x") - pl.col("origin_x")
    dy = pl.col("destination_y") - pl.col("origin_y")
    trips = (
        pl.scan_csv(filename, separator=";", schema_overrides={"trip_id": pl.String})
        .filter(pl.col("main_mode").is_in(MODES))
        .select("trip_id", pl.col("main_mode").alias("mode"),
                (pl.col("traveled_distance").cast(pl.Float64) / 1000).alias("source_routed_km"),
                *[pl.col(source).cast(pl.Float64).alias(target) for source, target in source_coordinates.items()])
        .with_columns(((dx.pow(2) + dy.pow(2)).sqrt() / 1000).alias("straight_line_km"))
        .filter(pl.col("source_routed_km").is_between(0, MAX_SAMPLE_KM, closed="none"),
                pl.col("straight_line_km").is_between(0, MAX_SAMPLE_KM, closed="none"))
        .collect(engine="streaming")
    )

    origins = intersects_xy(boundary, trips["origin_x"].to_numpy(), trips["origin_y"].to_numpy())
    destinations = intersects_xy(boundary, trips["destination_x"].to_numpy(), trips["destination_y"].to_numpy())
    trips = trips.filter(pl.Series(origins & destinations))

    samples = []
    counts = {}
    for mode in MODES:
        candidates = trips.filter(pl.col("mode") == mode)
        counts[mode] = candidates.height
        if not candidates.height:
            raise ValueError(f"No Swiss {mode} trips under {MAX_SAMPLE_KM} km in {filename}")
        samples.append(candidates.sample(n=min(per_mode, candidates.height), seed=seed))
    return pl.concat(samples), counts


def summarize(routes):
    paired = routes.drop_nulls(["osrm_km", "valhalla_km", "osrm_min", "valhalla_min"])
    distributions = {"routed_by_both": paired.height,
                     "both_routes_under_4_km": paired.filter((pl.col("osrm_km") < 4)
                                                           & (pl.col("valhalla_km") < 4)).height}
    for unit in ("km", "min"):
        difference = paired[f"valhalla_{unit}"] - paired[f"osrm_{unit}"]
        distributions[unit] = {"osrm_median": paired[f"osrm_{unit}"].median(),
                               "valhalla_median": paired[f"valhalla_{unit}"].median(),
                               "median_difference": difference.median(),
                               "median_absolute_difference": difference.abs().median(),
                               "p90_absolute_difference": difference.abs().quantile(0.9)}
    return distributions
