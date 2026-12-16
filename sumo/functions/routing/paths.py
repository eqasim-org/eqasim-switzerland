"""Require complete saved mode-choice itineraries before cutting SUMO demand."""

import logging
import json
from pathlib import Path

from mode_choice.routing import options
from mode_choice.routing.eqasim.exports import road_routes_path

import polars as pl
from pyproj import Transformer

from sumo import default


logger = logging.getLogger("synpp")

ROUTE_SCHEMA = {
    "id": pl.String,
    "route": pl.String,
    "travel_time": pl.Float64,
    "travel_distance": pl.Float64,
}


def trip_requests(path):
    columns = [
        "id",
        "person_id",
        "trip_index",
        "depart",
        "origin",
        "destination",
        "mode",
    ]
    frame = pl.read_ipc(path, columns=columns)
    transform = Transformer.from_crs(4326, 2056, always_xy=True)
    for source, prefix in (("origin", "origin"), ("destination", "destination")):
        coords = frame[source].str.split_exact(",", 1)
        lon = coords.struct.field("field_0").cast(pl.Float64, strict=False).to_numpy()
        lat = coords.struct.field("field_1").cast(pl.Float64, strict=False).to_numpy()
        x, y = transform.transform(lon, lat, errcheck=True)
        frame = frame.with_columns(
            pl.Series(prefix + "_x", x), pl.Series(prefix + "_y", y)
        )
    frame = (
        frame.with_columns(
            pl.col("person_id").cast(pl.String),
            pl.col("trip_index").cast(pl.Int64),
            pl.when(
                pl.col("mode")
                .is_in(["truck", "lcv", "delivery"])
            )
            .then(pl.lit("truck"))
            .otherwise(pl.lit("car"))
            .alias("router_mode"),
        )
        .rename({"depart": "departure_time"})
        .drop("origin", "destination", "mode")
    )
    numeric = [
        "origin_x",
        "origin_y",
        "destination_x",
        "destination_y",
        "departure_time",
    ]
    if frame.filter(
        ~pl.all_horizontal(pl.col(numeric).is_finite()).fill_null(False)
        | pl.col("person_id").is_null()
        | pl.col("trip_index").is_null()
    ).height:
        raise ValueError(
            "SUMO routing requests have invalid coordinates or person/trip keys"
        )
    return frame


def reusable_routes(path, requests):
    if not path.is_file():
        return pl.DataFrame(schema=ROUTE_SCHEMA).lazy()
    columns = pl.scan_csv(path, infer_schema=False).collect_schema()
    required = {
        "person_id",
        "trip_index",
        "mode",
        "route",
        "travel_time",
        "travel_distance",
        "origin_x",
        "origin_y",
        "destination_x",
        "destination_y",
        "departure_time",
    }
    endpoint_links = [end + "_link_id" for end in ("origin", "destination") if end + "_link_id" in requests.columns]
    required.update(endpoint_links)
    if not required.issubset(columns):
        return pl.DataFrame(schema=ROUTE_SCHEMA).lazy()
    routes = pl.scan_csv(
        path,
        schema_overrides={
            "person_id": pl.String,
            "trip_index": pl.Int64,
            "route": pl.String,
            "mode": pl.String,
            **{name: pl.Float64 for name in ("travel_time", "travel_distance", "departure_time", "origin_x", "origin_y", "destination_x", "destination_y")},
            **{name: pl.String for name in endpoint_links},
        },
    )
    routes = routes.select(*required).rename({"mode": "router_mode"})
    joined = routes.join(
        requests.lazy(),
        on=["person_id", "trip_index", "router_mode"],
        how="inner",
        suffix="_requested",
    )
    valid = pl.col("route").is_not_null() & pl.col("route").str.starts_with("{")
    valid &= pl.col("travel_time").is_finite() & (pl.col("travel_time") >= 0)
    valid &= pl.col("travel_distance").is_finite() & (pl.col("travel_distance") >= 0)
    for prefix in ("origin", "destination"):
        valid &= (
            (pl.col(prefix + "_x") - pl.col(prefix + "_x_requested")).pow(2)
            + (pl.col(prefix + "_y") - pl.col(prefix + "_y_requested")).pow(2)
        ) <= 4
    for column in endpoint_links:
        valid &= pl.col(column) == pl.col(column + "_requested")
    valid &= (pl.col("departure_time") - pl.col("departure_time_requested")).abs() <= 1
    return joined.filter(valid.fill_null(False)).select(*ROUTE_SCHEMA)


def completed_routes(path, requests):
    # Ignore unrelated CSV columns: identifiers elsewhere may mix numbers and text.
    routes = pl.scan_csv(
        path,
        infer_schema=False,
        schema_overrides={
            "identifier": pl.String,
            "route": pl.String,
            "travel_time": pl.Float64,
            "travel_distance": pl.Float64,
        },
    )
    required = {"identifier", "route", "travel_time", "travel_distance"}
    if not required.issubset(routes.collect_schema().names()):
        raise ValueError(
            "Java must export actual link itineraries for SUMO routing completion"
        )
    frame = routes.select(sorted(required)).collect()
    frame = frame.select(
        pl.col("identifier").alias("id"), "route", "travel_time", "travel_distance"
    ).cast(ROUTE_SCHEMA)
    valid = frame.filter(
        pl.col("route").is_not_null()
        & pl.col("route").str.starts_with("{")
        & pl.col("travel_time").is_finite()
        & (pl.col("travel_time") >= 0)
        & pl.col("travel_distance").is_finite()
        & (pl.col("travel_distance") >= 0)
    )
    absent = requests.select("id").join(valid.select("id"), on="id", how="anti")
    if (
        valid.height != frame.height
        or absent.height
        or valid["id"].n_unique() != requests.height
        or valid.join(requests.select("id"), on="id", how="anti").height
    ):
        raise ValueError(
            f"Incomplete SUMO road routing; {absent.height} missing trips, examples: {absent['id'].head(5).to_list()}"
        )
    return valid


def configure_paths(context, source):
    options.configure(context)
    context.config("enable_mode_choice", default.enable_mode_choice)
    if not context.config("enable_mode_choice"):
        raise ValueError("SUMO requires enable_mode_choice: true")
    if context.config("mode_choice_car_routing_backend") not in ('java', 'native'):
        raise ValueError(
            "SUMO route reuse requires java or native car routing"
        )
    context.stage(source)
    context.stage("synthesis.prepared.trips")
    context.stage("mode_choice.routing_variables.car")
    context.stage('mode_choice.run')
    context.stage("matsim.scenario.network.final")
    context.stage("sumo.routing.network")


def prepare_paths(context, table):
    # Read only request columns, leaving XML payloads in the raw demand cache.

    cache = Path(context.path()).resolve()
    requests = trip_requests(table)
    endpoints = context.stage("synthesis.prepared.trips").select(
        "person_id", "trip_index", "origin_link_id", "destination_link_id")
    requests = requests.join(endpoints, on=["person_id", "trip_index"], how="left",
                             validate="m:1", maintain_order="left")
    if requests.filter(pl.any_horizontal(pl.col("origin_link_id", "destination_link_id").is_null())).height:
        raise ValueError("SUMO trips must reference canonical prepared facility links")
    reused_path = cache / "reused.arrow"
    source = road_routes_path(context)
    reused = reusable_routes(source, requests)
    reused.sink_ipc(reused_path, compression="uncompressed")
    reused_ids = pl.read_ipc(reused_path, columns=["id"])
    if reused_ids["id"].n_unique() != reused_ids.height:
        raise ValueError("Duplicate reusable mode-choice paths for the same SUMO trip")
    missing = requests.join(reused_ids, on="id", how="anti")

    # Missing or changed routes are upstream contract errors; never rematch endpoints.

    if missing.height:
        diagnostic = cache / "missing_itineraries.parquet"
        missing.write_parquet(diagnostic)
        raise ValueError(
            f"Mode-choice road export does not cover {missing.height} SUMO trips. "
            f"Fix the upstream routing or prepared-trip contract; details: {diagnostic}"
        )
    network = context.stage("sumo.routing.network")["network"]
    target = reused_path

    report = {
        "requested": requests.height,
        "reused": reused_ids.height,
        "routed": 0,
    }
    (cache / "routing_report.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("SUMO path preparation: %s", report)
    geometry = context.stage("matsim.scenario.network.final").get("geometry")
    return {
        "routes": str(target),
        "network": str(network),
        "geometry": geometry,
        "links": context.stage("sumo.routing.network")["links"],
        "report": str(cache / "routing_report.json"),
        **report,
    }
