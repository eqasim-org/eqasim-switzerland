"""Join trips to the exact prepared facility coordinates and endpoint links."""
import polars as pl
from matsim.config.tools import read_config
from synthesis.prepared.facility_matching import trip_endpoints


def attach(context, requests):
    """Reuse the authoritative facility IDs from the complete prepared trip view."""
    prepared = context.stage("mode_choice.data.facilities")
    facilities = pl.read_parquet(prepared["facilities"])
    dtype = requests.schema["person_id"]
    keys = context.stage("synthesis.prepared.trips").select(
        "person_id", "trip_index", "origin_facility_id", "destination_facility_id")
    requests = requests.drop([end + "_facility_id" for end in ("origin", "destination")
                              if end + "_facility_id" in requests.columns])
    requests = requests.with_columns(pl.col("person_id").cast(pl.String)).join(
        keys, on=["person_id", "trip_index"], how="left", validate="m:1", maintain_order="left")
    # Selectable plans use the population writer's ordinary whole-second times.
    return attach_facilities(requests, facilities).with_columns(
        pl.col("person_id").cast(dtype), pl.col("departure_time").cast(pl.Int64).cast(pl.Float64))


def attach_facilities(trips, facilities):
    trips = trip_endpoints(trips, facilities)
    return trips.with_columns(pl.col("departure_time").cast(pl.Float64))


def compatible_requests(context, source, target, mode):
    """Omit forbidden network endpoints; missing results follow normal fallback.

    Java rejects endpoint links outside the requested mode's network. Skipping
    these rows keeps one bad endpoint from aborting a complete mixed request.
    Teleported modes need no allowed-link check.
    """
    parameter = read_config(context.stage("mode_choice.routing.eqasim.config")).find(
        "module[@name='routing']/param[@name='networkModes']")
    network_modes = {value.strip() for value in parameter.get("value").split(",")} if parameter is not None else {"car", "bike"}
    if mode is not None and mode not in network_modes | {"car", "truck"}:
        return source
    links = pl.scan_parquet(context.stage("mode_choice.data.facilities")["links"])
    rows = pl.scan_csv(source, schema_overrides={"person_id": pl.String, "identifier": pl.String,
                                                "origin_link_id": pl.String, "destination_link_id": pl.String})
    road_mode = (pl.lit(mode) if mode is not None else pl.col("mode")).replace("car_passenger", "car")
    for prefix in ("origin", "destination"):
        allowed = links.select(pl.col("link_id").alias(f"{prefix}_link_id"), "allowed_modes")
        rows = rows.join(allowed, on=f"{prefix}_link_id", how="left", validate="m:1", maintain_order="left").filter(
            pl.col("allowed_modes").list.contains(road_mode).fill_null(False)).drop("allowed_modes")
    rows.sink_csv(target)
    return str(target)


def attach_background(context, trips):
    """Match fixed passenger facilities and reuse shared freight endpoints."""
    prepared = context.stage("mode_choice.data.facilities")
    return attach_facilities(trips, pl.read_parquet(prepared["facilities"]))
