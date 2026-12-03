"""Join trips to the exact prepared facility coordinates and endpoint links."""
import polars as pl
from matsim.config.tools import read_config


def attach(context, requests):
    """Reuse the authoritative facility IDs from the complete prepared trip view."""
    prepared = context.stage("mode_choice.routing.eqasim.preparation")
    facilities = pl.read_parquet(prepared["facilities"])
    dtype = requests.schema["person_id"]
    keys = context.stage("synthesis.prepared.trips").select(
        "person_id", "trip_index", "origin_facility_id", "destination_facility_id")
    requests = requests.with_columns(pl.col("person_id").cast(pl.String)).join(
        keys, on=["person_id", "trip_index"], how="left", validate="m:1", maintain_order="left")
    return attach_facilities(requests, facilities).with_columns(pl.col("person_id").cast(dtype))


def attach_facilities(trips, facilities):
    for end in ("origin", "destination"):
        lookup = facilities.select(pl.col("facility_id").alias(end + "_facility_id"),
                                   pl.col("x").alias(end + "_x"), pl.col("y").alias(end + "_y"),
                                   pl.col("link_id").alias(end + "_link_id"))
        trips = trips.drop(end + "_x", end + "_y").join(
            lookup, on=end + "_facility_id", how="left", validate="m:1", maintain_order="left")
    if trips.filter(pl.any_horizontal(pl.col("origin_link_id", "destination_link_id").is_null())).height:
        raise ValueError("Population route reuse requires valid prepared facility endpoints")
    return trips.with_columns(pl.col("departure_time").cast(pl.Int64).cast(pl.Float64))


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
    links = pl.scan_parquet(context.stage("mode_choice.routing.eqasim.preparation")["links"])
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
    """Match fixed passenger facilities and reuse Java-prepared freight endpoints."""
    prepared = context.stage("mode_choice.routing.eqasim.preparation")
    facilities = pl.read_parquet(prepared["facilities"])
    freight = pl.read_parquet(prepared["freight"])
    commercial = pl.col("population_kind").is_in(["freight", "lcv"])
    trucks = trips.filter(commercial)
    passengers = trips.filter(~commercial)
    endpoint_columns = [end + suffix for end in ("origin", "destination") for suffix in ("_x", "_y", "_link_id")]
    trucks = trucks.drop([c for c in endpoint_columns if c in trucks.columns]).join(
        freight.select("identifier", *endpoint_columns), on="identifier", how="left", validate="1:1", maintain_order="left")
    passengers = attach_facilities(passengers, facilities)
    result = pl.concat([passengers, trucks], how="diagonal_relaxed")
    if result.filter(pl.any_horizontal(pl.col("origin_link_id", "destination_link_id").is_null())).height:
        raise ValueError("Fixed background route reuse requires valid prepared facility endpoints")
    return result.with_columns(pl.col("departure_time").cast(pl.Int64).cast(pl.Float64))
