"""Shared complete-scenario trip view, before mode-choice application."""
from numbers import Real
import pandas as pd
import polars as pl
from .schema import PRIMARY_HOME_PURPOSE
from .identifiers import commercial_person_ids
ROAD_MODES = ("car", "car_passenger", "truck")
ACTIVE_MODE_LIMITS_M = {"walk": 5000., "bike": 7000.}
TRIP_SCHEMA = {
    "trip_id": pl.String, "person_id": pl.String, "trip_index": pl.Int64,
    "origin_x": pl.Float64, "origin_y": pl.Float64,
    "destination_x": pl.Float64, "destination_y": pl.Float64,
    "departure_time": pl.Float64, "arrival_time": pl.Float64,
    "preceding_purpose": pl.String, "following_purpose": pl.String,
    "mode": pl.String, "population_kind": pl.String,
    "origin_facility_id": pl.String, "destination_facility_id": pl.String,
    "vehicle_id": pl.String,
}


def configure(context):
    context.stage("synthesis.prepared.population_base")
    context.stage("synthesis.prepared.facilities")


def execute(context):

    # Read the same complete scenario used by facilities, vehicles and population export.

    population = context.stage("synthesis.prepared.population_base")

    # Build one indexed trip view, with fixed demand kept alongside selectable tours.

    from .facility_matching import trip_endpoints
    facilities = pl.from_pandas(context.stage("synthesis.prepared.facilities").facilities[
        ["facility_id", "x", "y", "link_id"]])
    return trip_endpoints(get_all_trips(population), facilities)


def get_all_trips(population):
    """Return every exported leg once, preserving MATSim person IDs and plan order."""
    frames = [activity_trips(population)]
    for kind in ("freight", "lcv", "airport"):
        source = getattr(population, kind + "_trips")
        if source is not None and not source.empty:
            frames.append(single_leg_trips(source, kind, getattr(population, kind + "_vehicles")))
    if population.background_crossings is not None and not population.background_crossings.empty:
        frames.append(crossing_trips(population.background_crossings, population.persons))
    trips = pl.concat(frames).sort("person_id", "trip_index")
    if trips["trip_id"].null_count() or trips["trip_id"].n_unique() != trips.height:
        raise ValueError("Complete scenario has duplicate or null trip identifiers")
    if trips.select(pl.struct("person_id", "trip_index").n_unique()).item() != trips.height:
        raise ValueError("Complete scenario has duplicate person/trip keys")
    coordinates = ["origin_x", "origin_y", "destination_x", "destination_y", "departure_time", "arrival_time"]
    if trips.filter(~pl.all_horizontal(pl.col(coordinates).is_finite()).fill_null(False)).height:
        raise ValueError("Prepared scenario trips have missing or nonfinite coordinates/times")
    trips = trips.with_columns(
        pl.col("preceding_purpose").eq(PRIMARY_HOME_PURPOSE).cast(pl.Int64).cum_sum().over("person_id").alias("tour_index"))
    special = fixed_tour_leg()
    return trips.with_columns(
        (pl.col("population_kind").is_in(["resident", "external"]) & ~special.any().over("person_id", "tour_index"))
        .alias("mode_choice_eligible"),
        pl.when(~pl.col("population_kind").is_in(["resident", "external"])).then(pl.col("population_kind"))
        .when(special.any().over("person_id", "tour_index")).then(pl.lit("fixed_tour"))
        .otherwise(pl.lit(None, dtype=pl.String)).alias("mode_choice_exclusion"),
    )


def plan_trip_index():
    """Zero-based MATSim trip position on the complete plan in activity order."""
    return pl.col("trip_index").rank("ordinal").over("person_id").cast(pl.Int64) - 1


def loop_mode(column="mode"):
    """Identify source loop labels without interpreting them as ordinary trips."""
    return pl.col(column).cast(pl.String).str.to_lowercase().str.contains("loop", literal=True).fill_null(False)


def fixed_mode(column="mode"):
    """Identify modes whose original legs must survive mode choice unchanged."""
    mode = pl.col(column).cast(pl.String).str.to_lowercase()
    return (loop_mode(column) | mode.eq("remote_walk")).fill_null(False)


def fixed_tour_leg():
    """Keep the whole affected tour fixed to preserve vehicle continuity."""
    return (fixed_mode() | pl.col("preceding_purpose").is_in(["border", "airport"])
            | pl.col("following_purpose").is_in(["border", "airport"]))


def activity_trips(population):
    """Pair adjacent prepared activities without copying their geometry objects."""
    source = population.activities
    columns = ["person_id", "activity_index", "start_time", "end_time", "purpose", "is_last", "destination_id", "following_mode"]
    attributes = source[columns].copy()
    attributes["destination_id"] = attributes.destination_id.map(facility_identifier)
    frame = pl.from_pandas(attributes).with_columns(
        pl.Series("x", [point.x if precise else int(point.x) for point, precise in zip(source.geometry, source.get("crossborder_corrected", pd.Series(False, index=source.index)))], dtype=pl.Float64),
        pl.Series("y", [point.y if precise else int(point.y) for point, precise in zip(source.geometry, source.get("crossborder_corrected", pd.Series(False, index=source.index)))], dtype=pl.Float64),
        pl.col("person_id").cast(pl.String))
    people = pl.from_pandas(population.persons[["person_id", "person_type", "household_id", "home_x", "home_y"]]).with_columns(
        pl.col("person_id").cast(pl.String))
    frame = frame.join(people, on="person_id", validate="m:1").sort("person_id", "activity_index")
    frame = frame.with_columns(*[
        pl.when(pl.col("destination_id") == "-1").then(pl.col("home_" + axis))
        .otherwise(pl.col(axis)).alias(axis) for axis in ("x", "y")])
    frame = frame.with_columns(
        pl.when(pl.col("destination_id").cast(pl.String) == "-1")
        .then(pl.concat_str(pl.lit("home"), pl.col("household_id").cast(pl.Int64).cast(pl.String)))
        .otherwise(pl.col("destination_id").cast(pl.String)).alias("facility_id"))
    frame = frame.with_columns(*[pl.col(c).shift(-1).over("person_id").alias("next_" + c)
                                for c in ("x", "y", "purpose", "start_time", "facility_id")])
    return frame.filter(~pl.col("is_last")).select(
        pl.concat_str("person_id", pl.col("activity_index"), separator="_").alias("trip_id"),
        "person_id", pl.col("activity_index").alias("trip_index"),
        pl.col("x").alias("origin_x"), pl.col("y").alias("origin_y"),
        pl.col("next_x").alias("destination_x"), pl.col("next_y").alias("destination_y"),
        pl.col("end_time").alias("departure_time"), pl.col("next_start_time").alias("arrival_time"),
        pl.col("purpose").alias("preceding_purpose"), pl.col("next_purpose").alias("following_purpose"),
        pl.col("following_mode").alias("mode"),
        pl.when(pl.col("person_type") == "normal").then(pl.lit("resident"))
        .when(pl.col("person_type") == "crossborder").then(pl.lit("crossborder"))
        .otherwise(pl.lit("external")).alias("population_kind"),
        pl.col("facility_id").alias("origin_facility_id"),
        pl.col("next_facility_id").alias("destination_facility_id"),
        pl.lit(None, dtype=pl.String).alias("vehicle_id"),
    ).cast(TRIP_SCHEMA)


def single_leg_trips(source, kind, fleet):
    frame = pl.from_pandas(source)
    person = (pl.col("agent_id").cast(pl.String) if kind == "airport" else
              commercial_person_ids("agent_id", kind))
    frame = frame.with_columns(person.alias("person_id"))
    if kind in ("freight", "lcv"):
        vehicles = pl.from_pandas(fleet[["owner_id", "mode", "vehicle_id"]]).with_columns(
            pl.col("owner_id").cast(pl.String).alias("agent_id"))
        frame = frame.with_columns(pl.col("agent_id").cast(pl.String)).join(
            vehicles.select("agent_id", "mode", "vehicle_id"), on=["agent_id", "mode"], how="left", validate="1:1")
    elif "vehicle_id" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias("vehicle_id"))
    return frame.select(
        (pl.concat_str("person_id", pl.lit("0"), separator="_") if kind == "airport" else pl.col("person_id")).alias("trip_id"),
        "person_id", pl.lit(0, dtype=pl.Int64).alias("trip_index"),
        "origin_x", "origin_y", "destination_x", "destination_y", "departure_time", "arrival_time", "mode",
        pl.lit(kind).alias("population_kind"),
        (pl.col("origin_purpose") if kind == "airport" else pl.lit("freight_loading")).alias("preceding_purpose"),
        (pl.col("destination_purpose") if kind == "airport" else pl.lit("freight_unloading")).alias("following_purpose"),
        *[pl.col(end + "_facility_id")
          for end in ("origin", "destination")], "vehicle_id",
    ).select(list(TRIP_SCHEMA)).cast(TRIP_SCHEMA)


def crossing_trips(source, residents):
    source = source.copy()
    people = residents.set_index("person_id")
    if not source.person_id.isin(people.index).all():
        raise ValueError("A fixed Swiss crossing has no resident in the prepared scenario")
    for column in ("home_x", "home_y", "household_id"):
        source[column] = source.person_id.map(people[column])
    # Correction metadata may contain additional Shapely geometries. Convert only
    # the scalar fields consumed below; coordinates are extracted separately.
    columns = ["agent_id", "departure_time", "arrival_time", "preceding_purpose",
               "following_purpose", "mode", "border_facility", "vehicle_id",
               "home_x", "home_y", "household_id"]
    attributes = source[columns].copy()
    for column in ("agent_id", "border_facility", "vehicle_id"):
        attributes[column] = attributes[column].map(facility_identifier)
    frame = pl.from_pandas(attributes).with_columns(
        pl.Series("border_x", [point.x if precise else int(point.x) for point, precise in zip(source.border_crossing_point, source.get("crossborder_corrected", pd.Series(False, index=source.index)))], dtype=pl.Float64),
        pl.Series("border_y", [point.y if precise else int(point.y) for point, precise in zip(source.border_crossing_point, source.get("crossborder_corrected", pd.Series(False, index=source.index)))], dtype=pl.Float64))
    leaving = pl.col("following_purpose") == "border"
    home = pl.concat_str(pl.lit("home"), pl.col("household_id").cast(pl.Int64).cast(pl.String))
    return frame.select(
        pl.concat_str(pl.col("agent_id"), pl.lit("0"), separator="_").alias("trip_id"),
        pl.col("agent_id").alias("person_id"), pl.lit(0, dtype=pl.Int64).alias("trip_index"),
        *[pl.when(leaving).then(pl.col("home_" + axis)).otherwise(pl.col("border_" + axis)).alias("origin_" + axis)
          for axis in ("x", "y")],
        *[pl.when(leaving).then(pl.col("border_" + axis)).otherwise(pl.col("home_" + axis)).alias("destination_" + axis)
          for axis in ("x", "y")],
        "departure_time", "arrival_time", "preceding_purpose", "following_purpose", "mode",
        pl.lit("background_crossing").alias("population_kind"),
        pl.when(leaving).then(home).otherwise(pl.col("border_facility")).alias("origin_facility_id"),
        pl.when(leaving).then(pl.col("border_facility")).otherwise(home).alias("destination_facility_id"), "vehicle_id",
    ).cast(TRIP_SCHEMA)


def validate(context):
    from .tables import implementation_token
    from . import identifiers, facility_matching
    return implementation_token(__file__, identifiers.__file__, facility_matching.__file__)


def facility_identifier(value):
    if pd.isna(value):
        return None
    return str(int(value)) if isinstance(value, Real) else str(value)
