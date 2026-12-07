"""Collect selected native/Java itineraries for RunPopulationRouting --routes-path."""
import json
from pathlib import Path

import polars as pl

from mode_choice.defaults import ACTIVE_ROUTING_DEFAULTS
from mode_choice.routing import options

EXPORT_SCHEMA = {
    "person_id": pl.String, "trip_index": pl.Int64, "mode": pl.String,
    "origin_x": pl.Float64, "origin_y": pl.Float64,
    "destination_x": pl.Float64, "destination_y": pl.Float64,
    "departure_time": pl.Float64, "travel_time": pl.Float64,
    "travel_distance": pl.Float64, "route": pl.String,
}


def configure(context):
    options.configure_pt(context)
    context.stage('mode_choice.run')
    context.stage("mode_choice.choices")
    context.stage("synthesis.prepared.trips")
    context.stage("mode_choice.routing_variables.car")
    context.stage("mode_choice.routing_variables.pt")
    for mode in ("walk", "bike"):
        name = f"mode_choice_{mode}_routing_backend"
        context.config(name, ACTIVE_ROUTING_DEFAULTS[name])
        if context.config(name) == "java":
            context.stage(f"mode_choice.routing_variables.{mode}")


def population_routes(context):
    """Write only chosen modes and freight, keeping upstream CSVs untouched.

    Omit trip_id: mode choice uses a population-wide ID whereas Java's default
    trip_id is the local trip index. person_id + trip_index is the matching key.
    """
    choices = context.stage("mode_choice.choices")
    choices = choices if isinstance(choices, pl.DataFrame) else pl.from_pandas(choices)
    choices = choices.select(pl.col("person_id").cast(pl.String), pl.col("trip_index").cast(pl.Int64),
                             pl.col("mode").alias("chosen_mode")).lazy()
    # Fixed airport/imported/border plans also have reusable road itineraries.
    complete = context.stage("synthesis.prepared.trips").lazy().select(
        "person_id", "trip_index", "mode", "mode_choice_eligible")
    choices = complete.join(choices, on=["person_id", "trip_index"], how="left", validate="1:1").select(
        "person_id", "trip_index", pl.when(pl.col("mode_choice_eligible")).then(pl.col("chosen_mode"))
        .otherwise(pl.col("mode")).alias("chosen_mode"))
    sources = []
    for mode in ("car", "pt", "walk", "bike"):
        if mode == "car" and context.config("mode_choice_car_routing_backend") == "pandana":
            continue
        if mode == "pt" and options.pt_backend(context) != "java":
            continue
        if mode in ("walk", "bike") and context.config(f"mode_choice_{mode}_routing_backend") != "java":
            continue
        stage = f"mode_choice.routing_variables.{mode}"
        path = Path(context.path(stage)) / f"{mode}_routes.csv"
        if mode == 'car':
            path = road_routes_path(context)
        if not path.exists() and context.stage(stage).is_empty():
            continue
        routes = pl.scan_csv(path, schema_overrides=EXPORT_SCHEMA).select(*EXPORT_SCHEMA)
        routes = routes.filter(
            pl.col("route").is_not_null() & ~pl.col("route").is_in(["", "NaN", "nan", "null"])
            & pl.col("travel_time").is_finite() & (pl.col("travel_time") >= 0)
            & pl.col("travel_distance").is_finite() & (pl.col("travel_distance") >= 0)
        ).join(choices, on=["person_id", "trip_index"], how="left", validate="m:1", maintain_order="left")
        if mode == "car":
            # Passengers reuse the same path without adding another vehicle to
            # the assignment. Retag only selected passenger itineraries.
            routes = routes.filter((pl.col("mode") == "truck") | (pl.col("mode") == pl.col("chosen_mode"))
                                   | ((pl.col("mode") == "car") & (pl.col("chosen_mode") == "car_passenger")))
            passenger = pl.col("chosen_mode") == "car_passenger"
            routes = routes.with_columns(
                pl.when(passenger).then(pl.lit("car_passenger")).otherwise(pl.col("mode")).alias("mode"),
                pl.coalesce(pl.when(passenger).then(pl.col("route")).otherwise(None)
                            .map_elements(passenger_route, return_dtype=pl.String), pl.col("route")).alias("route"),
            )
        else:
            routes = routes.filter(pl.col("mode") == pl.col("chosen_mode"))
        sources.append(routes.select(*EXPORT_SCHEMA))
    target = Path(context.path()) / "mode_choice_routes.csv"
    (pl.concat(sources) if sources else pl.DataFrame(schema=EXPORT_SCHEMA).lazy()).sink_csv(target)
    return str(target.resolve())


def road_routes_path(context):
    """Use the final congestion assignment when network calibration rerouted cars."""
    pointer = Path(context.path('mode_choice.run')) / 'network_routing.json'
    if pointer.is_file():
        path = Path(json.loads(pointer.read_text())['routes'])
        if not path.is_file():
            raise FileNotFoundError(f'Missing final network-calibration road routes: {path}')
        return path
    return Path(context.path('mode_choice.routing_variables.car')) / 'car_routes.csv'


def passenger_route(value):
    """Equivalent to the server's car_passenger wrapper, without routing again."""
    try:
        itinerary = json.loads(value)
    except json.JSONDecodeError:
        return value
    if (not isinstance(itinerary, dict) or itinerary.get("mode") != "car"
            or not isinstance(itinerary.get("parts"), list) or len(itinerary["parts"]) != 1
            or not isinstance(itinerary["parts"][0], dict)):
        return value
    itinerary["mode"] = "car_passenger"
    for part in itinerary["parts"]:
        part["mode"] = "car_passenger"
        if part.get("routingMode") == "car":
            part["routingMode"] = "car_passenger"
    return json.dumps(itinerary, separators=(",", ":"))
