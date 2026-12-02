from hashlib import sha256
from pathlib import Path

from .departure_time_utils import (load_trips, get_variation_window_min, prepare_trips_for_router, run_pt_router,
                                   compute_utilities, find_best_departure_times, 
                                   filter_trips, get_mz_departures)

def configure(context):
    context.stage("synthesis.population.trips")
    context.stage("synthesis.population.spatial.locations")
    context.stage("synthesis.population.enriched")
    context.stage("data.microcensus.trips")
    context.stage("matsim.runtime.eqasim")
    context.stage("matsim.runtime.java")
    context.stage("matsim.config.pt")
    context.stage("calibration.dmc.default")

    context.config("threads", volatile=True)
    context.config("java_memory", "50G", volatile=True)
    context.config('random_seed')


def execute(context):

    # Load the trips and preserve their original departure times.

    df_trips = load_trips(context)
    original_departures = df_trips[["person_id", "trip_index", "departure_time"]].copy()

    # Prepare the departure alternatives for trips eligible for correction.

    df_trips["variation_window_min"] = get_variation_window_min(context, df_trips)
    df_trips["departure_time"] = get_mz_departures(context, df_trips)
    df_trips = filter_trips(context, df_trips)
    router_trips = prepare_trips_for_router(context, df_trips)

    # Reuse completed PT routing from working_directory/departure_time_routing.
    # Utilities remain separate so calibration changes do not repeat routing.

    routed_trips = run_pt_router(context, router_trips)

    # Score alternatives with the bundled defaults and choose departures.

    routed_trips["utility"] = compute_utilities(context, routed_trips)
    best_departure_times = find_best_departure_times(context, routed_trips, original_departures)

    # Return departures keyed by person and trip.

    return best_departure_times[["person_id", "trip_index", "best_departure_time"]]
  



def get_best_departue_time(context, df_trips):
    df = df_trips[["person_id","trip_index"]]
    best_departures = context.stage("synthesis.population.departure_times.trips_departures")[["person_id","trip_index","best_departure_time"]]
    df = df.merge(best_departures, on=["person_id","trip_index"], how="left")
    return df["best_departure_time"].values


def validate(context):
    """Refresh scoring when utility helpers change; keep PT routing reusable."""
    return sha256(Path(__file__).with_name("departure_time_utils.py").read_bytes()).hexdigest()
