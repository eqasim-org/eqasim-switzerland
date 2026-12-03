"""Identify tours using primary-home departures as boundaries."""
import polars as pl
from mode_choice.selection.sampler import TourSampler
from mode_choice.defaults import TOUR_HOME_PURPOSE
from scripts.monitoring import monitored
from synthesis.prepared.trips import fixed_tour_leg


def configure(context):
    context.stage("mode_choice.data.trips")
    context.stage("mode_choice.defaults")


@monitored
def execute(context):

    # Assign tours before routing; secondary homes are ordinary stops in the tour.

    trips = context.stage("mode_choice.data.trips")
    if "mode_choice_eligible" in trips.columns:
        return trips.select("trip_id", "tour_index", "mode_choice_eligible")
    trips = assign_tours(trips)

    # Preserve tours containing fixed modes or border/airport activities.

    group = ["person_id", "tour_index"]
    special = fixed_tour_leg()
    return trips.select(
        "trip_id", "tour_index",
        (~special.any().over(group).alias("mode_choice_eligible"))
    )


def assign_tours(trips):
    trips = trips.sort(["person_id", "trip_index"])
    return trips.with_columns(
        pl.col("preceding_purpose").eq(TOUR_HOME_PURPOSE).fill_null(False).cast(pl.Int64)
        .cum_sum().over("person_id").alias("tour_index")
    )


def choose(trips, seed, *, assume_sorted=False, sampler=None):
    """One-shot public wrapper; calibration retains PreparedBatch directly."""
    from mode_choice.tours.prepared import PreparedBatch

    if trips.is_empty():
        return trips.select("person_id", "trip_index").with_columns(pl.lit(None, dtype=pl.String).alias("mode"))
    sampler = sampler if sampler is not None else TourSampler()
    with PreparedBatch(trips, seed, sampler, assume_sorted=assume_sorted) as prepared:
        return prepared.materialize(prepared.sample_codes())
