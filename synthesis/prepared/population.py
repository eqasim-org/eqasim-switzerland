"""Apply eligible mode choices to the shared complete scenario population."""
from dataclasses import replace
import polars as pl

# Keep established helper imports working for consumers and serializers.
from .population_base import (
    _prepare_residents,
    _append_external,
    _append_cross_border,
    _normalise_tables,
    _require_cols,
    snap_to_shared_facilities,
    _prepare_freight
)


def configure(context):
    context.stage("synthesis.prepared.population_base")
    context.config("enable_mode_choice", False)
    if context.config("enable_mode_choice"):
        context.stage("mode_choice.choices")
        context.stage("synthesis.prepared.trips")


def execute(context):

    # Read the fully assembled scenario, including all optional demand.

    population = context.stage("synthesis.prepared.population_base")
    if not context.config("enable_mode_choice"):
        return population

    # Replace following modes by key, keeping upstream scenario tables read-only.

    choices = context.stage("mode_choice.choices")
    choices = choices if isinstance(choices, pl.DataFrame) else pl.from_pandas(choices)
    eligible = context.stage("synthesis.prepared.trips").filter("mode_choice_eligible").select(
        pl.col("person_id").cast(pl.Int64), "trip_index")
    choices = choices.join(eligible, on=["person_id", "trip_index"], how="semi").select(
        "person_id", "trip_index", "mode").to_pandas()
    choices = choices.rename(columns={"trip_index": "activity_index", "mode": "chosen_mode"})
    activities = population.activities.merge(choices, on=["person_id", "activity_index"],
                                             how="left", validate="one_to_one", sort=False)
    activities["following_mode"] = activities.chosen_mode.combine_first(activities.following_mode)
    activities = activities.drop(columns="chosen_mode")

    # Return the same scenario contract with the selected domestic modes applied.

    return replace(population, activities=activities)


def validate(context):
    from .tables import implementation_token
    from . import population_base
    return implementation_token(__file__, population_base.__file__)
