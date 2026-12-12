"""Apply mode choices and active-mode distance limits before scenario export."""
from dataclasses import replace
import logging

import numpy as np
import pandas as pd
import polars as pl

from .trips import ACTIVE_MODE_LIMITS_M, single_leg_trips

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

logger = logging.getLogger("synpp")


def configure(context):
    context.stage("synthesis.prepared.population_base")
    context.stage("synthesis.prepared.trips")
    context.config("enable_mode_choice", False)
    if context.config("enable_mode_choice"):
        context.stage("mode_choice.choices")


def execute(context):

    # Read the fully assembled scenario, including all optional demand.

    population = context.stage("synthesis.prepared.population_base")
    if not context.config("enable_mode_choice"):
        return limit_active_modes(population, context.stage("synthesis.prepared.trips"))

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

    # Apply the distance limits after mode choice, including optional populations.

    return limit_active_modes(replace(population, activities=activities),
                              context.stage("synthesis.prepared.trips"))


def validate(context):
    from .tables import implementation_token
    from . import population_base, trips
    return implementation_token(__file__, population_base.__file__, trips.__file__)


def limit_active_modes(population, trips):
    """Apply crow-fly limits to the actual tables consumed by MATSim writers."""
    lookup = trips.select("person_id", "trip_index", (
        (pl.col("destination_x") - pl.col("origin_x")) ** 2
        + (pl.col("destination_y") - pl.col("origin_y")) ** 2).alias("distance_squared"))
    lookup = lookup.to_pandas().set_index(["person_id", "trip_index"]).distance_squared
    updates = {}
    activities = population.activities
    modes = corrected_active_modes(activities.following_mode, activities.person_id,
                                   activities.activity_index, lookup)
    if modes is not None:
        updates["activities"] = activities.assign(following_mode=modes)
    for kind in ("freight", "lcv", "airport"):
        frame = getattr(population, kind + "_trips")
        if frame is None or frame.empty or not frame['mode'].isin(ACTIVE_MODE_LIMITS_M).any():
            continue
        indexed = single_leg_trips(frame, kind, getattr(population, kind + "_vehicles"))
        modes = corrected_active_modes(frame['mode'], indexed['person_id'].to_numpy(),
                                       indexed['trip_index'].to_numpy(), lookup)
        if modes is not None:
            updates[kind + "_trips"] = frame.assign(mode=modes)
    frame = population.background_crossings
    if frame is not None and not frame.empty:
        modes = corrected_active_modes(frame['mode'], frame.agent_id, np.zeros(len(frame), dtype=int), lookup)
        if modes is not None:
            updates["background_crossings"] = frame.assign(mode=modes)
    return replace(population, **updates) if updates else population


def corrected_active_modes(modes, person_ids, trip_indices, distances):
    """Return corrected modes in source row order, leaving threshold values eligible."""
    rows = np.flatnonzero(modes.isin(ACTIVE_MODE_LIMITS_M).to_numpy())
    if not len(rows):
        return None
    keys = pd.MultiIndex.from_arrays([np.asarray(person_ids)[rows].astype(str), np.asarray(trip_indices)[rows]])
    squared = distances.reindex(keys).to_numpy()
    changed = np.zeros(len(rows), dtype=bool)
    for mode, limit in ACTIVE_MODE_LIMITS_M.items():
        changed |= modes.iloc[rows].eq(mode).to_numpy(dtype=bool) & (squared > limit**2)
    if not changed.any():
        return None
    result = modes.astype(object).copy()
    result.iloc[rows[changed]] = "pt"
    logger.info("Changed %d long walk/bike trips to PT before scenario export", changed.sum())
    return result
