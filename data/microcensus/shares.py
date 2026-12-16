import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import os
from shapely import contains_xy
import logging

from data.microcensus import bootstrap

logger = logging.getLogger("synpp")

# BFS canton IDs; pool weighted trips, then return the same shares for each member.
CANTON_GROUPS = {
    "st_gallen_appenzell": [17, 15, 16],  # SG, AR, AI
    "glarus_schwyz": [8, 5],             # GL, SZ
    "unterwalden_uri": [6, 7, 4],        # OW, NW, UR
}

"""
This stage reads trip data from microcensus and computes modal shares.
It estimates global shares first, then shares by canton.
"""

def configure(context):
    context.stage("data.microcensus.trips")
    context.stage("data.microcensus.persons")
    context.stage("data.spatial.cantons")
    context.stage("data.spatial.simulation_region")

    context.config("use_pt_shares_upper_bound_for_cantons", default="geneva;vaud")
    context.config("use_car_shares_upper_bound_for_cantons", default="thurgau")
    if (context.config("use_pt_shares_upper_bound_for_cantons")
            or context.config("use_car_shares_upper_bound_for_cantons")):
        context.config("random_seed")
        context.config("analysis.mode_shares.confidence_level", default=0.95)
        context.config("analysis.mode_shares.bootstrap_samples", default=1000)

    context.config("include_external_population", default=True)
    if context.config("include_external_population"):
        context.stage("data.external_population.hts_trips.trips")
        context.stage("data.external_population.constants")


def execute(context):

    # Load the filtered weekday survey trips.

    final_trips = load_clean_trips(context)

    # Attach canton name.

    df_cantons = context.stage("data.spatial.cantons")[["canton_id","canton_name_en"]].copy()
    df_cantons = df_cantons.rename(columns={"canton_name_en": "canton_name"})

    df_cantons["canton_id"]  = df_cantons["canton_id"].astype(int)
    final_trips["canton_id"] = final_trips["canton_id"].astype(int)

    final_trips = pd.merge(final_trips, df_cantons, on = "canton_id",  how = "left")
    assert final_trips.canton_name.notnull().all(), "Not all persons have a canton name assigned. Check the canton data."

    # Compute global modal split shares.

    total_weighted_trips = final_trips["person_weight"].sum()
    global_mode_weights  = (
        final_trips.groupby("mode")["person_weight"]
        .sum()
        .reset_index(name = "total_weight")
    )
    global_mode_weights["mode_share"] = (global_mode_weights["total_weight"] / total_weighted_trips).round(4)
    global_modal_shares = global_mode_weights[["mode", "mode_share"]]

    # Pool the configured cantons while preserving one output row per canton.

    cantonal_modal_shares = compute_cantonal_mode_shares(final_trips)
    names = df_cantons.set_index("canton_id").canton_name
    cantonal_modal_shares.index = cantonal_modal_shares.index.map(names)
    cantonal_modal_shares.index.name = "canton_name"
    cantonal_modal_shares = cantonal_modal_shares.round(3).sort_index()

    # Raise selected PT targets to their bootstrap upper bounds, funding the
    # increase proportionally from walk and car passengers; leave car/bike fixed.

    selected = context.config("use_pt_shares_upper_bound_for_cantons")
    if selected:
        cantonal_modal_shares, audit = apply_pt_upper_bounds(
            final_trips, cantonal_modal_shares, df_cantons, selected,
            confidence_level=context.config("analysis.mode_shares.confidence_level"),
            bootstrap_samples=context.config("analysis.mode_shares.bootstrap_samples"),
            random_seed=context.config("random_seed"))
        audit.to_csv(Path(context.path()) / "pt_upper_bound_adjustments.csv", index=False)

    # Fund selected car upper bounds from walk and car passengers, preserving PT/bike.

    selected = context.config("use_car_shares_upper_bound_for_cantons")
    if selected:
        cantonal_modal_shares, audit = apply_car_upper_bounds(
            final_trips, cantonal_modal_shares, df_cantons, selected,
            confidence_level=context.config("analysis.mode_shares.confidence_level"),
            bootstrap_samples=context.config("analysis.mode_shares.bootstrap_samples"),
            random_seed=context.config("random_seed"))
        audit.to_csv(Path(context.path()) / "car_upper_bound_adjustments.csv", index=False)

    if context.config("include_external_population"):
        fr_trips       = context.stage("data.external_population.hts_trips.trips")
        ex_constants   = context.stage("data.external_population.constants")

        mode_shares_fr = fr_trips.groupby("mode", as_index = False)["trip_weight"].sum()

        mode_shares_fr["trip_weight"] = (mode_shares_fr["trip_weight"] / fr_trips["trip_weight"].sum()).round(3)
        mode_shares_fr = mode_shares_fr.rename(columns = {"trip_weight": ex_constants.canton_name})
        mode_shares_fr = mode_shares_fr.T

        mode_shares_fr.columns = mode_shares_fr.iloc[0]
        mode_shares_fr = mode_shares_fr.drop("mode")

        cantonal_modal_shares = pd.concat([cantonal_modal_shares, mode_shares_fr])

    # Define output file paths.

    global_shares_output_path   = os.path.join(context.path(), "globalModeShares.csv")
    cantonal_shares_output_path = os.path.join(context.path(), "cantonalModeShares.csv")

    # Save global modal shares.

    global_modal_shares.to_csv(global_shares_output_path, index=False)

    # Save cantonal modal shares.

    cantonal_modal_shares.index.name = "canton_name"
    cantonal_modal_shares.to_csv(cantonal_shares_output_path, index=True)

    return global_shares_output_path, cantonal_shares_output_path


def merge_same_trips(context, df):
    """Merge consecutive legs that represent the same trip for a person.

    Two legs are merged when they belong to the same person, use the same mode
    and the first leg's ``arrival_time`` equals the next leg's ``departure_time``.
    Chains of such legs are collapsed together.
    """

    if df.empty:
        return df

    # Columns we aggregate differently when merging a chain of legs
    columns_to_keep_last = ['destination_x', 'destination_y', 'arrival_time', 'purpose', 'activity_duration', 'parking_cost']
    columns_to_sum = ['crowfly_distance', 'network_distance']

    columns_to_keep_last = [c for c in columns_to_keep_last if c in df.columns]
    columns_to_sum = [c for c in columns_to_sum if c in df.columns]

    # Ensure deterministic ordering (trip_id is chronological within the person/day)
    df = df.sort_values(["person_id", "trip_id"]).reset_index(drop=True)

    # Identify whether the current leg should be merged with the previous one.
    # Using shift(1) correctly handles chains A->B->C: both B and C stay in the same group
    # because each continues the previous leg.
    merge_with_prev = (
        (df["person_id"] == df["person_id"].shift(1)) &
        (df["mode"] == df["mode"].shift(1)) &
        (df["mode"] == "car") &
        (df["departure_time"] == df["arrival_time"].shift(1))
    )

    # Start a new group when the current row does NOT merge with the previous one
    group_id = (~merge_with_prev).cumsum()

    # Build aggregation map: default to first row, override sums/lasts
    agg_map = {c: 'first' for c in df.columns}
    for c in columns_to_sum:
        agg_map[c] = 'sum'
    for c in columns_to_keep_last:
        agg_map[c] = 'last'

    merged = df.groupby(group_id, sort=False, as_index=False).agg(agg_map)
    logger.info(f"Merged trips: {len(df) - len(merged)}")
    return merged.reset_index(drop=True)


def load_clean_trips(context):
    """
    Load and filter Microcensus trips, enriching them with person attributes and applying
    quality and geographic constraints.
    This function:
    1) Loads persons and trips from the pipeline.
    2) Merges selected person attributes into the trips.
    3) Excludes trips whose ``person_id`` is in the provided ``filterout_ids`` as well as
        persons flagged as weekend (``persons['weekend'] == True``).
    4) Applies additional trip-level filters:
        - non-missing ``household_weight`` and ``person_weight``
        - ``crowfly_distance`` > 1
        - mode in ``{"car", "pt", "bike", "walk", "car_passenger"}``
    5) Keeps only trips whose origin and destination coordinates lie within the simulation
        region (loaded as a Shapely geometry from ``data.spatial.simulation_region``).
    Parameters
    ----------
    context : object
    Returns
    -------
    pandas.DataFrame
         Filtered trips DataFrame including merged person attributes.
    """
    persons = context.stage("data.microcensus.persons")
    trips, filterout_ids, persons_outside_ch, persons_crossing_the_border = context.stage("data.microcensus.trips")

    # Merge with persons
    persons = persons[['person_id', 'person_weight', 'age', 'sex',
                        'income_class', 'canton_id', 'household_weight', 'weekend']]

    trips = trips.merge(persons, how="left", on="person_id")

    # Identify weekend persons to filter out
    week_end_persons = persons[persons['weekend']]["person_id"].unique()
    filterout_ids = filterout_ids.union(set(week_end_persons))

    # remove these persons crossing the border, because they won't do mode choice anyway
    filterout_ids = filterout_ids.union(set(persons_outside_ch)).union(set(persons_crossing_the_border))

    # filter trips
    trips = trips[~trips['person_id'].isin(filterout_ids)]

    # further filter trips
    modes = ["car","pt","bike","walk","car_passenger"]
    sel = ((trips.household_weight.notna()) &
            (trips.person_weight.notna()) &
            (trips.crowfly_distance>1) &
            (trips["mode"].isin(modes)) )
    trips = trips[sel].reset_index(drop=True)

    # Keep both endpoints inside the simulated region, including external areas.

    region = context.stage("data.spatial.simulation_region").buffer(0)
    inside_origin = contains_xy(region, trips["origin_x"].values, trips["origin_y"].values)
    inside_destination = contains_xy(region, trips["destination_x"].values, trips["destination_y"].values)
    trips = trips[inside_origin & inside_destination].reset_index(drop=True)

    # merge same trips
    # trips = merge_same_trips(context, trips)
    return trips

def compute_cantonal_mode_shares(trips):
    """Pool person-weighted trips without changing anyone's residence canton."""
    members = [canton for group in CANTON_GROUPS.values() for canton in group]
    if len(members) != len(set(members)):
        raise ValueError("A canton cannot belong to more than one mode-share group")
    mapping = {canton: group[0] for group in CANTON_GROUPS.values() for canton in group}
    canton_ids = trips.canton_id.astype(int)
    group_ids = canton_ids.map(mapping).fillna(canton_ids).astype(int)
    weights = trips.groupby([group_ids.rename("canton_group"), "mode"], observed=True).person_weight.sum()
    totals = weights.groupby(level="canton_group").transform("sum")
    shares = weights.div(totals).unstack("mode", fill_value=0)
    cantons = pd.Index(sorted(canton_ids.unique()), name="canton_id")
    result = shares.reindex([mapping.get(canton, canton) for canton in cantons]).copy()
    result.index = cantons
    return result


def apply_pt_upper_bounds(trips, shares, cantons, selected, **settings):
    return apply_mode_upper_bounds(trips, shares, cantons, selected, "pt", **settings)


def apply_car_upper_bounds(trips, shares, cantons, selected, **settings):
    return apply_mode_upper_bounds(trips, shares, cantons, selected, "car", **settings)


def apply_mode_upper_bounds(trips, shares, cantons, selected, mode, **settings):
    """Modify canton calibration targets; keep the empirical survey data intact."""
    requested = {name.strip().casefold() for name in selected.split(";") if name.strip()}
    if not requested:
        return shares.copy(), pd.DataFrame()
    name_to_id = dict(zip(cantons.canton_name.str.casefold(), cantons.canton_id.astype(int)))
    unknown = requested - name_to_id.keys()
    if unknown:
        raise ValueError(f"Unknown cantons in use_{mode}_shares_upper_bound_for_cantons: {sorted(unknown)}")
    mapping = {canton: group[0] for group in CANTON_GROUPS.values() for canton in group}
    selected_groups = {mapping.get(name_to_id[name], name_to_id[name]) for name in requested}
    observations = trips[["person_id", "mode", "person_weight", "canton_id"]].rename(columns={"person_weight": "weight"}).copy()
    observations["canton_group"] = observations.canton_id.map(mapping).fillna(observations.canton_id).astype(int)
    intervals = bootstrap.compute_confidence_interval(observations, "canton_group", **settings)
    upper = intervals.loc[intervals['mode'].eq(mode)].set_index("group").upper
    result = shares.reindex(columns=bootstrap.MODES, fill_value=0).copy()
    audit = []
    for row in cantons.itertuples(index=False):
        canton, name = int(row.canton_id), row.canton_name
        group = mapping.get(canton, canton)
        if group not in selected_groups:
            continue
        if name not in result.index or group not in upper.index:
            raise ValueError(f"No usable mode-share observations for {name}")
        upper_share = float(upper.loc[group])
        if not np.isfinite(upper_share):
            raise ValueError(f"Cannot estimate a {mode} confidence bound for {name}: insufficient respondents")
        current = result.loc[name].copy()
        fixed_modes = [value for value in bootstrap.MODES if value not in (mode, 'walk', 'car_passenger')]
        remaining = 1 - current[fixed_modes].sum() - upper_share
        donors = current['walk'] + current['car_passenger']
        if remaining < -1e-12 or (donors <= 0 and abs(remaining) > 1e-12):
            raise ValueError(f"{mode} upper bound for {name} cannot be funded from walk and car_passenger alone")
        remaining = max(remaining, 0.)
        result.loc[name, mode] = upper_share
        result.loc[name, 'walk'] = remaining * current['walk'] / donors if donors else 0.
        result.loc[name, 'car_passenger'] = remaining - result.loc[name, 'walk']
        audit.append(dict(canton_id=canton, canton_name=name, **{mode + '_original': current[mode], mode + '_upper': upper_share},
                          walk_original=current['walk'], walk_adjusted=result.loc[name, 'walk'],
                          car_passenger_original=current['car_passenger'],
                          car_passenger_adjusted=result.loc[name, 'car_passenger']))
        logger.info("%s %s calibration target: %.4f -> %.4f; funded by walk/car_passenger",
                    name, mode, current[mode], upper_share)
    return result, pd.DataFrame(audit)


def validate(context):
    return hashlib.sha256(Path(bootstrap.__file__).read_bytes()).hexdigest()
