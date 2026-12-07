"""Shared survey preparation for jointly trained destination experts."""

import numpy as np
from . import feature_encoding as encoding
from .tools import CompactOriginSupply, training_mobility
from .training_split import shared_test_people
from .trip_distances import spatial_training_trips
from .hierarchical_utils import SECONDARY_ACTIVITIES


def configure(context):
    context.config("secondary_nn_use_target_distance", True)
    context.config("random_seed")
    context.config("secondary_nn_match_max_m", 250.0)
    context.config("consider_opening_hours", True)
    context.config("opening_hours_tolerance_minutes", 10.0)
    if context.config("consider_opening_hours"):
        context.stage("synthesis.population.destinations_opening_hours")
    context.stage("synthesis.population.destinations")
    for name in [
        "data.microcensus.persons",
        "data.microcensus.secondary_trips",
        "data.constants",
        "synthesis.population.spatial.secondary_nn.mz_chains",
        "synthesis.population.spatial.secondary_nn.mobility",
        "synthesis.population.spatial.secondary_nn.h3",
    ]:
        context.stage(name)


def execute(context):

    # Preserve complete diaries upstream; exclude unusable spatial labels and common test people here.

    seed = int(context.config("random_seed"))
    persons = context.stage("data.microcensus.persons").copy()
    persons = persons.loc[
        ~persons.weekend & ~shared_test_people(persons.person_id, seed)
    ].copy()
    trips = spatial_training_trips(context.stage("data.microcensus.secondary_trips"))
    trips = trips.loc[
        trips.purpose.isin(SECONDARY_ACTIVITIES)
        & trips.person_id.isin(persons.person_id)
    ].copy()
    chains = context.stage("synthesis.population.spatial.secondary_nn.mz_chains")
    frame = trips.merge(
        chains,
        on=["person_id", "trip_id"],
        validate="one_to_one",
        suffixes=("", "_chain"),
    )
    attributes = [
        "person_id",
        "age",
        "sex",
        "employed",
        "car_availability",
        "income_class",
        "home_x",
        "home_y",
        "work_x",
        "work_y",
        "person_weight",
    ]
    frame = frame.merge(persons[attributes], on="person_id", validate="many_to_one")
    frame["car_availability"] = (
        frame.car_availability != context.stage("data.constants").CAR_AVAILABILITY_NEVER
    )

    # Fine-cell labels must correspond to an eligible catalogue facility, not an empty survey cell.

    from scipy.spatial import cKDTree
    from .tools import destination_offer_masks, base_activity_purpose

    data = context.stage("synthesis.population.spatial.secondary_nn.h3")[0][
        "destinations"
    ]
    destinations = context.stage(
        "synthesis.population.destinations_opening_hours"
        if context.config("consider_opening_hours")
        else "synthesis.population.destinations"
    )
    catalogue = data[["destination_id", "level_0", "level_1", "level_2"]].merge(
        destinations, on="destination_id", validate="one_to_one"
    )
    offers = destination_offer_masks(catalogue)
    from .joint_policy import OpeningEligibility

    h3_data, levels, _ = context.stage("synthesis.population.spatial.secondary_nn.h3")
    policy = OpeningEligibility(
        h3_data,
        levels,
        destinations,
        context.config("opening_hours_tolerance_minutes") * 60.0,
    )
    for column in ["destination_level_0", "destination_level_1", "destination_level_2"]:
        frame[column] = None
    frame["destination_match_m"] = np.inf
    for purpose, indices in frame.groupby("purpose", observed=True).groups.items():
        pool = catalogue.loc[offers[base_activity_purpose(purpose)]].reset_index(
            drop=True
        )
        if pool.empty:
            continue
        xy = np.asarray([[point.x, point.y] for point in pool.geometry])
        targets = frame.loc[indices, ["destination_x", "destination_y"]].to_numpy()
        nearest = cKDTree(xy).query_ball_point(
            targets, float(context.config("secondary_nn_match_max_m"))
        )
        for j, index in enumerate(indices):
            row = frame.loc[index]
            candidates = np.asarray(nearest[j], np.int64)
            if not len(candidates):
                continue
            distance = np.linalg.norm(xy[candidates] - targets[j], axis=1)
            eligible = policy.facility_mask(
                purpose,
                pool.iloc[candidates].destination_id,
                row.arrival_time,
                row.activity_duration_h * 3600.0,
            )
            matches = np.flatnonzero(eligible)
            if not len(matches):
                continue
            choice = int(matches[np.argmin(distance[matches])])
            frame.loc[index, "destination_match_m"] = distance[choice]
            for level in range(3):
                frame.loc[index, f"destination_level_{level}"] = pool.iloc[
                    candidates[choice]
                ][f"level_{level}"]
    matched = frame.destination_match_m <= float(
        context.config("secondary_nn_match_max_m")
    )
    audit = (
        frame.assign(matched=matched)
        .groupby("purpose", observed=True)
        .agg(
            trips=("person_id", "size"),
            matched=("matched", "sum"),
            weight=("person_weight", "sum"),
        )
    )
    audit["matched_weight"] = (
        frame.loc[matched].groupby("purpose", observed=True).person_weight.sum()
    )
    audit = audit.fillna(0).reset_index().to_dict("records")
    frame = frame.loc[matched].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No eligible joint spatial training observations")

    # Reserve common stopping people before fitting scalers; untouched test people are already absent.

    holdout = shared_test_people(frame.person_id, seed + 104729)
    if not holdout.any() or holdout.all():
        raise ValueError(
            "Joint training needs both development and reserved validation people"
        )
    supply = CompactOriginSupply.from_context(context)
    origin_context = supply.matrix(frame.origin_x, frame.origin_y)
    mobility = training_mobility(context, frame)
    static_scaler = dynamic_scaler = None
    arrays = None
    for selection in [np.flatnonzero(~holdout), np.arange(len(frame))]:
        block = frame.iloc[selection]
        arrays = encoding.fit_person_trip_matrix(
            age=block.age,
            sex=block.sex,
            employed=block.employed,
            car_availability=block.car_availability,
            income_class=block.income_class,
            daily_longest=block.daily_longest_distance_from_home,
            daily_total=block.daily_crowfly_total,
            daily_longest_work=block.daily_longest_distance_from_work,
            activity_chain_matrix=np.stack(block.activity_chain)[
                :, : encoding.ACTIVITY_CHAIN_N
            ],
            consumed_before=block.crowfly_consumed_before_trip,
            trip_position=block.trip_position_class,
            departure_time=block.departure_time_normalized,
            activity_duration_h=block.activity_duration_h,
            target_distance=block.target_distance,
            purpose_series=block.purpose,
            origin_purpose_series=block.origin_purpose,
            purpose_categories=SECONDARY_ACTIVITIES,
            use_target_distance=context.config("secondary_nn_use_target_distance"),
            chain_state_matrix=np.stack(block.chain_state),
            mobility_matrix=mobility[selection],
            origin_context=origin_context[selection],
            random_state=seed,
            person_static_scaler=static_scaler,
            person_dynamic_scaler=dynamic_scaler,
        )
        static_scaler, dynamic_scaler = arrays[3:5]
    dynamic_scaler.origin_supply = supply

    # Return aligned compact arrays; candidate stages reference these rows rather than duplicating persons.

    return dict(
        frame=frame,
        person_static=arrays[1],
        person_dynamic=arrays[2],
        static_scaler=static_scaler,
        dynamic_scaler=dynamic_scaler,
        person_cols=arrays[5],
        holdout=holdout,
        mobility=mobility,
        opening_policy=policy,
        matching_audit=audit,
    )


def validate(context):
    from .joint_policy import schema_fingerprint

    return schema_fingerprint()
