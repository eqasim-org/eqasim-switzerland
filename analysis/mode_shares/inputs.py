"""Read the final pre-simulation population using the production table contracts."""
import numpy as np
import polars as pl
from synthesis.prepared.trips import get_all_trips


def prepared_trips(population, households):
    """Analyze selectable scenario demand, without MATSim serialization or background legs."""

    # Attach household attributes without modifying the prepared tables.

    persons = population.persons.copy()
    persons = persons.loc[~persons.person_type.isin(['crossborder', 'freight'])].copy()
    persons['person_id'] = persons.person_id.astype(str)
    members = households.members.copy()
    members['person_id'] = members.person_id.astype(str)
    attributes = members.merge(households.households[['household_id', 'canton_id', 'canton_name', 'income_class']],
                               on='household_id', how='left', validate='many_to_one')
    persons = persons.drop(columns=['canton_id', 'canton_name', 'income_class'], errors='ignore').merge(
        attributes.drop(columns='household_id'), on='person_id', how='left', validate='one_to_one')

    # Use the same trip inventory and eligibility policy as population mode choice.

    trips = get_all_trips(population).filter("mode_choice_eligible").select(
        "person_id", "trip_id", pl.col("trip_index").alias("activity_index"),
        "origin_x", "origin_y", "destination_x", "destination_y", "mode",
        pl.col("following_purpose").alias("purpose"),
    ).to_pandas()
    trips = trips.merge(persons[['person_id', 'age', 'sex', 'home_x', 'home_y', 'income_class', 'canton_id', 'canton_name']],
                        on='person_id', how='inner', validate='many_to_one')

    # Return the analyzer's normalized, unweighted population trip schema.

    return normalize_trips(trips)


def mode_choice_trips(features, choices):
    """Read saved eligible trip attributes and replace modes by their exact trip keys."""
    columns = ['trip_id', 'person_id', 'trip_index', 'origin_x', 'origin_y', 'destination_x',
               'destination_y', 'following_purpose', 'age', 'sex', 'home_x', 'home_y',
               'income_class', 'canton_id', 'canton_name_en']
    frame = features.select(columns).join(choices, on='trip_id', how='left', validate='1:1')
    if frame.height != choices.height or frame['mode'].null_count():
        raise ValueError('Saved choices must cover the exact eligible trip attributes')
    trips = frame.with_columns(pl.col('person_id').cast(pl.String)).rename({
        'trip_index': 'activity_index', 'following_purpose': 'purpose',
        'canton_name_en': 'canton_name'}).to_pandas()
    return normalize_trips(trips)


def normalize_trips(trips):
    """Use the same population cohort for live and saved eqasim mode-share analysis."""
    trips = trips.copy()
    trips['purpose'] = trips.purpose.str.replace('_secondary', '', regex=False)
    trips['euclidean_distance_km'] = np.hypot(trips.destination_x-trips.origin_x, trips.destination_y-trips.origin_y)/1000
    trips = trips.loc[trips['mode'].isin(['car','pt','walk','bike','car_passenger'])
                      & trips.purpose.isin(['work','home','other','shop','education','leisure'])
                      & np.isfinite(trips.euclidean_distance_km) & trips.euclidean_distance_km.gt(.001)].copy()
    trips['person_weight'] = 1.0
    return trips.rename(columns={'person_id':'person'}).reset_index(drop=True)
