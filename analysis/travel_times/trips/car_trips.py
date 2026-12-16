import os
import pandas as pd
import logging 
from shapely import contains_xy

logger = logging.getLogger("synpp")

def configure(context):
    context.stage("data.microcensus.trips")
    context.stage("data.microcensus.persons")
    context.stage("data.spatial.swiss_border")
    context.stage("analysis.travel_times.trips.build_highway_trips")
    context.stage("analysis.travel_times.trips.build_urban_trips")
    context.stage("analysis.travel_times.trips.build_geneva_trips")
    context.stage("analysis.travel_times.trips.build_zurich_trips")
    context.stage("analysis.travel_times.trips.build_lausanne_trips")
    context.stage("analysis.travel_times.trips.build_cities_trips")
    context.stage("analysis.travel_times.trips.build_french_trips")

def execute(context):
    logger.info("\t - Loading microcensus trip data")
    df_trips = context.stage("data.microcensus.trips")[0]
    
    ### filter weekend trips - currently disabled
    # df_persons = context.stage("data.microcensus.persons")    
    # # remove weekend trips    
    # filterout_ids = set(filterout_ids)
    # wekk_end_persons = df_persons[~df_persons["weekend"]]['person_id'].unique()
    # filterout_ids.update(wekk_end_persons)
    # df_trips = df_trips[~df_trips['person_id'].isin(filterout_ids)]

    # Apply every selection to the car-trip table that is actually returned.

    car_trips = df_trips.loc[(df_trips['crowfly_distance'] > 2000) & df_trips['mode'].eq('car')].copy()
    border = context.stage("data.spatial.swiss_border")
    car_trips = car_trips.loc[within_inland_switzerland(car_trips, border)].copy()
    from analysis.travel_times.APIs.utils import filter_daytime_trips
    car_trips = filter_daytime_trips(car_trips)

    # prepare for eqasim
    car_trips["identifier"] = car_trips["person_id"].astype(str) + "_" + car_trips["trip_id"].astype(str)
    car_trips = car_trips[['identifier', 'origin_x', 'origin_y', 'destination_x', 'destination_y', 'departure_time']]

    assert car_trips["identifier"].is_unique, "Identifiers are not unique in car trips!"
    assert car_trips[["origin_x", "origin_y", "destination_x", "destination_y", "departure_time"]].notna().all().all(), "There are NaNs in car trips!"

    # load highway, urban, and geneva trips
    highway_trips = context.stage("analysis.travel_times.trips.build_highway_trips")
    urban_trips = context.stage("analysis.travel_times.trips.build_urban_trips")
    geneva_trips = context.stage("analysis.travel_times.trips.build_geneva_trips")
    zurich_trips = context.stage("analysis.travel_times.trips.build_zurich_trips")
    lausanne_trips = context.stage("analysis.travel_times.trips.build_lausanne_trips")
    cities_trips = context.stage("analysis.travel_times.trips.build_cities_trips")
    french_trips = context.stage("analysis.travel_times.trips.build_french_trips")

    car_trips = [highway_trips, urban_trips, geneva_trips, zurich_trips, lausanne_trips, cities_trips, car_trips]
    if french_trips is not None:
        car_trips.append(french_trips)

    car_trips = pd.concat(car_trips, ignore_index=True)
    logger.info("\t - Total car trips after adding generated regional and city trips: %s", len(car_trips))

    # save to csv    
    # logger.info("\t - Saving car trips to temporary file")   
    # path_to_trips = os.path.join(context.path(), "car_trips.csv")
    # car_trips.to_csv(path_to_trips, index=False)
    # logger.info(f"\t - Car trips saved to {path_to_trips}")
    
    return car_trips


def within_inland_switzerland(trips, border):
    """Both endpoints must lie inside the original 10-km inland study area."""
    polygon = border.geometry.simplify(2000).union_all().buffer(-10_000)
    return (contains_xy(polygon, trips["origin_x"].to_numpy(), trips["origin_y"].to_numpy())
            & contains_xy(polygon, trips["destination_x"].to_numpy(), trips["destination_y"].to_numpy()))
