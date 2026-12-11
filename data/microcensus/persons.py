import numpy as np
import pandas as pd
import pyproj
import geopandas as gpd
import data.microcensus.income
import data.utils
import logging

logger = logging.getLogger("synpp")


def reported_education_location(raw):
    """Retain the education address reported independently of the diary day.

    MZ 2015 database documentation, Zielpersonen: AU_X/AU_Y are the education
    place in WGS84, AU_LND its country, AU_QAL its geocoding quality. Missing
    codes must not be transformed into locations or zero-length commutes.
    """
    x = pd.to_numeric(raw["AU_X"], errors="coerce")
    y = pd.to_numeric(raw["AU_Y"], errors="coerce")
    country = pd.to_numeric(raw["AU_LND"], errors="coerce")
    quality = pd.to_numeric(raw["AU_QAL"], errors="coerce")
    valid = (np.isfinite(x) & np.isfinite(y) & x.between(-180, 180) & y.between(-90, 90)
             & ~x.isin([-99, -98, -97, -96, -95, 0])
             & ~y.isin([-99, -98, -97, -96, -95, 0]) & country.gt(0) & quality.gt(0))
    result = pd.DataFrame(index=raw.index)
    result["education_x"], result["education_y"] = np.nan, np.nan
    transformer = pyproj.Transformer.from_crs(4326, 2056, always_xy=True)
    if valid.any():
        east, north = transformer.transform(x.loc[valid].to_numpy(), y.loc[valid].to_numpy())
        result.loc[valid, "education_x"] = east
        result.loc[valid, "education_y"] = north
    result["education_country_code"] = country
    result["education_location_quality"] = quality
    return result


def configure(context):
    context.config("data_path")
    context.config("random_seed")

    context.stage("data.microcensus.households")
    context.stage("data.microcensus.trips")
    context.stage("data.spatial.swiss_border")
    context.stage("data.constants")

def execute(context):
    data_path = context.config("data_path")
    c         = context.stage("data.constants")

    df_mz_persons = pd.read_csv(
        "%s/microcensus/zielpersonen.csv" % data_path,
        sep = ",", encoding = "latin1", parse_dates = ["USTag"]
    )

    df_mz_persons["age"] = df_mz_persons["alter"]
    df_mz_persons["sex"] = df_mz_persons["gesl"] - 1 # Make zero-based
    df_mz_persons["person_id"] = df_mz_persons["HHNR"]
    df_mz_persons["person_weight"] = df_mz_persons["WP"]
    df_mz_persons["date"] = df_mz_persons["USTag"]

    # Retain the reported count so downstream stages can identify missing
    # processed diaries without reopening the raw survey file.
    df_mz_persons["reported_trip_count"] = pd.to_numeric(df_mz_persons["T_WEGE"], errors="raise")

    df_mz_persons["is_swiss"] = (df_mz_persons["nation"] == 8100)

    columns = ["person_id", "person_weight", "age", "sex", "date", "is_swiss", "reported_trip_count"]

    # Marital status
    df_mz_persons.loc[df_mz_persons["zivil"] == 1, "marital_status"] = c.MARITAL_STATUS_SINGLE
    df_mz_persons.loc[df_mz_persons["zivil"] == 2, "marital_status"] = c.MARITAL_STATUS_MARRIED
    df_mz_persons.loc[df_mz_persons["zivil"] == 3, "marital_status"] = c.MARITAL_STATUS_SEPARATE
    df_mz_persons.loc[df_mz_persons["zivil"] == 4, "marital_status"] = c.MARITAL_STATUS_SEPARATE
    df_mz_persons.loc[df_mz_persons["zivil"] == 5, "marital_status"] = c.MARITAL_STATUS_SINGLE
    df_mz_persons.loc[df_mz_persons["zivil"] == 6, "marital_status"] = c.MARITAL_STATUS_MARRIED
    df_mz_persons.loc[df_mz_persons["zivil"] == 7, "marital_status"] = c.MARITAL_STATUS_SEPARATE

    columns.append("marital_status")

    # Driving license
    df_mz_persons["driving_license"] = df_mz_persons["f20400a"] == 1

    columns.append("driving_license")

    # Learning driving license
    df_mz_persons["learning_driving_license"] = df_mz_persons["f20400c"] == 1

    columns.append("learning_driving_license")

    # Car availability
    df_mz_persons["car_availability"] = c.CAR_AVAILABILITY_NEVER
    df_mz_persons.loc[df_mz_persons["f42100e"] == 1, "car_availability"] = c.CAR_AVAILABILITY_ALWAYS
    df_mz_persons.loc[df_mz_persons["f42100e"] == 2, "car_availability"] = c.CAR_AVAILABILITY_SOMETIMES
    df_mz_persons.loc[df_mz_persons["f42100e"] == 3, "car_availability"] = c.CAR_AVAILABILITY_NEVER

    columns.append("car_availability")

    # bike availability
    df_mz_persons["bike_availability"] = c.BIKE_AVAILABILITY_NEVER
    df_mz_persons.loc[df_mz_persons["f42100a"] == 1, "bike_availability"] = c.BIKE_AVAILABILITY_ALWAYS
    df_mz_persons.loc[df_mz_persons["f42100a"] == 2, "bike_availability"] = c.BIKE_AVAILABILITY_SOMETIMES
    df_mz_persons.loc[df_mz_persons["f42100a"] == 3, "bike_availability"] = c.BIKE_AVAILABILITY_NEVER

    columns.append("bike_availability")

    # Employment (TODO: I know that LIMA uses a more fine-grained category here)
    df_mz_persons["employed"] = df_mz_persons["f40800_01"] != -99

    columns.append("employed")

    # Infer age class
    df_mz_persons["age_class"] = np.digitize(df_mz_persons["age"], c.AGE_CLASS_UPPER_BOUNDS)

    columns.append("age_class")

    # Fix marital status
    data.utils.fix_marital_status(df_mz_persons, c)

    # Day of the observation
    df_mz_persons["weekend"] = False
    df_mz_persons.loc[df_mz_persons["tag"] >= 6, "weekend"] = True

    df_mz_persons["workday"] = False
    df_mz_persons.loc[df_mz_persons["tag"] <= 5, "workday"] = True

    df_mz_persons["day"] = "Monday"
    df_mz_persons.loc[df_mz_persons["tag"] == 2, "day"] = "Tuesday"
    df_mz_persons.loc[df_mz_persons["tag"] == 3, "day"] = "Wednesday"
    df_mz_persons.loc[df_mz_persons["tag"] == 4, "day"] = "Thursday"
    df_mz_persons.loc[df_mz_persons["tag"] == 5, "day"] = "Friday"
    df_mz_persons.loc[df_mz_persons["tag"] == 6, "day"] = "Saturday"
    df_mz_persons.loc[df_mz_persons["tag"] == 7, "day"] = "Sunday"

    columns.append("weekend")
    columns.append("workday")
    columns.append("day")

    # Here we extract a bit more than Kirill, but most likely it will be useful later

    df_mz_persons["subscriptions_ga"]      = df_mz_persons["f41610a"] == 1
    df_mz_persons["subscriptions_halbtax"] = df_mz_persons["f41610b"] == 1
    df_mz_persons["subscriptions_verbund"] = df_mz_persons["f41610c"] == 1
    df_mz_persons["subscriptions_strecke"] = df_mz_persons["f41610d"] == 1
    # A reported network pass determines the ownership class even if the route answer is missing.
    df_mz_persons["regional_pass_answer_valid"] = (
        df_mz_persons["subscriptions_verbund"] |
        (df_mz_persons["f41610c"].eq(2) & df_mz_persons["f41610d"].isin([1, 2]))
    )
    columns.append("regional_pass_answer_valid")
    df_mz_persons["subscriptions_gleis7"]  = df_mz_persons["f41610e"] == 1
    df_mz_persons["subscriptions_junior"]  = df_mz_persons["f41610f"] == 1
    df_mz_persons["subscriptions_other"]   = df_mz_persons["f41610g"] == 1

    # GA or Junior takes precedence. The Half Fare question is skipped for children in MZ 2015.
    child = df_mz_persons["age"].lt(16)
    reported_ga = df_mz_persons["subscriptions_ga"] | (child & df_mz_persons["subscriptions_junior"])
    no_ga = df_mz_persons["f41610a"].eq(2) & (~child | df_mz_persons["f41610f"].eq(2))
    half_fare_known = df_mz_persons["f41610b"].isin([1, 2]) | (child & df_mz_persons["f41610b"].eq(-99))
    df_mz_persons["ga_half_fare_answer_valid"] = reported_ga | (no_ga & half_fare_known)
    columns.append("ga_half_fare_answer_valid")

    df_mz_persons["subscriptions_ga_class"]      = df_mz_persons["f41651"] == 1
    df_mz_persons["subscriptions_verbund_class"] = df_mz_persons["f41653"] == 1
    df_mz_persons["subscriptions_strecke_class"] = df_mz_persons["f41654"] == 1

    columns.extend(["subscriptions_ga", "subscriptions_halbtax", "subscriptions_verbund", "subscriptions_strecke", "subscriptions_gleis7", "subscriptions_junior",
                    "subscriptions_other", "subscriptions_ga_class", "subscriptions_verbund_class", "subscriptions_strecke_class"])
    
    # Summary of PT subscriptions - matching with classification from ARE synpop
    df_mz_persons["subscriptions"] = "null"
    df_mz_persons.loc[df_mz_persons["subscriptions_ga"],            "subscriptions"] = "GA"
    df_mz_persons.loc[df_mz_persons["subscriptions_ga_class"],      "subscriptions"] = "GA"
    df_mz_persons.loc[df_mz_persons["subscriptions_halbtax"],       "subscriptions"] = "HTA"
    df_mz_persons.loc[df_mz_persons["subscriptions_verbund"],       "subscriptions"] = "VA"
    df_mz_persons.loc[df_mz_persons["subscriptions_verbund_class"], "subscriptions"] = "VA"
    df_mz_persons.loc[(df_mz_persons["subscriptions_halbtax"]) & ((df_mz_persons["subscriptions_verbund"]) | (df_mz_persons["subscriptions_verbund_class"])), "subscriptions"] = "HTA+VA"

    columns.append("subscriptions")

    # Education
    df_mz_persons["highest_education"]                                                               = "secondary"
    df_mz_persons.loc[df_mz_persons["HAUSB"].isin([1, 2, 3, 4]), "highest_education"]                = "primary"
    df_mz_persons.loc[df_mz_persons["HAUSB"].isin([5, 6, 7, 8, 9, 10, 11, 12]), "highest_education"] = "secondary"
    df_mz_persons.loc[df_mz_persons["HAUSB"].isin([13, 14, 15, 16]), "highest_education"]            = "tertiary_professional"
    df_mz_persons.loc[df_mz_persons["HAUSB"].isin([17, 18, 19]), "highest_education"]                = "tertiary_academic"
    df_mz_persons["highest_education"] = df_mz_persons["highest_education"].astype("category")

    columns.append("highest_education")

    # Employment status
    df_mz_persons.loc[:, "employment_status"]                                                                   = 0
    df_mz_persons.loc[df_mz_persons["f40800_01"] == 5, "employment_status"]                                     = 3
    df_mz_persons.loc[(df_mz_persons["f40800_01"] < 5) & (df_mz_persons["f40800_01"] > 0), "employment_status"] = 1
    df_mz_persons.loc[df_mz_persons["age"]<15, "employment_status"]                                             = 2
    df_mz_persons.loc[(df_mz_persons["f41001a"]==32) | (df_mz_persons["f41001b"]==32), "employment_status"]     = 2
    df_mz_persons.loc[(df_mz_persons["f41000a"]==32) | (df_mz_persons["f41000b"]==32), "employment_status"]     = 3

    columns.append("employment_status")

    # work location
    coords = df_mz_persons[["A_X", "A_Y"]].values
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:2056")
    x, y = transformer.transform(coords[:, 1], coords[:, 0])
    df_mz_persons.loc[:, "work_x"] = x
    df_mz_persons.loc[:, "work_y"] = y

    columns.extend(["work_x", "work_y"])

    # A usual school address exists for many students even on a nonattendance
    # day. Keep it separate from the education destination observed in trips.
    education = reported_education_location(df_mz_persons)
    for column in education:
        df_mz_persons[column] = education[column]
    columns.extend(education.columns)

    # Parking
    df_mz_persons["parking_work"] = "unknown"
    df_mz_persons.loc[df_mz_persons["f41300"] == 1, "parking_work"] = "free"
    df_mz_persons.loc[df_mz_persons["f41300"] == 2, "parking_work"] = "paid"
    df_mz_persons.loc[df_mz_persons["f41300"] == 3, "parking_work"] = "no"
    df_mz_persons["parking_work"] = df_mz_persons["parking_work"].astype("category")

    df_mz_persons["parking_education"] = "unknown"
    df_mz_persons.loc[df_mz_persons["f41301"] == 1, "parking_education"] = "free"
    df_mz_persons.loc[df_mz_persons["f41301"] == 2, "parking_education"] = "paid"
    df_mz_persons.loc[df_mz_persons["f41301"] == 3, "parking_education"] = "no"
    df_mz_persons["parking_education"] = df_mz_persons["parking_education"].astype("category")

    df_mz_persons["parking_cost_work"] = np.maximum(0, df_mz_persons["f41400"].astype(float))
    df_mz_persons["parking_cost_education"] = np.maximum(0, df_mz_persons["f41401"].astype(float))
    df_mz_persons["occupation"] = df_mz_persons["ISCO_08"]
    
    # BSTELL codes
    # -99	-99.Alter der Zielperson < 15 Jahre
    # -98	-98.keine Antwort
    # -97	-97.weiss nicht
    # 11	11.Selbständige/Selbständiger mit Arbeitnehmer(n)
    # 12	12.Selbständige/Selbständiger ohne Arbeitnehmer
    # 20	20.Mitarbeitendes Familienmitglied
    # 31	31.Arbeitnehmerin / Arbeitnehmer in Unternehmensleitung
    # 32	32.Arbeitnehmerin / Arbeitnehmer mit Vorgesetztenfunktion
    # 33	33.Arbeitnehmerin / Arbeitnehmer ohne Vorgesetztenfunktion
    # 40	40.Lehrtochter / Lehrling
    # 50	50.Erwerbslose / Erwerbsloser
    # 60	60.Nichterwerbspersonen (falls >= 15 Jahre alt)

    df_mz_persons["job_position"] = df_mz_persons["BSTELL"]
    columns.extend(["parking_work", "parking_education", "parking_cost_work", "parking_cost_education", "occupation", "job_position"])

    # Wrap up
    df_mz_persons = df_mz_persons[columns]

    # Merge in the other data sets
    df_mz_households = context.stage("data.microcensus.households")
    df_mz_trips, filterout_person_ids, persons_outside_ch, persons_crossing_the_border = context.stage("data.microcensus.trips")

    df_mz_persons = pd.merge(df_mz_persons, df_mz_households)
    df_mz_persons = data.microcensus.income.impute(
        df_mz_persons, random_seed=context.config("random_seed"))

    initial_size = len(df_mz_persons)

    # This will only filter out persons that do not have enough information in the trips file
    # it will still keep persons that did not report any trips
    df_mz_persons = df_mz_persons[~df_mz_persons["person_id"].isin(filterout_person_ids)]

    #if context.config("weekend"):
    #    df_mz_persons = df_mz_persons[df_mz_persons["weekend"]]
    #else:
    #    df_mz_persons = df_mz_persons[~df_mz_persons["weekend"]]

    then_size = len(df_mz_persons)
    home_ids = set(df_mz_persons["person_id"]) - set(df_mz_trips["person_id"])

    # Note: Around 7000 of them are those, which do not even have an activity chain in the first place
    # because they have not been asked.
    logger.info("  Removed %d (%.2f%%) persons from MZ because of insufficient trip data" % (
        len(filterout_person_ids), 100.0 * len(filterout_person_ids) / initial_size
    ))
    
    logger.info("  Percentage of agents staying home (not weighted): %d (%.2f%%)" % (
        len(home_ids), 100.0 * len(home_ids) / then_size
    ))

    # Add car passenger flag
    car_passenger_ids = df_mz_trips.loc[df_mz_trips["mode"] == "car_passenger", "person_id"].unique()
    df_mz_persons["is_car_passenger"] = df_mz_persons["person_id"].isin(car_passenger_ids)

    # Commute distance
    df_mz_persons["commute_distance"] = -1.0
    employed = df_mz_persons["employed"]
    df_mz_persons.loc[employed, "commute_distance"] = np.sqrt(
        (df_mz_persons.loc[employed, "work_x"] - df_mz_persons.loc[employed, "home_x"]) ** 2 +
        (df_mz_persons.loc[employed, "work_y"] - df_mz_persons.loc[employed, "home_y"]) ** 2
    ).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    df_mz_persons["education_commute_distance"] = np.hypot(
        df_mz_persons.education_x - df_mz_persons.home_x,
        df_mz_persons.education_y - df_mz_persons.home_y)
    columns.append("education_commute_distance")

    # Flag persons completely outside of Switzerland and those crossing the border
    df_mz_persons.loc[:, "is_outside_of_switzerland"] = df_mz_persons["person_id"].isin(persons_outside_ch)
    df_mz_persons.loc[:, "is_crossing_the_border"]    = df_mz_persons["person_id"].isin(persons_crossing_the_border)
    columns.extend(["is_outside_of_switzerland", "is_crossing_the_border"])
    
    # Work_location_type
    df_mz_persons["work_location_type"] = "none"    
    df_mz_persons.loc[employed, "work_location_type"] = "fixed"

    # 1.those working from different locations
    # 1.1 they have secondary work
    moving = df_mz_trips[(df_mz_trips.purpose=="work_secondary")|(df_mz_trips.origin_purpose=="work_secondary")].person_id.unique()
    df_mz_persons.loc[employed & df_mz_persons["person_id"].isin(moving), "work_location_type"] = "moving"    
    
    # 1.2 trips to work don't go to the declared work location
    work_trips = df_mz_trips[df_mz_trips.purpose.isin(["work","work_secondary"])].copy()
    work_trips = work_trips.merge(df_mz_persons[["person_id", "work_x", "work_y"]], on="person_id", how="left")
    work_trips["distance_from_work_to_work"] = np.sqrt(
        (work_trips["destination_x"] - work_trips["work_x"]) ** 2 +
        (work_trips["destination_y"] - work_trips["work_y"]) ** 2
    ).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    moving2 = work_trips[work_trips["distance_from_work_to_work"] > 10].person_id.unique()
    df_mz_persons.loc[employed & df_mz_persons["person_id"].isin(moving2), "work_location_type"] = "moving"
    
    # 1.3 trips from work don't start from the declared work location
    work_trips = df_mz_trips[df_mz_trips.origin_purpose.isin(["work","work_secondary"])].copy()
    work_trips = work_trips.merge(df_mz_persons[["person_id", "work_x", "work_y"]], on="person_id", how="left")
    work_trips["distance_from_work_to_work"] = np.sqrt(
        (work_trips["origin_x"] - work_trips["work_x"]) ** 2 +
        (work_trips["origin_y"] - work_trips["work_y"]) ** 2
    ).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    moving3 = work_trips[work_trips["distance_from_work_to_work"] > 10].person_id.unique()
    df_mz_persons.loc[employed & df_mz_persons["person_id"].isin(moving3), "work_location_type"] = "moving"

    # 2.add employed people with no work trip to those working remotly
    df_mz_persons.loc[employed & (df_mz_persons["commute_distance"] < 10), "work_location_type"] = "remote" # small errors might come from coordinate conversion

    # Compute distance from home to Swiss border using household home coordinates
    swiss_border = context.stage("data.spatial.swiss_border").copy().geometry.union_all()
    swiss_border = swiss_border.simplify(tolerance=100)
    swiss_border_boundary = swiss_border.boundary

    home_coords = df_mz_persons[["person_id", "home_x", "home_y"]].drop_duplicates("person_id")
    home_gdf = gpd.GeoDataFrame(home_coords, geometry=gpd.points_from_xy(home_coords["home_x"], home_coords["home_y"]), crs="epsg:2056")
    home_gdf["dist_home_to_border"] = home_gdf["geometry"].apply(lambda p: p.distance(swiss_border_boundary))
    df_mz_persons = df_mz_persons.merge(home_gdf[["person_id", "dist_home_to_border"]], on="person_id", how="left")
    
    return df_mz_persons
