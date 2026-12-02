import geopandas as gpd
import pandas as pd
from data.statent.density import impute_parallel as impute_statent
from data.statpop.density import impute_parallel as impute_statpop
from data.spatial.ovgk import impute_parallel as impute_ovgk
from data.cross_border.destinations import make_entry_border_facility_id, make_exit_border_facility_id
from dmc.parameters import Parameters
from synthesis.prepared.schema import HOME_DESTINATION_ID


def configure(context):
    context.stage("dmc.static_parameters")
    context.stage("synthesis.population.spatial.home.locations")
    context.stage("synthesis.population.spatial.primary.locations")
    context.stage("synthesis.population.spatial.secondary.locations")

    context.stage("synthesis.population.activities")
    context.stage("synthesis.population.trips")
    context.stage("synthesis.population.sampled")
    context.stage("data.spatial.municipality_types")
    context.stage("data.spatial.municipalities")
    context.stage("data.statent.density")
    context.stage("data.statpop.density")
    context.stage("data.spatial.ovgk")

    context.config("threads", volatile=True)


def execute(context):
    df_home = context.stage("synthesis.population.spatial.home.locations").copy()
    df_work, df_education = context.stage("synthesis.population.spatial.primary.locations")
    df_work = df_work.copy()
    df_education = df_education.copy()
    df_secondary = context.stage("synthesis.population.spatial.secondary.locations")[0].copy()

    df_persons = context.stage("synthesis.population.sampled")[["person_id", "household_id"]]
    df_locations = context.stage("synthesis.population.activities")[["person_id", "activity_index", "purpose"]]

    # Home locations
    df_home_locations = df_locations[df_locations["purpose"] == "home"]
    df_home_locations = pd.merge(
        df_home_locations, df_persons, on="person_id", validate="many_to_one")
    df_home_locations = pd.merge(
        df_home_locations,
        df_home[["household_id", "geometry"]],
        on="household_id",
        validate="many_to_one",
    )
    df_home_locations["destination_id"] = HOME_DESTINATION_ID
    df_home_locations = df_home_locations[["person_id", "activity_index", "destination_id", "geometry"]]

    # Work locations
    df_work_locations = df_locations[df_locations["purpose"] == "work"]
    df_work_locations = pd.merge(df_work_locations,
                                 df_work[["person_id", "destination_id", "geometry"]],
                                 on="person_id", validate="many_to_one")
    df_work_locations = df_work_locations[["person_id", "activity_index", "destination_id", "geometry"]]

    # Education locations
    df_education_locations = df_locations[df_locations["purpose"] == "education"]
    df_education_locations = pd.merge(df_education_locations,
                                      df_education[["person_id", "destination_id", "geometry"]],
                                      on="person_id", validate="many_to_one")
    df_education_locations = df_education_locations[["person_id", "activity_index", "destination_id", "geometry"]]

    # Border locations: the crossing comes straight from the same
    # data.cross_border.swiss_residents_od record synthesis.population.trips
    # already matched each crosser to, so the location is consistent with the
    # destination_country_raw carried on that same trip. Id and geometry are the
    # two halves of that one surveyed interview place -- the id is written as a
    # facility via data.cross_border.interview_places /
    # synthesis.population.destinations, and MATSim's ScenarioValidator requires
    # the activity to sit exactly on the facility it names.
    df_border_locations = df_locations[df_locations["purpose"] == "border"]

    df_cb_trips = context.stage("synthesis.population.trips")
    df_cb_trips = df_cb_trips[(df_cb_trips["preceding_purpose"] == "border") | (df_cb_trips["following_purpose"] == "border")]
    df_cb_trips = df_cb_trips[[
        "person_id", "mz_person_id", "preceding_purpose", "following_purpose", "border_crossing_point"
    ]].drop_duplicates("person_id")

    # Swiss-resident border crossers only have one border activity in their day.
    # If the trip is home -> border, that activity exits Switzerland; if it is
    # border -> home, it enters Switzerland.
    leaving_ch = df_cb_trips["following_purpose"] == "border"
    df_cb_trips["destination_id"] = df_cb_trips["mz_person_id"].astype(str).apply(make_entry_border_facility_id)
    df_cb_trips.loc[leaving_ch, "destination_id"] = (
        df_cb_trips.loc[leaving_ch, "mz_person_id"].astype(str).apply(make_exit_border_facility_id)
    )
    df_cb_trips = df_cb_trips.rename(columns={"border_crossing_point": "geometry"})

    df_border_locations = pd.merge(
        df_border_locations,
        df_cb_trips,
        on="person_id",
        how="left",
        validate="many_to_one",
    )
    df_border_locations = df_border_locations[["person_id", "activity_index", "destination_id", "geometry"]]

    # Secondary locations
    df_secondary_locations = df_locations[~df_locations["purpose"].isin(("home", "work", "education", "border"))].copy()
    df_secondary["activity_index"] = df_secondary["trip_index"]
    df_secondary_locations = pd.merge(df_secondary_locations,
                                      df_secondary[["person_id", "activity_index", "destination_id", "geometry"]],
                                      on=["person_id", "activity_index"], how="left",
                                      validate="one_to_one")
    df_secondary_locations = df_secondary_locations[["person_id", "activity_index", "destination_id", "geometry"]]

    # Validation
    initial_count = len(df_locations)
    df_locations = pd.concat([df_home_locations, df_work_locations, df_education_locations, df_border_locations, df_secondary_locations])

    df_locations = df_locations.sort_values(by=["person_id", "activity_index"])
    final_count = len(df_locations)

    assert initial_count == final_count

    df_locations = gpd.GeoDataFrame(df_locations, crs="epsg:2056")

    # Extra attributes needed for mode choice in matsim
    df_locations_unique = df_locations[["geometry"]].drop_duplicates(subset=['geometry']).copy()

    # 1. Attach municipality to activities (TODO: Maybe this can be done in previous stages by keeping track of municipality id)
    df_municipality_type = context.stage("data.spatial.municipality_types")
    df_municipalities,_ = context.stage("data.spatial.municipalities")
    df_municipalities = df_municipalities.merge(
        df_municipality_type,
        on="municipality_id",
        validate="one_to_one",
    )[["municipality_type", "municipality_id", "geometry"]]
    assert df_locations_unique.crs == df_municipalities.crs
    df_locations_unique = attach_nearest_municipality(df_locations_unique, df_municipalities)
    
    # 2. attache densities to activities
    df_locations_unique["x"] = df_locations_unique.geometry.x
    df_locations_unique["y"] = df_locations_unique.geometry.y
    threads = max(1, min(context.config("threads"), 8)) # avoid too many threads for this step as it can cause memory issues
    
    df_locations_unique = impute_statent(context, df_locations_unique, x="x", y="y", chunk_size=10_000,
                                radius=Parameters.from_static_context(context)["employeesDensityRadius_m"], point_type="trip destination",
                                measure="employees", output_column="employee_density", n_jobs = threads)
        
    df_locations_unique = impute_statent(context, df_locations_unique, x="x", y="y", chunk_size=10_000,
                                radius=Parameters.from_static_context(context)["employeesDensityRadius_m"], point_type="trip destination",
                                measure="companies", output_column="companies_density", n_jobs = threads)

    df_locations_unique = impute_statpop(context, context.stage("data.statpop.density"), df_locations_unique, 
                                x="x", y="y", chunk_size = 5000, n_jobs = threads,
                                radius=Parameters.from_static_context(context)["populationDensityRadius_m"], point_type="trip destination")
    
    df_locations_unique = df_locations_unique.rename(columns={"population_density":"population_density"}) 
    
    df_locations_unique = df_locations_unique.astype({"employee_density": int, "companies_density": int, "population_density": int})
    
    # 3. attach OV Guteklasse
    df_locations_unique = impute_ovgk(context, df_locations_unique)
    
    # atache columns back to the main dataframe
    computed_columns = ['municipality_type', 'municipality_id', 'employee_density', 'companies_density', 'population_density','ovgk']
    df_locations = df_locations.merge(
        df_locations_unique[["geometry"] + computed_columns],
        on="geometry",
        how="left",
        validate="many_to_one",
    )

    if df_locations.duplicated(["person_id", "activity_index"]).any():
        raise ValueError("Spatial locations contain duplicate person/activity keys")
    if len(df_locations) != initial_count:
        raise ValueError("Attaching spatial attributes changed the number of activities")
    
    return df_locations


def attach_nearest_municipality(locations, municipalities):
    """Attach one municipality per location without moving its coordinates."""

    # Shared boundaries/corners can give several equally near polygons, especially
    # for points abroad without an external-region polygon. Keep one match using
    # the lowest municipality ID, so polygon order cannot change the tie-break.

    locations = locations.copy()
    locations["_location_row"] = range(len(locations))
    joined = gpd.sjoin_nearest(locations, municipalities, how="left")
    joined = joined.sort_values(["_location_row", "municipality_id"], kind="stable")
    joined = joined.drop_duplicates("_location_row")

    # Preserve input order (including repeated indices) and unmatched locations.

    return joined.drop(columns=["_location_row", "index_right"])
