"""Prepare synthetic tour features using the current DMC variable definitions.

Tabular operations use Polars. GeoPandas is confined to spatial enrichment of
unique destinations, using the same density and PT-quality helpers as estimation.
"""
import pandas as pd
import geopandas as gpd
import polars as pl
from data.utils import binary_code_series
from mode_choice import defaults as D
from dmc.parameters import Parameters
from dmc.pt_quality import pt_quality_expression
from mode_choice.routing.eqasim.server import ensure_server_started
from mode_choice.routing.eqasim.client import RoutingServer
from scripts.monitoring import monitored
from mode_choice.defaults import Defaults

def configure(context):
    context.stage("mode_choice.routing.eqasim.server")
    context.stage("mode_choice.defaults")
    for stage in ("mode_choice.data.trips", "mode_choice.tours.build", "synthesis.prepared.population_base",
                  "synthesis.population.models.subscriptions", "data.constants", "dmc.static_parameters",
                  "data.spatial.municipalities", "data.spatial.municipality_types",
                  "data.spatial.cantons", "data.statent.density", "data.statpop.density", "data.spatial.ovgk"):
        context.stage(stage)
    if context.config("include_external_population", Defaults.include_external_population):
        context.stage("data.external_population.read_outputs")
        context.stage("data.external_population.constants")
        context.stage("data.spatial.swiss_border")
    context.config("threads", volatile=True)

@monitored
def execute(context):
    ensure_server_started(context)
    try:
        return prepare_data(context)
    except BaseException:
        RoutingServer.stop_server()
        raise


# The execute function, this was makes sure the server is stopped if an error happen at this stage
def prepare_data(context):
    # load the parameters
    p = Parameters.from_static_context(context)

    # load the trips and tours, and drop trips not eligible for mode choice
    trips = context.stage("mode_choice.data.trips")
    tours = context.stage("mode_choice.tours.build")
    trips = (trips
             .select("trip_id", "person_id", "trip_index", "plan_trip_index", "departure_time", "preceding_purpose", "following_purpose",
                     "origin_x", "origin_y", "destination_x", "destination_y")
             .join(tours, on="trip_id", how="left", validate="1:1")
             .filter(pl.col("mode_choice_eligible")).drop("mode_choice_eligible"))
    if trips.is_empty():
        raise ValueError("No trips eligible for mode choice")

    # Validate the coordinates and departure times of the actual prepared scenario.

    required = ["origin_x", "origin_y", "destination_x", "destination_y", "departure_time"]
    if trips.filter(~pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in required])).height:
        raise ValueError("Mode-choice trips contain missing/non-finite locations or departure times")

    # enrich the trips with person attributes
    persons = prepare_persons(context.stage("synthesis.population.models.subscriptions"), context.stage("data.constants"), p,
                              context.stage("data.spatial.cantons"), context.stage("dmc.static_parameters").ms_regions)
    if context.config("include_external_population"):
        external = prepare_external_persons(
            context.stage("data.external_population.read_outputs")[0],
            context.stage("synthesis.prepared.population_base").persons,
            context.stage("data.constants"), p, context.stage("data.spatial.cantons"),
            context.stage("data.external_population.constants"))
        persons = pl.concat([persons, external], how="diagonal_relaxed")
    # DMC attributes retain their survey coding; home coordinates follow export.
    homes = pl.from_pandas(context.stage("synthesis.prepared.population_base").persons[
        ["person_id", "home_x", "home_y"]])
    persons = persons.drop("home_x", "home_y").join(homes, on="person_id", how="left", validate="1:1")
    trips = trips.join(persons, on="person_id", how="left", validate="m:1")

    # enrich the trips with spatial features of the destination
    coords = trips.select("destination_x", "destination_y").unique(maintain_order=True)
    trips = trips.join(spatial_features(context, coords), on=["destination_x", "destination_y"], how="left", validate="m:1")
    trips = trips.join(origin_quality(context, trips), on=['origin_x', 'origin_y'], how='left', validate='m:1')
    if context.config("include_external_population"):
        trips = external_destination_features(trips, context.stage("synthesis.prepared.population_base"),
                    context.stage("data.spatial.swiss_border"), context.stage("data.external_population.constants"))


    # Compare numeric city codes without changing imported municipality identifiers.

    municipality_number = pl.col("municipality_id").cast(pl.Float64, strict=False)

    # remaining attributes
    trips = trips.with_columns(
        ((pl.col("destination_x") - pl.col("origin_x")).pow(2) +
         (pl.col("destination_y") - pl.col("origin_y")).pow(2)).sqrt().truediv(1000).alias("euclidean_distance_km"),
        pl.col("preceding_purpose").is_in(D.HOME_PURPOSES).alias("origin_home"),
        pl.col("preceding_purpose").is_in(D.HOME_PURPOSES).alias("passenger_origin_home"),
        pl.col("preceding_purpose").is_in(D.WORK_PURPOSES).alias("origin_work"),
        (pl.col("destination_municipality") == "urban").alias("urban_destination"),
        (pl.col("destination_municipality") == "urbancore").alias("urbancore_destination"),
        pt_quality_expression("destination_ovgk").alias("destinationPtQuality"),
        *[pl.col("following_purpose").is_in(values).alias(f"destination_{purpose}") for purpose, values in D.DESTINATION_PURPOSES.items()],
        *[(municipality_number == number).fill_null(False).alias(f"destination_{city}")
          for city, number in D.CITY_IDS.items()],
    ).with_columns(
        (pl.col("euclidean_distance_km") < p["shortDistance_km"]).alias("short_distance"),
        (pl.col("euclidean_distance_km") > p["longDistance_km"]).alias("long_distance"),
        (pl.col("euclidean_distance_km") > p["veryLongDistance_km"]).alias("very_long_distance"),
    )
    trips = trips.with_columns(((pl.col('origin_x') == pl.col('home_x')) &
                                (pl.col('origin_y') == pl.col('home_y'))).alias('origin_home'))
    return trips.sort(["person_id", "trip_index"])


def origin_quality(context, trips):
    from data.spatial.ovgk import impute_parallel
    from dmc.pt_quality import encode_pt_quality
    coordinates = trips.select('origin_x', 'origin_y').unique(maintain_order=True)
    frame = gpd.GeoDataFrame(coordinates.to_pandas(),
                            geometry=gpd.points_from_xy(coordinates['origin_x'], coordinates['origin_y']), crs=2056)
    frame = impute_parallel(context, frame, output_column='ovgk', n_jobs=min(D.SPATIAL_MAX_THREADS, context.config('threads')))
    return pl.DataFrame({'origin_x': frame.origin_x.to_numpy(), 'origin_y': frame.origin_y.to_numpy(),
                         'originPtQuality': encode_pt_quality(frame.ovgk).to_numpy()})


def prepare_persons(persons, c, p, cantons, ms_regions):
    # select the columns we need and cast them to the right type
    columns = ["person_id", "age", "sex", "income_class", "household_size", "N_children_under_12",
               "N_children_under_18", "number_of_cars_class", "driving_license", "car_availability",
               "bike_availability", "ovgk", "canton_id", "home_x", "home_y", "pt_subscription"]
    selected = persons[columns].copy()
    selected["car_availability"] = binary_code_series(selected["car_availability"])
    df = pl.from_pandas(selected).with_columns(
        pl.col("number_of_cars_class").cast(pl.Float64),
        pl.col("driving_license").cast(pl.Int64).eq(1),
        pl.col("car_availability").cast(pl.Int64),
        pl.col("bike_availability").cast(pl.Int64),
    )

    # compute derived variables
    adults = (pl.col("household_size") - pl.col("N_children_under_12")).clip(lower_bound=1)
    equivalent_size = 1 + D.OECD_ADDITIONAL_ADULT_WEIGHT * (adults - 1) + D.OECD_CHILD_WEIGHT * pl.col("N_children_under_12")
    df = df.with_columns(
        (pl.col("income_class").replace_strict(c.INCOME_CLASS_MAP, return_dtype=pl.Float64) / equivalent_size).alias("income"),
        pl.col("canton_id").replace_strict(ms_regions, default=0).alias("ms_region"),
        ((pl.col("car_availability") == 1) & (pl.col("number_of_cars_class") > 0)
         & pl.col("driving_license") & (pl.col("age") >= D.DRIVING_AGE)).alias("car_availability"),
        (pl.col("bike_availability") == 1).alias("bike_availability"),
        (1 - pl.col("number_of_cars_class") / (pl.col("household_size") - pl.col("N_children_under_18")).clip(lower_bound=1)).clip(0, 1).alias("car_ownership_ratio"),
        (pl.col("number_of_cars_class") > 0).alias("has_car"),
        pt_quality_expression("ovgk").alias("homePtQuality"),
        (pl.col("age") >= D.RETIRED_AGE).alias("is_retired"),
        (pl.col("age") < D.JUNIOR_AGE).alias("is_junior"),
        ).with_columns(
        (pl.col("income") <= p["lowIncomeThreshold"]).alias("low_income"),
        (pl.col("income") >= p["highIncomeThreshold"]).alias("high_income"),
        (pl.col("ms_region") == 1).alias("region_1"),
        (pl.col("ms_region") == 2).alias("region_2"),
    )
    df = df.join(pl.from_pandas(cantons[["canton_id", "canton_name_en"]]), on="canton_id", how="left", validate="m:1")
    if df[D.CALIBRATION_CANTON_COLUMN].null_count():
        raise ValueError("Mode-choice person attributes contain unknown residence cantons")
    return df


def spatial_features(context, coordinates):
    from data.statent.density import impute as statent
    from data.statpop.density import impute as statpop
    from data.spatial.ovgk import impute_parallel as ovgk
    # impute densities
    df = coordinates.to_pandas()
    for measure in ("employees", "companies"):
        df = statent(context, df, x="destination_x", y="destination_y",
                     radius=Parameters.from_static_context(context)["employeesDensityRadius_m"], measure=measure,
                     output_column=f"destination_{'employee' if measure == 'employees' else measure}_density")
    df = statpop(context, context.stage("data.statpop.density"), df,
                 x="destination_x", y="destination_y", radius=Parameters.from_static_context(context)["populationDensityRadius_m"])
    df = df.rename(columns={"population_density": "destination_population_density"})
    df = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.destination_x, df.destination_y), crs="EPSG:2056")

    # Municipalities
    municipalities, _ = context.stage("data.spatial.municipalities")
    municipalities = municipalities.merge(context.stage("data.spatial.municipality_types"), on="municipality_id")
    df = df.sjoin_nearest(municipalities[["municipality_id", "municipality_type", "geometry"]], how="left")
    df = df.sort_values("municipality_id").loc[lambda x: ~x.index.duplicated()].sort_index()

    # ovgk
    df = ovgk(context, df, geometry="geometry", output_column="ovgk", n_jobs=min(D.SPATIAL_MAX_THREADS, context.config("threads")))
    df = df.rename(columns={"ovgk": "destination_ovgk"})
    return pl.from_pandas(df.drop(columns=["geometry", "index_right"])).rename({"municipality_type": "destination_municipality"})


def prepare_external_persons(source, prepared, c, p, cantons, external):
    """Use normalized exported attributes and the imported household composition."""
    people = prepared.loc[prepared.person_type.eq(external.person_type)].copy()
    composition = (pl.from_pandas(source[["household_id", "age"]])
                   .with_columns(pl.col("age").cast(pl.Int64))
                   .group_by("household_id").agg(
                       pl.len().alias("household_size"),
                       (pl.col("age") < 12).sum().alias("N_children_under_12"),
                       (pl.col("age") < 18).sum().alias("N_children_under_18"))
                   .to_pandas())
    people = people.merge(composition, on="household_id", how="left", validate="many_to_one")
    if people[["household_size", "N_children_under_12", "N_children_under_18"]].isna().any().any():
        raise ValueError("External mode-choice people have no imported household composition")
    ownership = source[["person_id", "number_of_cars_class"]]
    people = people.merge(ownership, on="person_id", how="left", validate="one_to_one")
    people["ovgk"], people["canton_id"] = external.ovgk, external.canton_id
    regions = cantons[["canton_id", "canton_name_en"]].copy()
    regions = pd.concat([regions.loc[regions.canton_id.ne(external.canton_id)],
                         pd.DataFrame({"canton_id": [external.canton_id], "canton_name_en": [external.canton_name]})],
                        ignore_index=True)
    return prepare_persons(people, c, p, regions, {})


def external_destination_features(trips, population, border, external):
    """Keep imported spatial attributes outside Switzerland instead of nearest Swiss cities."""
    from shapely import contains_xy
    if not trips.filter(pl.col(D.CALIBRATION_CANTON_COLUMN) == external.canton_name).height:
        return trips
    outside = ~contains_xy(border.geometry.union_all(), trips['destination_x'].to_numpy(), trips['destination_y'].to_numpy())
    mask = outside & (trips[D.CALIBRATION_CANTON_COLUMN].to_numpy() == external.canton_name)
    if not mask.any():
        return trips
    names = {'municipality_id': 'municipality_id', 'municipality_type': 'destination_municipality',
             'employee_density': 'destination_employee_density', 'companies_density': 'destination_companies_density',
             'population_density': 'destination_population_density', 'ovgk': 'destination_ovgk'}
    source = population.activities
    people = trips.filter(pl.Series(mask))['person_id'].unique().to_list()
    selected = source.loc[source.person_id.isin(people), ['person_id', 'activity_index', *names]]
    attributes = pl.from_pandas(selected).select('person_id', (pl.col('activity_index') - 1).alias('trip_index'),
        *[pl.col(column).alias('_prepared_' + target) for column, target in names.items()])
    joined = trips.with_columns(pl.Series('_outside_external', mask)).join(
        attributes, on=['person_id', 'trip_index'], how='left', validate='m:1', maintain_order='left')
    return joined.with_columns(*[pl.when(pl.col('_outside_external')).then(pl.col('_prepared_' + target))
        .otherwise(pl.col(target)).alias(target) for target in names.values()]).drop(
            '_outside_external', *['_prepared_' + target for target in names.values()])
