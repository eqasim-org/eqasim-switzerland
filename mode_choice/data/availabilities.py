"""Mode availabilities from complete tours, route validity and person constraints."""
import polars as pl
from pathlib import Path
from mode_choice.routing import options
from mode_choice import defaults as D
from mode_choice.data.frames import join_variables
from scripts.monitoring import monitored


def configure(context):
    options.configure(context)
    context.stage("mode_choice.defaults")
    context.stage("mode_choice.data.prepare")
    context.stage("mode_choice.routing_variables.car")
    context.stage("mode_choice.routing_variables.pt")
    context.stage("mode_choice.routing_variables.walk")
    context.stage("mode_choice.routing_variables.bike")
    context.stage("mode_choice.costs.pt")


@monitored
def execute(context):
    # Read only the person and tour attributes needed for mode availability.
    trips = context.stage("mode_choice.data.prepare").select(
        "trip_id", "person_id", "tour_index", "euclidean_distance_km",
        *D.PERSON_AVAILABILITY_COLUMNS,
    )

    # Attach routed variables and PT fares without depending on the inputs stage.
    for stage in ("mode_choice.routing_variables.car", "mode_choice.routing_variables.pt",
                  "mode_choice.routing_variables.walk", "mode_choice.routing_variables.bike", "mode_choice.costs.pt"):
        trips = join_variables(trips, context.stage(stage))

    # Keep a trip-keyed output so inputs can merge this stage like routing and costs.
    result = calculate_availabilities(trips)
    if options.network_calibration_enabled(context):
        path = Path(context.path('mode_choice.routing_variables.car')) / 'car_routes.csv'
        result = exclude_missing_itineraries(result, path)
    return result


def exclude_missing_itineraries(availabilities, path):
    """Legacy exports may report zero time/distance for failed Java routes."""
    valid = (pl.scan_csv(path, schema_overrides={'identifier': pl.String}, null_values=['NaN', 'nan', 'Infinity'])
             .filter(pl.col('mode').is_in(['car', 'car_passenger']))
             .select(pl.col('identifier').alias('trip_id'),
                     (pl.col('route').is_not_null() & ~pl.col('route').is_in(['', 'null', 'NaN', 'nan'])
                      & pl.col('travel_time').is_finite() & (pl.col('travel_time') >= 0)
                      & pl.col('travel_distance').is_finite() & (pl.col('travel_distance') >= 0))
                     .fill_null(False).alias('has_itinerary')).collect(engine='streaming'))
    return (availabilities.join(valid, on='trip_id', how='left', validate='1:1', maintain_order='left')
            .with_columns([(pl.col(name) & pl.col('has_itinerary').fill_null(False)).alias(name)
                           for name in ('car_availability', 'car_passenger_availability')]).drop('has_itinerary'))


def calculate_availabilities(trips):
    # Check physical validity per trip. Short and zero-length connecting legs are valid.
    car_routed = (
        finite_nonnegative("car_travel_time_min", "car_distance_km")
        & (pl.col("car_travel_time_min") <= D.MAX_ROUTED_TIME_MIN)
    )
    pt_routed = (
        finite_nonnegative("pt_in_vehicle_time_min", "pt_access_egress_time_min",
                           "pt_transfer_time_min", "pt_transfers", "pt_cost_CHF",
                           "pt_total_travel_time_min")
        & (pl.col("pt_total_travel_time_min") < D.UNROUTABLE_TIME_MIN)
        & (pl.col("pt_access_egress_time_min") < D.UNROUTABLE_TIME_MIN)
        & (pl.col("pt_in_vehicle_time_min") <= D.MAX_ROUTED_TIME_MIN)
        & (pl.col("pt_transfers") <= D.MAX_PT_TRANSFERS)
        & (pl.col("pt_transfer_time_min") <= D.MAX_PT_TRANSFER_TIME_MIN)
    )

    # Compute minimum distance and time once per original tour, before any batching
    # or computational splitting. A short middle leg must not break a car chain.
    group = ["person_id", "tour_index"]
    tours = trips.group_by(group).agg(
        (pl.col("euclidean_distance_km").sum() >= D.MIN_MOTORIZED_TOUR_DISTANCE_KM).alias("motorized_tour"),
        (pl.col("car_travel_time_min").filter(car_routed).sum() >= D.MIN_MOTORIZED_TOUR_TIME_MIN).alias("car_tour"),
        (pl.col("pt_in_vehicle_time_min").filter(pt_routed).sum() >= D.MIN_MOTORIZED_TOUR_TIME_MIN).alias("pt_tour"),
    )
    trips = trips.join(tours, on=group, how="left", validate="m:1", maintain_order="left")

    # Apply the tour minimums to every leg, keeping ownership and route validity.
    # The sampler separately enforces car/bike locations across all tour segments.
    car_available = pl.col("motorized_tour") & pl.col("car_tour") & car_routed
    pt_available = pl.col("motorized_tour") & pl.col("pt_tour") & pt_routed
    return trips.select(
        "trip_id",
        (pl.col("car_availability") & car_available).fill_null(False).alias("car_availability"),
        pt_available.fill_null(False).alias("pt_availability"),
        (pl.col("bike_availability") & (pl.col("euclidean_distance_km") < D.MAX_BIKE_DISTANCE_KM)
         & active_route_available("bike"))
        .fill_null(False).alias("bike_availability"),
        active_route_available("walk").alias("walk_availability"),
        car_available.fill_null(False).alias("car_passenger_availability"),
    )


def finite_nonnegative(*columns):
    return pl.all_horizontal([
        pl.col(column).is_finite() & (pl.col(column) >= 0) for column in columns
    ]).fill_null(False)


def active_route_available(mode):
    return (finite_nonnegative(f"{mode}_travel_time_min", f"{mode}_distance_km")
            & (pl.col(f"{mode}_travel_time_min") < D.UNROUTABLE_TIME_MIN)).fill_null(False)
