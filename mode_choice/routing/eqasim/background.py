"""Fixed-mode road demand from the same prepared scenario as population export."""
import polars as pl
from scripts.monitoring import monitored
from synthesis.prepared.trips import ROAD_MODES


def configure(context):
    context.stage("synthesis.prepared.trips")
    context.stage("synthesis.prepared.vehicles")


@monitored
def execute(context):

    # Select fixed road legs; passengers are zero-flow probes, never extra vehicles.

    trips = context.stage("synthesis.prepared.trips")
    fixed = trips.filter(~pl.col("mode_choice_eligible") & pl.col("mode").is_in(ROAD_MODES))

    # Resolve truck PCUs from the actual exported fleet, retaining unit car PCUs.

    fleet = context.stage("synthesis.prepared.vehicles")
    vehicles = pl.from_pandas(fleet.vehicles[["vehicle_id", "type_id"]]).with_columns(pl.col("vehicle_id").cast(pl.String))
    types = pl.from_pandas(fleet.types[["type_id", "pce"]])
    pcu = vehicles.join(types, on="type_id", validate="m:1").select("vehicle_id", pl.col("pce").alias("fleet_pcu"))
    fixed = fixed.join(pcu, on="vehicle_id", how="left", validate="m:1").with_columns(
        pl.when(pl.col("mode") == "truck").then(pl.col("fleet_pcu")).otherwise(1.0).alias("pcu"),
        pl.when(pl.col("mode") == "car_passenger").then(0.0).otherwise(1.0).alias("weight"))
    if fixed.filter(~pl.col("pcu").is_finite().fill_null(False) | (pl.col("pcu") <= 0)).height:
        raise ValueError("Fixed road demand has missing or invalid exported vehicle PCUs")

    # Return stable routing keys and provenance; calibration reuses this exact table.

    return fixed.drop("fleet_pcu").rename({"trip_id": "identifier"})
