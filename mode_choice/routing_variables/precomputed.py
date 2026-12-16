"""Read and align the shared walking/cycling Parquet once for mode choice."""
from pathlib import Path

import polars as pl

from matsim.config import active_modes
from mode_choice.routing import results
from scripts.monitoring import monitored
from synthesis.prepared import modes_variables
from synthesis.prepared.tables import implementation_token

STAGE = "mode_choice.routing_variables.precomputed"


def configure(context):
    context.stage("mode_choice.data.prepare")
    context.stage(active_modes.STAGE)


@monitored
def execute(context):

    # Read the columnar companion owned by the prepared-variable producer.

    trips = context.stage("mode_choice.data.prepare")
    path = Path(context.path(active_modes.STAGE)) / modes_variables.PARQUET_FILENAME

    # Align both modes once; each routing-variable stage selects its own columns.

    aligned = read_variables(trips, path)
    target = Path(context.path()) / modes_variables.PARQUET_FILENAME
    aligned.write_parquet(target, compression="zstd", compression_level=1,
                          row_group_size=modes_variables.PARQUET_ROW_GROUP_SIZE)
    return str(target)


def validate(context):
    path = Path(context.path()) / modes_variables.PARQUET_FILENAME
    stamp = [path.stat().st_size, path.stat().st_mtime_ns] if path.is_file() else None
    return [implementation_token(results.__file__, modes_variables.__file__), stamp]


def read_variables(trips, path):
    """Keep source IDs/order and preserve independent missing-route semantics."""
    if trips["trip_id"].null_count() or trips["trip_id"].n_unique() != trips.height:
        raise ValueError("Null or duplicate mode-choice trip identifiers")
    keys = trips.lazy().select("trip_id", pl.col("person_id").cast(pl.String),
                               pl.col("plan_trip_index").cast(pl.Int64))
    metrics = pl.scan_parquet(path).select("person_id", "plan_trip_index", *modes_variables.PARQUET_METRICS)
    aligned = (keys.join(metrics, on=["person_id", "plan_trip_index"], how="left",
                         validate="1:1", maintain_order="left")
               .select("trip_id", *modes_variables.PARQUET_METRICS).collect(engine="streaming"))
    for mode in ("walk", "bike"):
        duration, distance = f"{mode}_travel_time_min", f"{mode}_distance_km"
        aligned = results.sanitize_routes(aligned, [duration], columns=[duration, distance])
    return aligned
