"""Read the population once and assign a stable mode-choice trip identifier."""
import polars as pl
from mode_choice.defaults import SOURCE_TRIP_ID
from scripts.monitoring import monitored
from synthesis.prepared.trips import loop_mode, plan_trip_index

def configure(context):
    context.stage("synthesis.prepared.trips")


@monitored
def execute(context):

    # Only actual, selectable scenario tours enter DMC feature preparation.

    trips = (context.stage("synthesis.prepared.trips")
             .with_columns(plan_trip_index().alias("plan_trip_index"))
             .filter(pl.col("mode_choice_eligible") & ~loop_mode()))
    return trips.with_columns(pl.col("person_id").cast(pl.Int64))


def index_source_trips(source):
    """Index source keys without converting opaque pandas metadata through Arrow.

    Donor identifiers can mix numbers and strings, and border metadata contains
    Shapely points. Keep that metadata in its source table; only the join keys
    need a Polars representation. Preserve the input table type on return.
    """
    if SOURCE_TRIP_ID in source.columns:
        raise ValueError(f"Reserved mode-choice column: {SOURCE_TRIP_ID}")
    if not isinstance(source, pl.DataFrame):
        trips = source.copy()
        if "trip_id" in trips.columns:
            trips = trips.rename(columns={"trip_id": SOURCE_TRIP_ID})
        keys = pl.from_pandas(source[["person_id", "trip_index"]].astype({"person_id": "string"}))
        trips["trip_id"] = keys.select(
            pl.concat_str("person_id", "trip_index", separator="_")).to_series().to_numpy()
        return trips
    trips = source.clone()
    if "trip_id" in trips.columns:
        trips = trips.rename({"trip_id": SOURCE_TRIP_ID})
    return trips.with_columns(pl.concat_str("person_id", "trip_index", separator="_").alias("trip_id"))


def validate(context):
    from synthesis.prepared import trips
    import hashlib
    from pathlib import Path
    return hashlib.sha256(Path(trips.__file__).read_bytes()).hexdigest()
