"""Read selected modes for every eligible population, including imported residents."""
from pathlib import Path
import polars as pl


def configure(context):
    context.stage("mode_choice.run")
    context.stage("synthesis.prepared.trips")


def execute(context):

    # The run stage keeps its domestic return contract; this artifact covers all agents.

    choices = pl.read_parquet(Path(context.path("mode_choice.run")) / "choices.parquet")
    keys = context.stage("synthesis.prepared.trips").filter("mode_choice_eligible").select(
        "trip_id", pl.col("person_id").cast(pl.Int64), "trip_index")
    if choices.height != keys.height or choices.select("trip_id").join(keys, on="trip_id", how="anti").height:
        raise ValueError("Mode-choice results do not cover the eligible prepared population")
    return keys.join(choices, on="trip_id", how="inner", validate="1:1")
