"""Shared input normalization and strict joins for trip-keyed stage contracts."""
import polars as pl

from data.external_population.constants import ExternalPopulationConstants
from mode_choice.defaults import CALIBRATION_CANTON_COLUMN


def complete_external_destination_features(trips):
    """Use the imported-population default when a French activity has no area type.

    Apply the same classification before pricing parking and building utility
    inputs. Observed classifications and municipality identifiers are preserved.
    Missing domestic classifications remain visible to input validation.
    """
    if CALIBRATION_CANTON_COLUMN not in trips.columns:
        return trips
    municipality = pl.when(
        (pl.col(CALIBRATION_CANTON_COLUMN) == ExternalPopulationConstants.canton_name)
        & pl.col("destination_municipality").is_null()
    ).then(pl.lit(ExternalPopulationConstants.municipality_type)).otherwise(pl.col("destination_municipality"))
    return trips.with_columns(
        municipality.alias("destination_municipality"),
        (municipality == "urban").alias("urban_destination"),
        (municipality == "urbancore").alias("urbancore_destination"),
    )


def join_variables(trips, variables):
    if "trip_id" not in variables.columns or variables["trip_id"].null_count():
        raise ValueError("Stage output requires non-null trip_id values")

    if variables["trip_id"].n_unique() != variables.height:
        raise ValueError("Duplicate trip_id values in stage output")

    if variables.height != trips.height or variables.select("trip_id").join(
            trips.select("trip_id"), on="trip_id", how="anti").height:
        raise ValueError("Stage trip_id values do not match the input trips")

    overlap = (set(trips.columns) & set(variables.columns)) - {"trip_id"}
    if overlap:
        raise ValueError(f"Stage output would overwrite columns: {sorted(overlap)}")

    return trips.join(variables, on="trip_id", how="left", validate="1:1", maintain_order="left")
