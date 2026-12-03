"""Residence-canton expected car demand, independent of population sampling."""
import logging
from pathlib import Path
import polars as pl

from mode_choice.calibration.shares import load_canton_targets
from mode_choice.routing.weights import car_weights
from scripts.monitoring import monitored

logger = logging.getLogger(__name__)


def configure(context):
    context.stage("mode_choice.data.prepare")
    context.stage("mode_choice.routing.eqasim.background")
    context.stage("data.microcensus.shares")


@monitored
def execute(context):

    # Count every eligible trip, including people who cannot drive.

    trips = context.stage("mode_choice.data.prepare")
    _, target_path = context.stage("data.microcensus.shares")
    targets = load_canton_targets(target_path)
    cars, summary = car_weights(trips, targets)

    # Fixed drivers/trucks retain unit weight; fixed passengers add no vehicles.

    fixed = context.stage("mode_choice.routing.eqasim.background").select(
        "identifier", "mode", "weight")
    summary.write_parquet(Path(context.path()) / "canton_weights.parquet")
    logger.info("MARouter canton demand: %s", summary.to_dicts())
    return pl.concat([cars, fixed])
