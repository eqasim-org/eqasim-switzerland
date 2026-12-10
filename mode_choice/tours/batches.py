"""Write compact tour inputs in complete-person batches for repeated selection."""
from pathlib import Path
from urllib.parse import quote
import json
import polars as pl
from mode_choice.defaults import (RUN_DEFAULTS, TOUR_BATCH_FILENAME, TOUR_BATCH_COLUMNS, MODES,
                                  TOUR_BATCH_DIRECTORY, TOUR_CANTON_METADATA, TOUR_PATTERNS_METADATA)
from dmc.parameters import Parameters
from mode_choice.model.utilities import expressions
from mode_choice.tours.batching import canton_person_batches
from mode_choice.tours.patterns import prepare_patterns
from scripts.monitoring import monitored


def configure(context):
    context.stage("mode_choice.data.inputs")
    context.stage("mode_choice.defaults")
    context.stage("dmc.parameter_files")
    for name in ("mode_choice_person_batch_size", "distance_cost_interaction", "income_cost_interaction", "use_income_in_dmc"):
        context.config(name, RUN_DEFAULTS[name])


@monitored
def execute(context):

    # Load the population inputs and the fitted DMC parameters once.

    trips = context.stage("mode_choice.data.inputs")
    if trips.is_empty():
        return []
    parameters = Parameters.from_context(context)
    utility_expressions = expressions(parameters, distance_interaction=context.config("distance_cost_interaction"),
        income_interaction=context.config("income_cost_interaction") and context.config("use_income_in_dmc"))

    # Cache static utilities and history coefficients in complete-person batches.

    paths = []
    for i, (canton, batch) in enumerate(canton_person_batches(trips, context.config("mode_choice_person_batch_size"))):
        batch = batch.lazy().with_columns(utility_expressions).with_columns(
            pl.lit(parameters['cp.betaPreviousPassenger_u']).alias('passenger_history_beta'),
            pl.lit(parameters['cp.betaAnyPreviousPassenger_u']).alias('passenger_any_history_beta')).collect()
        for mode in MODES:
            if batch.filter(pl.col(f"{mode}_availability") & ~pl.col(f"utility_{mode}").is_finite().fill_null(False)).height:
                raise ValueError(f"Non-finite {mode} utilities in tour batch {i}")
        batch, patterns = prepare_patterns(batch)
        directory = Path(context.path()) / TOUR_BATCH_DIRECTORY.format(canton=quote(canton, safe=''))
        directory.mkdir(exist_ok=True)
        path = directory / TOUR_BATCH_FILENAME.format(i=i)
        batch.select(TOUR_BATCH_COLUMNS).write_parquet(path, metadata={
            TOUR_CANTON_METADATA: canton, TOUR_PATTERNS_METADATA: json.dumps(patterns, separators=(',', ':'))})
        paths.append(str(path))

    # Return batch paths for repeated selection and ASC calibration.

    return paths


def validate(context):
    """Regenerate a cached batch list if its Parquet files are removed or edited."""
    root = Path(context.path())
    paths = sorted(root.rglob(TOUR_BATCH_FILENAME.format(i="*")))
    return [[str(path.relative_to(root)), path.stat().st_mtime_ns, path.stat().st_size] for path in paths]
