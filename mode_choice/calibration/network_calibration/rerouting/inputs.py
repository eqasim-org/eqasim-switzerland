"""Persist compact static road-utility attributes once before calibration."""
import json
from pathlib import Path
from shutil import rmtree

import polars as pl
from dmc.parameters import Parameters
from mode_choice.model.utilities import expressions
from mode_choice.defaults import RUN_DEFAULTS
from scripts.monitoring import monitored


def configure(context):
    for stage in ('mode_choice.data.inputs', 'mode_choice.tours.batches', 'dmc.parameter_files',
                  'mode_choice.routing.native.run', 'mode_choice.routing.native.network',
                  'mode_choice.routing.native.demand', 'analysis.counts.target', 'mode_choice.routing.eqasim.background'):
        context.stage(stage)
    for name in ('distance_cost_interaction', 'income_cost_interaction', 'use_income_in_dmc'):
        context.config(name, RUN_DEFAULTS[name])


@monitored
def execute(context):

    # Retain utility features, including the fixed initial driving/parking values.

    root = Path(context.path()).resolve()
    paths = context.stage('mode_choice.tours.batches')
    parameters = Parameters.from_context(context)
    options = {'distance_interaction': context.config('distance_cost_interaction'),
               'income_interaction': context.config('income_cost_interaction') and context.config('use_income_in_dmc')}
    utility = expressions(parameters, **options)
    utility = [expr for expr in utility if expr.meta.output_name() in ('utility_car', 'utility_car_passenger')]
    columns = {'trip_id'}
    columns.update(name for expr in utility for name in expr.meta.root_names())
    index = pl.concat([pl.scan_parquet(path).select('trip_id', pl.lit(i).alias('_batch'))
                       for i, path in enumerate(paths)])
    demand = context.stage('mode_choice.routing.native.demand')
    demand_index = pl.scan_parquet(Path(demand) / 'requests.parquet').select('identifier').with_row_index('_demand')
    rmtree(root / 'features', ignore_errors=True)
    (context.stage('mode_choice.data.inputs').lazy().select(sorted(columns))
     .join(index, on='trip_id', how='inner', validate='1:1')
     .join(demand_index, left_on='trip_id', right_on='identifier', how='left', validate='1:1')
     .sink_parquet(pl.PartitionBy(root / 'features', key='_batch'), mkdir=True, engine='streaming'))
    coverage = pl.scan_parquet(root / 'features' / '**/*.parquet').select(
        pl.len().alias('trips'), pl.col('_demand').null_count().alias('missing')).collect()
    if coverage['missing'].item() or coverage['trips'].item() != index.select(pl.len()).collect().item():
        raise ValueError('Rerouting attributes and native demand must cover every prepared trip exactly once')

    # Pin immutable native artifacts and the exact background fleet and count targets.

    parameters.to_yaml(root / 'parameters.yml')
    context.stage('mode_choice.routing.eqasim.background').filter(pl.col('mode').is_in(['car', 'truck'])).select(
        'identifier', 'mode', 'pcu').write_parquet(root / 'fixed_pcu.parquet')
    artifacts = context.stage('mode_choice.routing.native.run')
    result = {'paths': list(map(str, paths)), 'features': str(root / 'features'),
              'parameters': str(root / 'parameters.yml'), 'fixed_pcu': str(root / 'fixed_pcu.parquet'),
              'graph': context.stage('mode_choice.routing.native.network')['directory'],
              'demand': demand,
              'warmup': artifacts, 'settings': str(Path(artifacts['routes']).parent / 'settings.txt'),
              'targets': context.stage('analysis.counts.target'), 'utility_options': options}
    (root / 'inputs.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
