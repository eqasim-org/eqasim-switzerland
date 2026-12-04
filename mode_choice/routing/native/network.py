"""Prepare one indexed road graph and reusable CCH topology."""
from pathlib import Path
import logging
import subprocess

import numpy as np
import polars as pl
from scripts.monitoring import monitored

from matsim.readers import read_network
from mode_choice.calibration.network_calibration.preparation import capacity_period
from mode_choice.routing.native.settings import DEFAULT_TURN_RESTRICTIONS
from mode_choice.routing.native.turns import write_restrictions

logger = logging.getLogger(__name__)


def configure(context):
    context.stage('mode_choice.routing.native.runtime')
    context.stage('matsim.scenario.network.final')
    context.config('mode_choice_native_turn_restrictions', DEFAULT_TURN_RESTRICTIONS)
    if not isinstance(context.config('mode_choice_native_turn_restrictions'), bool):
        raise ValueError('mode_choice_native_turn_restrictions must be boolean')
    context.config('route_population_once', False)
    if context.config('route_population_once'):
        context.stage('mode_choice.routing.eqasim.preparation')


@monitored
def execute(context):

    # Read the exact simulation network and retain both car and truck links.

    source = (context.stage('mode_choice.routing.eqasim.preparation')['network']
              if context.config('route_population_once') else context.stage('matsim.scenario.network.final')['network'])
    network = read_network(source, context=context)
    directory = Path(context.path()).resolve()
    prepare_graph(network, directory, capacity_period(source),
                  turn_restrictions=context.config('mode_choice_native_turn_restrictions'))

    # Build the weight-independent topology order once in this stage's cache.

    binary = context.stage('mode_choice.routing.native.runtime')
    with (directory / 'preparation.log').open('w') as log:
        subprocess.run([binary, 'prepare', str(directory)], check=True, stdout=log, stderr=subprocess.STDOUT)
    logger.info('Native CCH network prepared: %s', (directory / 'preparation.log').read_text().strip())
    return {'directory': str(directory), 'network': str(source),
            'turn_restrictions': context.config('mode_choice_native_turn_restrictions')}


def prepare_graph(network, directory, period=3600.0, *, turn_restrictions=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    links = pl.from_pandas(network.links.drop(columns=['attributes'], errors='ignore'))
    modes = pl.col('modes').str.split(',').list.eval(pl.element().str.strip_chars())
    links = links.with_columns((modes.list.contains('car').cast(pl.UInt8)
                               + 2 * modes.list.contains('truck').cast(pl.UInt8)).alias('allowed'))
    links = links.filter(pl.col('allowed') > 0)
    if links.is_empty() or links['link_id'].null_count() or links['link_id'].n_unique() != links.height:
        raise ValueError('Native routing requires a nonempty road graph with unique link IDs')
    valid = pl.all_horizontal(pl.col('length').is_finite() & (pl.col('length') >= 0),
                              pl.col('freespeed').is_finite() & (pl.col('freespeed') > 0),
                              pl.col('capacity').is_finite() & (pl.col('capacity') >= 0))
    if links.filter(~valid.fill_null(False)).height:
        raise ValueError('Native road links require finite nonnegative lengths/capacities and positive speeds')
    used = pl.concat([links.select(pl.col('from_node').alias('node_id')), links.select(pl.col('to_node').alias('node_id'))]).unique()
    nodes = pl.from_pandas(network.nodes).join(used, on='node_id', how='semi', maintain_order='left').with_row_index('node')
    for end, field in [('from_node', 'tail'), ('to_node', 'head')]:
        links = links.join(nodes.select(pl.col('node_id').alias(end), pl.col('node').alias(field)),
                           on=end, how='left', validate='m:1', maintain_order='left')
    if links.select(pl.any_horizontal(pl.col('tail', 'head').is_null()).any()).item():
        raise ValueError('Road graph references missing nodes')
    if not np.isfinite(nodes.select('x', 'y').to_numpy()).all():
        raise ValueError('Road graph has invalid coordinates')

    # Keep deterministic link penalties as separate inputs to the native metric.

    attributes = network.link_attrs
    for name, dtype, default in [('toll', pl.Float64, 0.0), ('ch_border_crossing', pl.String, 'false')]:
        selected = attributes[attributes.name == name][['link_id', 'value']] if not attributes.empty else None
        if selected is None or selected.empty:
            links = links.with_columns(pl.lit(default, dtype=dtype).alias(name))
        else:
            values = pl.from_pandas(selected).select('link_id', pl.col('value').cast(dtype).alias(name))
            links = links.join(values, on='link_id', how='left', validate='m:1', maintain_order='left').with_columns(
                pl.col(name).fill_null(default))
    links = links.with_row_index('arc').with_columns(
        (pl.col('length') / pl.col('freespeed')).alias('free_time'),
        (pl.col('capacity') * 3600 / period).alias('hourly_capacity'))
    if links.filter(~pl.col('toll').is_finite() | (pl.col('toll') < 0)).height:
        raise ValueError('Native routing requires finite nonnegative tolls')
    links.drop([c for c in ('attributes',) if c in links.columns]).write_parquet(directory / 'links.parquet')
    if links['link_id'].str.contains(r'[\r\n]').any():
        raise ValueError('Network link IDs cannot contain line breaks')
    (directory / 'link_ids.txt').write_text('\n'.join(links['link_id']) + '\n')
    nodes.write_parquet(directory / 'nodes.parquet')
    for column, filename, dtype in [('tail', 'tail', '<u4'), ('head', 'head', '<u4'),
                                   ('length', 'length', '<f8'), ('free_time', 'free_time', '<f8'),
                                   ('hourly_capacity', 'capacity', '<f8'), ('allowed', 'allowed', 'u1'),
                                   ('toll', 'toll', '<f8')]:
        links[column].to_numpy().astype(dtype).tofile(directory / (filename + '.bin'))
    border = links['ch_border_crossing'].str.to_lowercase().is_in(['true', '1']).to_numpy()
    (border.astype('<f8') * 180).tofile(directory / 'border.bin')
    nodes['y'].to_numpy().astype('<f4').tofile(directory / 'latitude.bin')
    nodes['x'].to_numpy().astype('<f4').tofile(directory / 'longitude.bin')
    if turn_restrictions:
        write_restrictions(links, attributes, directory)
    return links, nodes
