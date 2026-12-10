"""Trip-keyed mixed demand, canton weights and class-specific link endpoints."""
from pathlib import Path
import hashlib
import logging

import numpy as np
import polars as pl
from scripts.monitoring import monitored

from mode_choice.routing.weights import car_weights
from mode_choice.calibration.shares import load_canton_targets
from mode_choice.routing.eqasim import endpoints

logger = logging.getLogger(__name__)


def configure(context):
    context.stage('mode_choice.routing.native.network')
    context.stage('mode_choice.data.prepare')
    context.stage('mode_choice.routing.eqasim.background')
    context.stage('data.microcensus.shares')
    context.stage('mode_choice.data.facilities')
    context.stage('synthesis.prepared.trips')


@monitored
def execute(context):

    # Build weighted selectable demand and add all fixed scenario traffic.

    trips = context.stage('mode_choice.data.prepare')
    _, targets = context.stage('data.microcensus.shares')
    weights, summary = car_weights(trips, load_canton_targets(targets))
    trips = endpoints.attach(context, trips)
    columns = ['trip_id', 'person_id', 'trip_index', 'origin_x', 'origin_y', 'destination_x',
               'destination_y', 'departure_time']
    columns += [c for c in ('origin_link_id', 'destination_link_id') if c in trips.columns]
    cars = trips.select(columns).rename({'trip_id': 'identifier'}).join(weights, on='identifier', validate='1:1').with_columns(
        pl.col('person_id').cast(pl.String), pl.lit(1.0).alias('pcu'))
    fixed = context.stage('mode_choice.routing.eqasim.background')
    fixed = endpoints.attach_background(context, fixed)
    demand = pl.concat([cars, fixed], how='diagonal_relaxed')
    directory = Path(context.path()).resolve()
    summary.write_parquet(directory / 'canton_weights.parquet')

    # Resolve permitted directed endpoints once, then write native numeric arrays.

    graph = Path(context.stage('mode_choice.routing.native.network')['directory'])
    result = prepare_demand(demand, pl.read_parquet(graph / 'links.parquet'),
                            pl.read_parquet(graph / 'nodes.parquet'), directory)
    logger.info('Native assignment demand: %d trips; %d invalid endpoints; canton weights: %s',
                result.height, result.filter(pl.col('origin_arc') == np.iinfo(np.uint32).max).height,
                summary.to_dicts())
    return str(directory)


def prepare_demand(demand, links, nodes, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if demand['identifier'].null_count() or demand['identifier'].n_unique() != demand.height:
        raise ValueError('Native demand requires unique trip identifiers')
    if demand.filter(~pl.col('mode').is_in(['car', 'car_passenger', 'truck'])).height:
        raise ValueError('Unsupported native road mode')
    valid = pl.all_horizontal([pl.col(c).is_finite() & (pl.col(c) >= 0) for c in ['departure_time', 'weight', 'pcu']])
    if demand.filter(~valid.fill_null(False) | (pl.col('pcu') <= 0)).height:
        raise ValueError('Native demand requires nonnegative departures/weights and positive PCUs')
    if demand.filter((pl.col('mode') == 'car_passenger') & (pl.col('weight') != 0)).height:
        raise ValueError('Passengers cannot contribute additional vehicle demand')
    demand = demand.with_columns(((pl.col('departure_time') // 3600) % 24).cast(pl.UInt8).alias('hour'),
                                (pl.col('mode') == 'truck').cast(pl.UInt8).alias('vehicle_class'))
    demand = demand.sort('hour', maintain_order=True)
    invalid = np.iinfo(np.uint32).max
    origins = np.full(demand.height, invalid, dtype=np.uint32)
    destinations = origins.copy()
    for end in ('origin', 'destination'):
        column = end + '_link_id'
        if column not in demand.columns or demand[column].null_count():
            raise ValueError('Native routing requires assigned origin and destination facility links')
    for cls, mask in [(0, 1), (1, 2)]:
        indices = np.flatnonzero(demand['vehicle_class'].to_numpy() == cls)
        if not len(indices):
            continue
        allowed = links.filter((pl.col('allowed') & mask) != 0).sort('arc')
        if allowed.is_empty():
            continue
        lookup = dict(zip(allowed['link_id'], allowed['arc']))
        for end, output in [('origin', origins), ('destination', destinations)]:
            ids = demand[end + '_link_id'].to_list()
            output[indices] = [lookup.get(ids[i], invalid) for i in indices]
    demand = demand.with_columns(pl.Series('origin_arc', origins), pl.Series('destination_arc', destinations))
    demand.write_parquet(directory / 'requests.parquet')
    metadata = demand.select('identifier', 'person_id', 'trip_index', 'mode', 'origin_x', 'origin_y',
                             'destination_x', 'destination_y', 'departure_time')
    for name in ('identifier', 'person_id', 'mode'):
        if metadata[name].cast(pl.String).str.contains(r'[\r\n]').any():
            raise ValueError('Native request identifiers cannot contain line breaks')
    metadata.write_csv(directory / 'metadata.csv')
    for name, dtype in [('origin_arc', '<u4'), ('destination_arc', '<u4'), ('hour', 'u1'),
                        ('vehicle_class', 'u1'), ('weight', '<f8'), ('pcu', '<f8'), ('departure_time', '<f8')]:
        demand[name].to_numpy().astype(dtype).tofile(directory / (name + '.bin'))
    keys = np.fromiter((int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), 'little')
                        for value in demand['identifier']), dtype='<u8', count=demand.height)
    keys.tofile(directory / 'keys.bin')
    return demand


def validate(context):
    from synthesis.prepared.tables import implementation_token
    return implementation_token(__file__, endpoints.__file__)
