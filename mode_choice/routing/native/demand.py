"""Trip-keyed mixed demand, canton weights and class-specific link endpoints."""
from pathlib import Path
import hashlib
import logging

import numpy as np
import polars as pl
import shapely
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
    context.config('route_population_once', False)
    if context.config('route_population_once'):
        context.stage('mode_choice.routing.eqasim.preparation')
        context.stage('synthesis.prepared.trips')


@monitored
def execute(context):

    # Build weighted selectable demand and add all fixed scenario traffic.

    trips = context.stage('mode_choice.data.prepare')
    _, targets = context.stage('data.microcensus.shares')
    weights, summary = car_weights(trips, load_canton_targets(targets))
    if context.config('route_population_once'):
        trips = endpoints.attach(context, trips)
    columns = ['trip_id', 'person_id', 'trip_index', 'origin_x', 'origin_y', 'destination_x',
               'destination_y', 'departure_time']
    columns += [c for c in ('origin_link_id', 'destination_link_id') if c in trips.columns]
    cars = trips.select(columns).rename({'trip_id': 'identifier'}).join(weights, on='identifier', validate='1:1').with_columns(
        pl.col('person_id').cast(pl.String), pl.lit(1.0).alias('pcu'))
    fixed = context.stage('mode_choice.routing.eqasim.background')
    if context.config('route_population_once'):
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
    xy = nodes.sort('node').select('x', 'y').to_numpy()
    for cls, mask in [(0, 1), (1, 2)]:
        indices = np.flatnonzero(demand['vehicle_class'].to_numpy() == cls)
        if not len(indices):
            continue
        allowed = links.filter((pl.col('allowed') & mask) != 0).sort('arc')
        if allowed.is_empty():
            continue
        arcs = allowed['arc'].to_numpy()
        geometry = shapely.linestrings(np.stack([xy[allowed['tail'].to_numpy()], xy[allowed['head'].to_numpy()]], axis=1))
        tree = shapely.STRtree(geometry)
        lookup = dict(zip(allowed['link_id'], arcs))
        for end, output in [('origin', origins), ('destination', destinations)]:
            if end + '_link_id' in demand.columns:
                ids = demand[end + '_link_id'].to_list()
                explicit = np.array([ids[i] is not None for i in indices])
                output[indices[explicit]] = [lookup.get(ids[i], invalid) for i in indices[explicit]]
            else:
                explicit = np.zeros(len(indices), dtype=bool)
            missing = indices[~explicit]
            for left in range(0, len(missing), 65536):
                rows = missing[left:left + 65536]
                coordinates = demand[rows].select(end + '_x', end + '_y').to_numpy()
                good = np.isfinite(coordinates).all(axis=1)
                if not good.any():
                    continue
                # All exact-distance ties resolve to the smallest original arc index.
                matches = tree.query_nearest(shapely.points(coordinates[good]), all_matches=True)
                best = np.full(good.sum(), invalid, dtype=np.uint32)
                np.minimum.at(best, matches[0], arcs[matches[1]])
                output[rows[good]] = best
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
