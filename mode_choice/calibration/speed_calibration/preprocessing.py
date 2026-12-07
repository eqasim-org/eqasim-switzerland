"""Prepare zero-flow historical travel-time probes and static six-group indices."""
from pathlib import Path
import numpy as np
import polars as pl
import shapely
from mode_choice.routing.native.demand import prepare_demand
from mode_choice.calibration.speed_calibration.settings import Settings
from scripts.monitoring import monitored


def configure(context):
    Settings.configure(context)
    context.stage('analysis.travel_times.APIs.target')
    context.stage('mode_choice.routing.native.network')
    context.stage('mode_choice.routing.native.features')


@monitored
def execute(context):

    # Read fulfilled observations; no extra API requests are made by this stage.

    root = Path(context.path())
    graph = context.stage('mode_choice.routing.native.network')
    links = pl.read_parquet(Path(graph['directory']) / 'links.parquet')
    features = pl.read_parquet(context.stage('mode_choice.routing.native.features')['links'])
    if not links['link_id'].equals(features['link_id']):
        raise ValueError('Speed groups must match native graph order')
    groups = (2 * features['hierarchy'].to_numpy() + (features['city_score'].to_numpy() > 0)).astype(np.uint32)
    target = pl.read_csv(context.stage('analysis.travel_times.APIs.target'), schema_overrides={'identifier': pl.String})
    columns = ['origin_x', 'origin_y', 'destination_x', 'destination_y', 'departure_time', 'travel_time', 'traveled_distance']
    if target.is_empty() or target['identifier'].n_unique() != target.height or target['identifier'].null_count():
        raise ValueError('Speed calibration requires nonempty, uniquely keyed travel-time targets')
    if target.filter(~pl.all_horizontal(pl.col(columns).is_finite()).fill_null(False)
                     | (pl.col('departure_time') < 0) | (pl.col('travel_time') <= 0) | (pl.col('traveled_distance') <= 0)).height:
        raise ValueError('Invalid historical travel-time probes')

    # Snap endpoints once; zero weights prevent probe vehicles loading the network.

    target = target.with_columns(pl.col('identifier').alias('person_id'), pl.lit(0).alias('trip_index'),
        pl.lit('car').alias('mode'), pl.lit(0.).alias('weight'), pl.lit(1.).alias('pcu'))
    nodes = pl.read_parquet(Path(graph['directory']) / 'nodes.parquet')
    target = observation_links(target, links, nodes)
    requests = prepare_demand(target, links, nodes, root / 'demand')
    requests.select('identifier', 'travel_time', 'traveled_distance').write_parquet(root / 'targets.parquet')
    np.save(root / 'groups.npy', groups, allow_pickle=False)

    # Return immutable static artifacts for the calibration's persistent probe engine.

    return {'demand': str(root / 'demand'), 'targets': str(root / 'targets.parquet'), 'groups': str(root / 'groups.npy')}


def observation_links(observations, links, nodes):
    """Geocode historical measurements, which have no synthetic activity facility."""
    allowed = links.filter((pl.col('allowed') & 1) != 0).sort('arc')
    if allowed.is_empty():
        raise ValueError('Historical probes require a car network')
    xy = nodes.sort('node').select('x', 'y').to_numpy()
    geometry = shapely.linestrings(np.stack([xy[allowed['tail'].to_numpy()], xy[allowed['head'].to_numpy()]], axis=1))
    tree = shapely.STRtree(geometry)
    for end in ('origin', 'destination'):
        matches = tree.query_nearest(shapely.points(observations.select(end + '_x', end + '_y').to_numpy()), all_matches=True)
        best = np.full(observations.height, allowed.height, dtype=np.int64)
        np.minimum.at(best, matches[0], matches[1])
        observations = observations.with_columns(allowed['link_id'][best].alias(end + '_link_id'))
    return observations


def validate(context):
    """Synpp cannot otherwise see imported demand preparation changes."""
    import hashlib
    from mode_choice.routing.native import demand
    from mode_choice.calibration.speed_calibration import settings
    return hashlib.sha256(Path(demand.__file__).read_bytes() + Path(settings.__file__).read_bytes()).hexdigest()
