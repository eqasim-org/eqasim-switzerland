"""Precompute hierarchy and score-weighted city exposure on directed road shapes."""
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import shapely

from matsim.readers import read_network
from mode_choice.calibration.routing_calibration.settings import PARAMETERS
from scripts.monitoring import monitored

logger = logging.getLogger(__name__)
ROAD_CLASSES = {'motorway': 0, 'trunk': 0, 'primary': 1, 'secondary': 1}


def configure(context):
    context.stage('mode_choice.routing.native.network')
    context.stage('matsim.scenario.network.final')
    context.stage('data.spatial.city_centers')


@monitored
def execute(context):

    # Use the graph's link order and its corresponding detailed network shapes.

    graph = context.stage('mode_choice.routing.native.network')
    links = pl.read_parquet(Path(graph['directory']) / 'links.parquet')
    network = read_network(graph['network'], context=context)
    detailed = context.stage('matsim.scenario.network.final').get('geometry')
    shapes = road_shapes(network, links, detailed)
    centers = gpd.read_file(context.stage('data.spatial.city_centers'), layer='city_centers').to_crs(2056)

    # Resolve static attributes once; every subsequent cost update is numeric.

    table, arrays = prepare_features(links, network.link_attrs, shapes, centers)
    root = Path(context.path())
    table.write_parquet(root / 'features.parquet')
    np.save(root / 'features.npy', arrays, allow_pickle=False)
    (root / 'summary.json').write_text(json.dumps({
        'parameters': list(PARAMETERS[1:]),
        'reference_hierarchy': 'local_roads',
        'units': 'free-flow seconds; city exposure is length-weighted score (0–3)',
        'links': table.height, 'city_links': int((table['city_score'] > 0).sum()),
        'geometry': 'paired detailed shapes' if detailed else 'straight directed node-to-node shapes',
        'hierarchy': table.group_by('hierarchy').len().sort('hierarchy').to_dicts(),
    }, indent=2) + '\n')
    logger.info('Prepared %d static road features, including %d links crossing city centres',
                table.height, int((table['city_score'] > 0).sum()))

    # Return immutable preprocessing artifacts.

    return {'features': str(root / 'features.npy'), 'links': str(root / 'features.parquet')}


def road_shapes(network, links, detailed=None):
    if detailed:
        frame = pl.read_csv(detailed, columns=['LinkId', 'Geometry'], schema_overrides={'LinkId': pl.String})
        frame = links.select('link_id').join(frame.rename({'LinkId': 'link_id'}), on='link_id', how='left',
                                             validate='1:1', maintain_order='left')
        if frame['Geometry'].null_count():
            raise ValueError('Detailed geometry does not cover every native routing link')
        geometry = shapely.from_wkt(frame['Geometry'].to_numpy())
    else:
        nodes = network.nodes.set_index('node_id')
        points = [nodes.loc[links[name].to_list(), ['x', 'y']].to_numpy(dtype=float)
                  for name in ('from_node', 'to_node')]
        geometry = shapely.linestrings(np.stack(points, axis=1))
    if (shapely.is_empty(geometry).any() or not shapely.is_valid(geometry).all()
            or (shapely.get_type_id(geometry) != 1).any()):
        raise ValueError('Invalid road geometry in routing-feature preprocessing')
    nodes = network.nodes.set_index('node_id')
    for column, endpoint in (('from_node', 0), ('to_node', -1)):
        expected = nodes.loc[links[column].to_list(), ['x', 'y']].to_numpy(dtype=float)
        actual = shapely.get_coordinates(shapely.get_point(geometry, endpoint))[:, :2]
        if not np.all(np.linalg.norm(actual - expected, axis=1) <= .1):
            raise ValueError('Road geometry endpoints disagree with the routing graph')
    return geometry


def prepare_features(links, attributes, geometry, centers):
    if len(geometry) != links.height or not np.array_equal(links['arc'], np.arange(links.height)):
        raise ValueError('Road-feature arrays require the exact native arc order')
    if attributes.empty or 'name' not in attributes.columns:
        raise ValueError('Routing hierarchy calibration requires osm:way:highway link attributes')
    source = attributes.loc[attributes['name'].eq('osm:way:highway'), ['link_id', 'value']]
    if source.empty:
        raise ValueError('Routing hierarchy calibration requires osm:way:highway link attributes')
    types = pl.from_pandas(source).select(pl.col('link_id').cast(pl.String), pl.col('value').cast(pl.String))
    types = links.select('link_id').join(types, on='link_id', how='left', validate='1:1', maintain_order='left')
    tokens = types['value'].fill_null('').str.extract_all('[a-zA-Z_]+').to_list()
    hierarchy = np.array([min((ROAD_CLASSES.get(token.removesuffix('_link'), 2) for token in row), default=2)
                          for row in tokens], dtype=np.uint8)
    exposure = city_exposure(geometry, centers)
    free = links['free_time'].to_numpy()
    # Local roads are the reference; only motorway/trunk and primary/secondary add penalties.

    arrays = np.column_stack((free * (hierarchy == 0), free * (hierarchy == 1), free * exposure))
    table = links.select('arc', 'link_id').with_columns(pl.Series('hierarchy', hierarchy),
                                                     pl.Series('city_score', exposure))
    return table, np.ascontiguousarray(arrays, dtype=np.float64)


def city_exposure(lines, centers):
    """Integrate centre scores along shapes, giving overlaps their maximum score."""
    exposure = np.zeros(len(lines))
    if centers.empty:
        return exposure
    if centers.crs is None or centers.crs.to_epsg() != 2056 or not centers['score'].isin([1, 2, 3]).all():
        raise ValueError('City-centre polygons need EPSG:2056 and integer scores 1–3')
    pieces, scores, covered = [], [], shapely.GeometryCollection()
    for row in centers.sort_values(['score', 'center_id'], ascending=[False, True]).itertuples():
        part = row.geometry.difference(covered)
        covered = covered.union(row.geometry)
        if not part.is_empty:
            pieces.append(part); scores.append(row.score)
    if not pieces:
        return exposure
    pieces = np.asarray(pieces, dtype=object)
    left, right = shapely.STRtree(pieces).query(lines, predicate='intersects')
    if len(left):
        lengths = shapely.length(lines)
        inside = shapely.length(shapely.intersection(lines[left], pieces[right]))
        fraction = np.divide(inside, lengths[left], out=np.zeros(len(left)), where=lengths[left] > 0)
        np.add.at(exposure, left, fraction * np.asarray(scores)[right])
    return np.clip(exposure, 0., 3.)
