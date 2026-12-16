"""Apply shared road-class capacities and fitted mode-choice costs in XML batches."""

import gzip
import json
import logging
import math
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
from lxml import etree
from pyproj import CRS, Transformer
import shapely

from mode_choice.calibration.routing_calibration.settings import PARAMETERS
from mode_choice.calibration.speed_calibration.settings import GROUPS
from mode_choice.routing.native.features import ROAD_CLASSES, city_exposure
from sumo.functions.scenario.network.tools import lane_allows, read_location
from sumo.functions.scenario.population.tools import xml_stream

logger = logging.getLogger('synpp')
PREFIX = 'eqasim.'


def read_parameters(path):
    data = json.loads(Path(path).read_text())
    if (not isinstance(data, dict) or data.get('schema_version') != 1 or data.get('routing_backend') != 'native'
            or data.get('routing_calibrated') is not True or data.get('speeds_calibrated') is not True):
        raise ValueError('SUMO requires completed native mode-choice routing and speed calibration')
    for name, keys, positive in [('speed_factors', GROUPS, True), ('routing_parameters', PARAMETERS, False)]:
        values = data.get(name, {})
        if not isinstance(values, dict) or set(values) != set(keys):
            raise ValueError(f'Invalid calibrated {name}: expected {list(keys)}')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               or (v <= 0 if positive else v < 0) for v in values.values()):
            raise ValueError(f'Invalid numerical calibrated {name}')
    return data


def capacity_rules(path):
    """Read the exact veh/hour/lane defaults passed to MATSim's OSM converter."""
    rules = {}
    for item in etree.parse(str(path)).findall('.//parameterset[@type="wayDefaultParams"]'):
        row = {p.get('name'): p.get('value') for p in item.findall('param')}
        if row.get('osmKey') == 'highway':
            capacity = float(row['laneCapacity'])
            if not math.isfinite(capacity) or capacity <= 0:
                raise ValueError(f'Invalid MATSim lane capacity: {row}')
            rules[row['osmValue']] = capacity
    if 'unclassified' not in rules:
        raise ValueError('MATSim converter must define an unclassified highway capacity')
    return rules


def calibrate_network(source, target, parameters, capacities, centers_path, bpr, network_crs=None,
                      *, vehicle_classes=frozenset({'passenger', 'truck', 'delivery'})):
    centers = gpd.read_file(centers_path, layer='city_centers').to_crs(2056)
    location = read_location(source)
    projection = location.get('projParameter')
    if projection in (None, '-', '!', '.'):
        projection = network_crs
    if not projection:
        raise ValueError('Calibrated SUMO network requires a projection or sumo_network_crs')
    transformer = Transformer.from_crs(CRS(projection), 2056, always_xy=True)
    offset = np.array([float(v) for v in location.get('netOffset', '0,0').split(',')])
    totals, fallbacks, preserved = Counter(), Counter(), Counter()
    reported = 0
    opener = gzip.open if str(source).endswith('.gz') else open
    target = Path(target)
    try:
        with opener(source, 'rb') as incoming, xml_stream(target) as stream, etree.xmlfile(stream, encoding='utf-8') as writer:
            reader = etree.iterparse(incoming, events=('start', 'end'), huge_tree=True,
                                     resolve_entities=False, no_network=True)
            _, root = next(reader)
            writer.write_declaration()
            with writer.element(root.tag, attrib=dict(root.attrib), nsmap=root.nsmap):
                batch = []
                for event, element in reader:
                    if event == 'end' and element.getparent() is root:
                        batch.append(element)
                        if len(batch) >= 4096:
                            _write_batch(batch, writer, parameters, capacities, centers,
                                         transformer, offset, bpr, totals, fallbacks, preserved, vehicle_classes)
                            batch.clear()
                            if totals['edges'] - reported >= 10000:
                                logger.info('SUMO calibrated network: %d road edges written', totals['edges'])
                                reported = totals['edges']
                _write_batch(batch, writer, parameters, capacities, centers,
                             transformer, offset, bpr, totals, fallbacks, preserved, vehicle_classes)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    if fallbacks:
        logger.warning('SUMO highway types absent from MATSim conversion rules use its unclassified capacity: %s', dict(fallbacks))
    if preserved:
        logger.info('SUMO calibration preserved non-highway links unchanged: %s', dict(preserved))
    logger.info('SUMO calibrated network complete: %d road edges written', totals['edges'])
    return dict(totals, capacity_fallbacks=dict(fallbacks), preserved_nonhighway_types=dict(preserved),
                capacity_units='vehicles/hour/link',
                speed_factors=parameters['speed_factors'], routing_parameters=parameters['routing_parameters'],
                bpr=bpr, capacity_source='MATSim OSM conversion laneCapacity rules; no sampling-dependent uplift')


def _write_batch(batch, writer, parameters, capacities, centers, transformer, offset, bpr, totals, fallbacks, preserved, vehicle_classes):
    edges = []
    for element in batch:
        if element.tag != 'edge' or element.get('function', 'normal') != 'normal' or not _road_lanes(element):
            continue
        kind = element.get('type', '')
        if not kind:
            raise ValueError(f'Missing OSM highway type on edge {element.get("id")}; use an OSM-derived network or disable calibrated routing')
        if any(token.startswith('highway.') for token in kind.split('|')):
            edges.append(element)
        else:
            # Bus access does not turn tram tracks or ferry routes into highways.
            preserved[kind] += 1
    if edges:
        shapes, lanes_by_edge, categories = [], [], []
        for edge in edges:
            if edge.find("param[@key='eqasim.speedFactor']") is not None:
                raise ValueError(f'Network already calibrated: edge {edge.get("id")} (factors must be applied once)')
            lanes = _road_lanes(edge)
            if not lanes:
                raise ValueError(f'Road edge has no lanes: {edge.get("id")}')
            tokens = [v.removeprefix('highway.') for v in edge.get('type', '').split('|') if v.startswith('highway.')]
            if not tokens:
                raise ValueError(f'Missing OSM highway type on edge {edge.get("id")}; use an OSM-derived network or disable calibrated routing')
            categories.append(tokens)
            lanes_by_edge.append(lanes)
            text = edge.get('shape') or lanes[0].get('shape')
            if not text:
                raise ValueError(f'Missing road geometry on edge {edge.get("id")}')
            xy = np.array([[float(v) for v in point.split(',')[:2]] for point in text.split()]) - offset
            shapes.append(shapely.LineString(xy))
        geometry = shapely.transform(np.asarray(shapes, dtype=object), transformer.transform, interleaved=False)
        exposure = city_exposure(geometry, centers)
        coefficients = parameters['routing_parameters']
        for edge, lanes, tokens, score in zip(edges, lanes_by_edge, categories, exposure):
            hierarchy = min(ROAD_CLASSES.get(v.removesuffix('_link'), 2) for v in tokens)
            group = ('motorway', 'primary', 'local')[hierarchy] + ('_center' if score > 0 else '_outside')
            factor = parameters['speed_factors'][group]
            speeds = [float(lane.get('speed')) for lane in lanes]
            length = float(lanes[0].get('length'))
            if not all(math.isfinite(v) and v > 0 for v in speeds) or not math.isfinite(length) or length < 0:
                raise ValueError(f'Invalid road speed/length on edge {edge.get("id")}')
            base_time = length / max(speeds)
            per_lane = min(capacities.get(v, capacities['unclassified']) for v in tokens)
            for kind in tokens:
                if kind not in capacities:
                    fallbacks[kind] += 1
            # MAROUTER uses one shared capacity per edge. Count each usable lane once.
            road_lanes = sum(any(lane_allows(lane, cls) for cls in vehicle_classes) for lane in lanes)
            if not road_lanes:
                continue
            penalty = coefficients['distance'] * length / 10 + base_time * (
                coefficients['motorway_roads'] * (hierarchy == 0)
                + coefficients['intermediate_roads'] * (hierarchy == 1) + coefficients['city_centers'] * score)
            for lane, speed in zip(lanes, speeds):
                lane.set('speed', format(speed * factor, '.15g'))
            values = dict(capacity=per_lane * road_lanes, capacityPerLane=per_lane,
                          routingPenalty=penalty, speedFactor=factor,
                          baseFreeTime=base_time, cityScore=score, bprAlpha=bpr['alpha'],
                          bprBeta=bpr['beta'], minSpeed=bpr['min_speed'])
            for key, value in values.items():
                name = PREFIX + key
                item = edge.find(f"param[@key='{name}']")
                if item is None:
                    item = etree.SubElement(edge, 'param', key=name)
                item.set('value', format(value, '.15g'))
            totals['edges'] += 1
            totals[group] += 1
    for element in batch:
        writer.write(element)
        element.getparent().remove(element)


def _road_lanes(edge):
    classes = {'passenger', 'taxi', 'delivery', 'truck', 'bus', 'motorcycle', 'moped', 'trailer', 'coach'}
    result = []
    for lane in edge.findall('lane'):
        allowed = lane.get('allow')
        disallowed = set(lane.get('disallow', '').split())
        permitted = (allowed == 'all' or bool(classes.intersection(allowed.split()))) if allowed is not None else (
            'all' not in disallowed and bool(classes - disallowed))
        if permitted:
            result.append(lane)
    return result
