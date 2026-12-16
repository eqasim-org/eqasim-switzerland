"""Resolve ASTRA sensor footprints to unique directed SUMO road edges."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point

from analysis.counts.cantons.ch_overrides import STATION_OSM_OVERRIDES
from analysis.counts.matching.road_matching import angular_difference, local_geometry_angle


def inventory_path(counts_path):
    return Path(counts_path) / 'Switzerland/astra_sensors/sensors_20261118.csv'


def definitions(counts_path):
    """Prefer reviewed branches; otherwise retain every individual lane sensor."""
    path = inventory_path(counts_path)
    result = {}
    if path.is_file():
        frame = pd.read_csv(path)
        for station, rows in frame.groupby('station_id'):
            groups = []
            for row in rows.itertuples():
                if not np.isfinite([row.Geo_O_LV95, row.Geo_N_LV95, row.FR]).all():
                    continue
                groups.append(dict(group=f'sensor_{row.Sensor_ID}', x=float(row.Geo_O_LV95),
                                   y=float(row.Geo_N_LV95), direction=int(row.FR),
                                   sensor_ids=[int(row.Sensor_ID)]))
            if len(groups) != len(rows):
                # Incomplete inventory must not silently become a partial station.
                groups = []
            result[str(int(station))] = dict(reviewed=False, groups=groups)
    for station, groups in STATION_OSM_OVERRIDES.items():
        result[str(station)] = dict(reviewed=True, groups=groups)
    return result


def match(station, roads, radius, tolerance):
    """Require the complete footprint, summing each measured edge only once."""
    definition = json.loads(station.astra_groups)
    groups = definition['groups']
    if not groups or not getattr(station, 'astra_groups_inside_region', True):
        return [], 'incomplete_sensor_footprint'
    selected = []
    for group in groups:
        point = Point(group['x'], group['y'])
        candidates = roads.iloc[roads.sindex.query(point.buffer(radius), predicate='intersects')].copy()
        # A-road observations can include measured motorway entry/exit branches.
        if str(getattr(station, 'astra_route', '')).strip().startswith('A'):
            candidates = candidates.loc[candidates.road_type.str.contains(r'highway\.(?:motorway|trunk)(?:_link)?(?:\||$)', regex=True, na=False)].copy()
        candidates['distance'] = candidates.geometry.distance(point)
        candidates['road_angle'] = candidates.geometry.map(lambda g: local_geometry_angle(g, point))
        if 'angle' in group:
            candidates = candidates.loc[angular_difference(candidates.road_angle, group['angle']) <= tolerance].copy()
        if candidates.empty:
            return [], 'incomplete_sensor_footprint'
        reference = str(group.get('osm_id', ''))
        candidates['osm_preference'] = ~candidates.osm_id.astype(str).eq(reference)
        candidate = candidates.sort_values(['osm_preference', 'distance', 'link_id'], kind='stable').iloc[0]
        selected.append(dict(id=station.id, link_id=candidate.link_id,
                             distance=float(candidate.distance), num_lanes=int(candidate.num_lanes),
                             road_angle=float(candidate.road_angle), direction_number=group['direction'],
                             measurement_group=str(group['group']), sensor_ids=json.dumps(group.get('sensor_ids', [])),
                             reference_x=group['x'], reference_y=group['y'], reference_osm_id=reference,
                             match_method='reviewed_sensor_group' if definition['reviewed'] else 'lane_sensor',
                             from_node=candidate.from_node, to_node=candidate.to_node))
    # Several lane sensors on one carriageway represent one edge flow.
    unique = {}
    for row in selected:
        old = unique.get(row['link_id'])
        if old:
            if old['direction_number'] != row['direction_number'] or definition['reviewed']:
                return [], 'duplicated_sensor_branches'
            old['sensor_ids'] = json.dumps(sorted(set(json.loads(old['sensor_ids']) + json.loads(row['sensor_ids']))))
            old['measurement_group'] += ',' + row['measurement_group']
        else:
            unique[row['link_id']] = row
    rows = list(unique.values())
    for first in rows:
        for second in rows:
            if first is second:
                continue
            if first['direction_number'] == second['direction_number']:
                if first['to_node'] == second['from_node']:
                    return [], 'serial_sensor_branches'
            elif angular_difference(first['road_angle'], second['road_angle']) < 90:
                return [], 'inconsistent_sensor_directions'
    return rows, 'matched'
