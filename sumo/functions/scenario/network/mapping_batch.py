"""Batch the common coordinate-only case through compiled GEOS predicates."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import shapely

from sumo.functions.parallel import ordered_map
from sumo.functions.scenario.network.search import SEARCH_STEP
from sumo.functions.scenario.tools import elements


def mapped_batches(index, source, types, size=10000, workers=1):
    """Share read-only geometry; publish worker matches and XML in input order."""
    def inputs():
        known, initial, batch = dict(types), dict(types), []
        for element in elements(source, ("vType", "trip")):
            element = copy.deepcopy(element)
            batch.append(element)
            if element.tag == "vType":
                known[element.get("id")] = element.get("vClass", "passenger")
            if len(batch) >= size:
                yield batch, initial
                initial, batch = dict(known), []
        if batch:
            yield batch, initial

    def prepare(value):
        batch, known = value
        return batch, prime(index, batch, known, store=False)

    if workers == 1:
        results = map(prepare, inputs())
        for batch, matches in results:
            index.cache.update(matches)
            yield from batch
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch, matches in ordered_map(pool, prepare, inputs(), workers):
            index.cache.update(matches)
            yield from batch


def prime(index, batch, types, store=True):
    known = dict(types)
    matches = {}
    groups = {}
    for element in batch:
        if element.tag == "vType":
            known[element.get("id")] = element.get("vClass", "passenger")
            continue
        vehicle_class = known.get(element.get("type"), "passenger")
        for side in ("from", "to"):
            if element.get(side) is not None:
                continue
            geographic = element.get(side + "LonLat")
            coordinates = geographic or element.get(side + "XY")
            if coordinates is None or (geographic and index.forward is None):
                continue
            try:
                xy = tuple(map(float, coordinates.split(",")))
            except ValueError:
                continue
            if len(xy) != 2 or not np.isfinite(xy).all():
                continue
            column = side + "_" + vehicle_class
            if column not in index.frame.columns:
                continue
            groups.setdefault((column, bool(geographic)), []).append(xy)
    for (column, geographic), values in groups.items():
        xy = np.unique(np.asarray(values), axis=0)
        if geographic:
            x, y = index.forward.transform(xy[:, 0], xy[:, 1])
            xy = np.column_stack((x, y)) + index.offset
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy):
            uncached = np.asarray([(column, *point) not in index.cache for point in xy])
            xy = xy[uncached]
        if not len(xy):
            continue
        indices, tree, _ = index.tree(column)
        if not len(indices):
            continue
        points = shapely.points(xy)
        pairs = tree.query_nearest(points, all_matches=True)
        point_ids, edge_ids = pairs[0], indices[pairs[1]]
        lines = index.shapes[edge_ids]
        fractions = shapely.line_locate_point(lines, points[point_ids], normalized=True)
        snaps = shapely.line_interpolate_point(lines, fractions, normalized=True)
        distances = shapely.distance(points[point_ids], snaps)
        valid = np.isfinite(fractions) & np.isfinite(distances)
        if index.region is not None:
            valid &= shapely.covers(index.region, snaps)
        if index.radius is not None:
            valid &= distances <= index.radius
        rows = pl.DataFrame({
            "point": point_ids[valid], "edge": edge_ids[valid],
            "id": [index.ids[i] for i in edge_ids[valid]],
            "fraction": fractions[valid], "distance": distances[valid],
        }).sort("point", "distance", "id").unique("point", maintain_order=True)
        for point, edge, identifier, fraction, distance in rows.iter_rows():
            radius = max(SEARCH_STEP, float(np.ceil(distance / SEARCH_STEP) * SEARCH_STEP))
            key = (column, *xy[point])
            matches[key] = {
                "edge": identifier, "position": fraction * index.lengths[edge],
                "distance_m": distance, "score_m": distance,
                "search_radius_m": radius if index.radius is None else min(radius, index.radius),
            }
    if store:
        index.cache.update(matches)
    return matches
