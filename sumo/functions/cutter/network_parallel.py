"""Bounded parallel geometry work; network IDs are assembled in source order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import local

import numpy as np
import shapely
from shapely.geometry import LineString

from sumo.functions.scenario.network.tools import coordinates


def edge_geometries(elements, nodes, source, region, workers, intervals, whole_edges=False):
    """Yield original elements, shapes and inside fractions without mutating them."""
    # Prepared GEOS polygons have lazy native indexes; never share them across workers.
    polygon_wkb = shapely.to_wkb(region)
    worker = local()

    def initialize_worker():
        worker.region = shapely.from_wkb(polygon_wkb)
        shapely.prepare(worker.region)

    def batch_geometry(batch):
        polygon = worker.region
        rows = []
        for element in batch:
            edge = element.get("id")
            if edge not in source["edges"]:
                continue
            shape = element.get("shape")
            line = LineString(coordinates(shape)) if shape else LineString([
                (float(nodes[element.get(side)].get("x")), float(nodes[element.get(side)].get("y")))
                for side in ("from", "to")
            ])
            if line.length <= 1e-9:
                line = source["edges"][edge]["shape"]
                if line.length <= 1e-9:
                    raise ValueError(f"Cannot cut zero-length edge geometry: {edge}")
            rows.append((element, edge, line))
        shapes = np.asarray([row[2] for row in rows], dtype=object)
        touches = shapely.intersects(polygon, shapes)
        if whole_edges:
            return [(*row, [(0.0, 1.0)] if touched else [])
                    for row, touched in zip(rows, touches)]
        inside = shapely.covers(polygon, shapes)
        return [(*row, [(0.0, 1.0)] if covered else intervals(row[2], polygon) if touched else [])
                for row, covered, touched in zip(rows, inside, touches)]

    batches = (elements[start:start + 1000] for start in range(0, len(elements), 1000))
    if workers == 1:
        initialize_worker()
        for batch in batches:
            yield from batch_geometry(batch)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        for batch in batches:
            pending.append(pool.submit(batch_geometry, batch))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()
