"""Route unique directed facility pairs and restore the mode-choice trip keys."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import islice
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from time import perf_counter

import numpy as np
import polars as pl
from pyproj import Transformer
from mode_choice.defaults import Defaults

COORDINATES = ["origin_x", "origin_y", "destination_x", "destination_y"]
SNAP_RADIUS_M = 150
_worker = local()


def route(trips, mode, query):
    return route_batch(trips, mode, lambda pairs: [query(tuple(row[:2]), tuple(row[2:])) for row in pairs])


def route_batch(trips, mode, query):
    return route_batches(trips, (mode,), query)


def route_batches(trips, modes, query, *, beeline_limits_m=None, excluded_value=None, min_route_distance_m=0):
    columns = [f"{mode}_{variable}" for mode in modes for variable in ("distance_km", "travel_time_min")]
    pairs = trips.select(COORDINATES).unique(maintain_order=True)
    if pairs.is_empty():
        return trips.select("trip_id", *[pl.lit(None, dtype=pl.Float64).alias(name) for name in columns])

    points = [pairs[name].to_numpy() for name in COORDINATES]
    results = np.full((pairs.height, len(columns)), np.nan)
    eligible = None
    rows = None
    if beeline_limits_m is not None or min_route_distance_m:
        squared_distance = squared_beeline_distance(*points)
        requested = squared_distance >= min_route_distance_m ** 2
        if beeline_limits_m is not None:
            limits = np.array([beeline_limits_m[mode] for mode in modes])
            eligible = squared_distance[:, None] <= limits ** 2
            requested &= eligible.any(axis=1)
        rows = np.flatnonzero(requested)
        points = [point[rows] for point in points]

    if len(points[0]):
        transformer = Transformer.from_crs(2056, 4326, always_xy=True)
        origin = transformer.transform(points[0], points[1])
        destination = transformer.transform(points[2], points[3])
        coordinates = np.column_stack((*origin, *destination))
        valid = np.isfinite(coordinates).all(axis=1)
        if valid.any():
            selected = rows[valid] if rows is not None else valid
            if eligible is None:
                results[selected] = query(coordinates[valid])
            else:
                results[selected] = query(coordinates[valid], eligible[selected])

    if eligible is not None:
        finite = np.isfinite(squared_distance)
        for index in range(len(modes)):
            results[finite & ~eligible[:, index], 2 * index:2 * index + 2] = excluded_value

    if min_route_distance_m:
        short = squared_distance < min_route_distance_m ** 2
        results[short, ::2] = np.sqrt(squared_distance[short])[:, None] / 1000
        results[short, 1::2] = 0.0

    pairs = pairs.with_columns(
        pl.Series(name, results[:, index], nan_to_null=True) for index, name in enumerate(columns)
    )
    return (trips.select("trip_id", *COORDINATES)
            .join(pairs, on=COORDINATES, how="left", maintain_order="left", validate="m:1")
            .select("trip_id", *columns))


def squared_beeline_distance(origin_x, origin_y, destination_x, destination_y):
    return (origin_x - destination_x) ** 2 + (origin_y - destination_y) ** 2


@contextmanager
def make_query(backend, graph, mode):
    if backend == "osrm":
        with osrm_graph_path(graph) as alias:
            yield osrm_query(alias)
    elif backend == "valhalla":
        yield valhalla_query(graph, mode)
    else:
        raise ValueError(f"Unsupported OSM routing backend: {backend}")


@contextmanager
def osrm_graph_path(graph):
    # OSRM strips OSM suffixes anywhere in the path, including cache directory names.
    with TemporaryDirectory(prefix="eqasim-osrm-") as temp:
        alias = Path(temp) / "graph"
        graph = Path(graph)
        alias.symlink_to(graph.parent.resolve(), target_is_directory=True)
        yield str(alias / graph.name)


def route_active_modes(trips, graphs, backend, *, threads, beeline_limits_m=None, excluded_value=None,
                       min_route_distance_m=0, routing_seconds=None):
    """Distribute bounded batches over persistent native routing workers."""
    modes = ("walk", "bike")

    def query(pairs, eligible=None):
        results = np.full((len(pairs), 2 * len(modes)), np.nan)
        for index, mode in enumerate(modes):
            selected = slice(None) if eligible is None else eligible[:, index]
            mode_pairs = pairs[selected]
            if len(mode_pairs):
                started = perf_counter()
                results[selected, 2 * index:2 * index + 2] = parallel_query(
                    mode_pairs, graphs[mode], backend, mode, threads,
                )
                if routing_seconds is not None:
                    routing_seconds[mode] = perf_counter() - started
        return results

    return route_batches(
        trips, modes, query, beeline_limits_m=beeline_limits_m, excluded_value=excluded_value,
        min_route_distance_m=min_route_distance_m,
    )


def parallel_query(pairs, graph, backend, mode, threads):
    chunk_size = min(256, max(1, len(pairs) // threads))
    chunks = (pairs[start:start + chunk_size] for start in range(0, len(pairs), chunk_size))
    workers = min(threads, len(pairs))
    if backend == "osrm":
        # The binding holds the GIL. Separate processes share the graph's mapped files.
        with osrm_graph_path(graph) as alias, ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=init_query,
            initargs=(partial(osrm_query, alias, algorithm="CH"),),
        ) as executor:
            return collect_batches(executor, chunks, len(pairs), workers)

    # Valhalla releases the GIL. Give each thread its own Actor and tile cache.
    with ThreadPoolExecutor(max_workers=workers, initializer=init_query,
                            initargs=(partial(valhalla_query, graph, mode),)) as executor:
        return collect_batches(executor, chunks, len(pairs), workers)


def init_query(factory):
    _worker.query = factory()


def query_batch(pairs):
    return np.asarray([_worker.query(tuple(pair[:2]), tuple(pair[2:])) for pair in pairs], dtype=np.float64)


def collect_batches(executor, chunks, count, workers):
    result = np.empty((count, 2))
    pending = deque(executor.submit(query_batch, chunk) for chunk in islice(chunks, workers * 2))
    start = 0
    while pending:
        batch = pending.popleft().result()
        chunk = next(chunks, None)
        if chunk is not None:
            pending.append(executor.submit(query_batch, chunk))
        result[start:start + len(batch)] = batch
        start += len(batch)
    return result


def osrm_query(graph, algorithm=Defaults.active_osrm_algorithm):
    import osrm

    engine = osrm.OSRM(algorithm=algorithm, storage_config=graph, use_shared_memory=False, use_mmap=True)

    def query(start, end):
        params = osrm.RouteParameters(coordinates=[start, end], overview="false", generate_hints=False,
                                      radiuses=[SNAP_RADIUS_M, SNAP_RADIUS_M])
        try:
            result = engine.Route(params)
        except RuntimeError as error:
            if str(error).split(" - ", 1)[0] in ("NoRoute", "NoSegment"):
                return None, None
            raise
        summary = result["routes"][0]
        return summary["distance"] / 1000, summary["duration"] / 60

    return query


def valhalla_query(graph, mode):
    from valhalla import Actor, ValhallaError

    config = json.loads(Path(graph).read_text())
    config["logging"]["type"] = ""
    actor = Actor(config)
    costing = {"walk": "pedestrian", "bike": "bicycle"}[mode]

    def query(start, end):
        locations = [{"lon": lon, "lat": lat, "search_cutoff": SNAP_RADIUS_M} for lon, lat in (start, end)]
        try:
            result = actor.route({"locations": locations, "costing": costing, "units": "kilometers",
                                  "directions_type": "none", "shape_format": "no_shape"})
        except ValhallaError as error:
            if error.code in (154, 170, 171, 442):
                return None, None
            raise
        summary = result["trip"]["summary"]
        return summary["length"], summary["time"] / 60

    return query
