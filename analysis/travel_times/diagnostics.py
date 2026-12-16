"""Portable spatial diagnostics from cached travel times and directed routes."""
import base64
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from pyproj import Transformer

from analysis.travel_times.comparison import pair_trips

logger = logging.getLogger("synpp")
TEMPLATE = Path(__file__).with_name("diagnostics.html.template")


def configure(context):
    context.stage("analysis.travel_times.APIs.get")
    context.stage("analysis.travel_times.matsim.get")
    context.stage("analysis.travel_times.matsim.route")
    context.stage("analysis.counts.matching.network")
    context.config("output_path")
    context.config("output_id")
    context.config("simulation_directory", "simulation_output")


def execute(context):

    # Reuse paired observations and routes; never call a routing engine or API.

    references = context.stage("analysis.travel_times.APIs.get")
    simulations = context.stage("analysis.travel_times.matsim.get")
    _, paths = context.stage("analysis.travel_times.matsim.route")
    network = context.stage("analysis.counts.matching.network")
    outputs = {}
    for api, reference in references.items():
        out = Path(context.config("output_path")) / context.config("output_id") / context.config("simulation_directory") / ("travel_times_" + api)
        outputs[api] = build_report(reference, simulations[api], paths[api], network, out, api)

    # Return exported report paths.

    return outputs


def build_report(reference, simulated, routes_path, network, out, api):
    """Preprocess numerical summaries and compress all map data into one HTML."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paired = pair_trips(reference, simulated).reset_index(drop=True)
    if paired.empty:
        raise ValueError("No paired travel-time observations for spatial diagnostics")
    # Route order must match the paired observations, independent of CSV row order.
    routes = pd.read_csv(routes_path, usecols=["identifier", "links"], dtype=str)
    paired["identifier"] = paired.identifier.astype(str)
    paired = paired.merge(routes, on="identifier", how="left", validate="one_to_one")
    geometry = network.get_geometry()
    link_ids = pd.Index(geometry.link_id.astype(str))
    if not link_ids.is_unique:
        raise ValueError("Duplicate directed link IDs in diagnostic network")
    offsets = [0]
    pieces = []
    # Chunk tokenization to avoid expanding all routes into Python objects at once.
    for start in range(0, len(paired), 5000):
        split = paired.links.iloc[start:start + 5000].fillna("").str.split("-")
        lengths = split.str.len().to_numpy()
        codes = link_ids.get_indexer(split.explode().to_numpy()).astype(np.int32)
        pieces.append(codes)
        offsets.extend((np.cumsum(lengths) + offsets[-1]).tolist())
    codes = np.concatenate(pieces)
    offsets = np.asarray(offsets, dtype=np.int32)
    errors = paired.error_min.to_numpy(dtype=float)
    included = paired.included.to_numpy(dtype=bool)
    stats = aggregate_links(offsets, codes, errors, included, len(link_ids))
    used = np.flatnonzero(stats[:, :, 0].sum(axis=1) > 0)
    lookup = np.full(len(link_ids), -1, dtype=np.int32)
    lookup[used] = np.arange(len(used))
    valid = codes >= 0
    codes[valid] = lookup[codes[valid]]
    shape = geometry.iloc[used][["link_id", "geometry"]].to_crs(2056)
    shape.geometry = shape.geometry.simplify(8)
    shape = shape.to_crs(4326)
    links = [[str(row.link_id), [[round(y, 5), round(x, 5)] for x, y in row.geometry.coords]] for row in shape.itertuples()]
    # Compact column positions are documented in the HTML's TRIP schema.
    transformer = Transformer.from_crs(2056, 4326, always_xy=True)
    ox, oy = transformer.transform(paired.origin_x.to_numpy(), paired.origin_y.to_numpy())
    dx, dy = transformer.transform(paired.destination_x.to_numpy(), paired.destination_y.to_numpy())
    reasons = (paired.distance_mismatch.astype(int) + 2 * paired.access_egress_mismatch.astype(int) + 4 * paired.time_mismatch.astype(int)).to_numpy()
    trips = [[str(r.identifier), round(float(r.departure_time_api) / 3600, 3), round(float(r.euclidean_distance_km_api), 3),
              finite(r.travel_time_min_api), finite(r.travel_time_min_matsim), finite(r.error_min), finite(r.error_pct), int(reasons[i]),
              round(oy[i], 5), round(ox[i], 5), round(dy[i], 5), round(dx[i], 5),
              int(np.floor(r.origin_x / 2000)), int(np.floor(r.origin_y / 2000)), int(np.floor(r.destination_x / 2000)), int(np.floor(r.destination_y / 2000)),
              finite(r.distance_km_api), finite(r.distance_km_matsim)] for i, r in enumerate(paired.itertuples())]
    # Cell bounds are computed once in the source CRS, rather than in the browser.
    cells = {}
    for x, y in set((r[12], r[13]) for r in trips) | set((r[14], r[15]) for r in trips):
        xs, ys = transformer.transform([x*2000, (x+1)*2000, (x+1)*2000, x*2000], [y*2000, y*2000, (y+1)*2000, (y+1)*2000])
        cells[f"{x},{y}"] = [[round(yy, 5), round(xx, 5)] for xx, yy in zip(xs, ys)]
    payload = {"api": api.upper(), "trips": trips, "links": links, "offsets": offsets.tolist(), "codes": codes.tolist(), "cells": cells}
    compressed = base64.b64encode(gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), compresslevel=3)).decode()
    html = TEMPLATE.read_text().replace("__PAYLOAD__", compressed)
    target = out / "travel_time_diagnostics.html"
    target.write_text(html)
    paired.drop(columns="links").to_csv(out / "diagnostic_trip_errors.csv", index=False)
    for status, index in [("included", 0), ("excluded", 1)]:
        result = pd.DataFrame(stats[used, index], columns=["trips", "overestimated", "underestimated", "sum_error_min"])
        result.insert(0, "link_id", link_ids[used])
        result["mean_route_error_min"] = result.sum_error_min / result.trips.where(result.trips > 0)
        result.to_csv(out / f"diagnostic_link_errors_{status}.csv", index=False)
    counts = {"pairs": len(paired), "included": int(included.sum()), "excluded": int((~included).sum()), "mapped_links": len(used),
              "unmapped_link_occurrences": int((~valid).sum()), "pairs_without_route": int(paired.links.isna().sum())}
    (out / "diagnostic_summary.json").write_text(json.dumps(counts, indent=2))
    logger.info("Travel-time diagnostics: %s; saved %s (%.1f MB)", counts, target, target.stat().st_size / 1e6)
    return str(target)


def finite(value):
    return round(float(value), 3) if np.isfinite(value) else None


@njit(cache=True)
def aggregate_links(offsets, codes, errors, included, count):
    """Count distinct trips per directed link, not repeated visits within a trip."""
    stats = np.zeros((count, 2, 4))
    seen = np.full(count, -1, dtype=np.int32)
    for trip in range(len(errors)):
        if not np.isfinite(errors[trip]):
            continue
        status = 0 if included[trip] else 1
        for pos in range(offsets[trip], offsets[trip+1]):
            link = codes[pos]
            if link < 0 or seen[link] == trip:
                continue
            seen[link] = trip
            stats[link, status, 0] += 1
            stats[link, status, 1] += errors[trip] > 0
            stats[link, status, 2] += errors[trip] < 0
            stats[link, status, 3] += errors[trip]
    return stats


def validate(context):
    from synthesis.prepared.tables import implementation_token
    from analysis.travel_times import comparison
    return implementation_token(__file__, str(TEMPLATE), comparison.__file__)
