"""Asymmetries of the use of the lines, in the counts of the operator (TL / TPG) and in MATSim, computed by the line
comparison (line_comparison.run): <prefix>_line_asymmetry_segments.csv, <prefix>_line_asymmetry_lines.csv and the
Asymmetries tab of the dashboard (analysis.pt.dashboard):
- between the two directions of a connection: more passengers one way than the other (in Lausanne, people ride uphill and
  walk downhill). With the elevations of the stops (osm/elevations.csv of the pipeline, the cache of the elevations of the
  network nodes), the connections climbing at least MIN_GRADE tell how much more people ride uphill than downhill;
- between the morning and the evening: a direction busier in the morning peak and the other one in the evening peak
  (commuters going to work and back home);
- at the stops: more boardings than alightings (or the opposite), over the day or in a peak.

The index of a connection is (A - B) / (A + B), A and B the passengers on board in its two directions (A: the direction of
the longest route of the line); -1 to 1, 0 when both directions carry the same number of passengers. The flows of the peaks
are the sums of the hourly flows (line_comparison._hourly_flow), the daily ones the cumulative daily flows."""
import math
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PERIODS = {"day": None, "am": list(range(6, 9)), "pm": list(range(16, 19))}
PERIOD_NAMES = {"day": "All day", "am": "Morning peak (6-9 h)", "pm": "Evening peak (16-19 h)"}
MIN_GRADE = 0.02                  # connections flatter than 2 % are neither uphill nor downhill
MAX_ELEVATION_DISTANCE = 100.0    # m between a stop and the closest point of the elevation cache
SOURCES = ("ref", "matsim")


def stop_elevations(elevation_path, xy):
    """{stop code: elevation (m)} from the elevation cache (x, y, z in LV95) of the pipeline, for the stops with a point of
    the cache within MAX_ELEVATION_DISTANCE; {} without the cache."""
    if not elevation_path or not os.path.exists(elevation_path) or not xy:
        print(f"No elevation cache ({elevation_path}): no uphill / downhill analysis")
        return {}

    codes = list(xy)
    points = np.array([xy[c] for c in codes])
    (x0, y0), (x1, y1) = points.min(axis = 0) - 1000, points.max(axis = 0) + 1000
    cache = pd.read_csv(elevation_path, usecols = ["x", "y", "z"])
    cache = cache[cache["x"].between(x0, x1) & cache["y"].between(y0, y1) & (cache["z"] > 0)]  # 0: outside Switzerland
    if cache.empty:
        return {}

    distances, indices = cKDTree(cache[["x", "y"]].to_numpy()).query(points)
    z = cache["z"].to_numpy()
    return {code: round(float(z[i]), 1) for code, d, i in zip(codes, distances, indices) if d <= MAX_ELEVATION_DISTANCE}


def _clean(values):
    return [int(v) if float(v).is_integer() else round(float(v), 1) for v in values]


def source_data(flows, hourly, boardings, stops):
    """The data of a source (MATSim or the operator) for the page: flows {orientation: daily flows per connection},
    hourly {orientation: hourly flows (connections x 24)}, boardings {orientation: boardings per hour}, stops: {code:
    [boardings per hour, alightings per hour]} of both directions. None without any direction."""
    if not flows:
        return None
    return {
        "daily":     {o: _clean(np.clip(v, 0, None)) for o, v in flows.items()},
        "hourly":    {o: [_clean(row) for row in v] for o, v in hourly.items()},
        "boardings": {o: _clean(v) for o, v in boardings.items()},
        "stops":     stops,
    }


def period_flows(source, orientation, period):
    """Passengers on board of each connection in the period, in the order of the connections of the fwd direction."""
    if source is None or orientation not in source["daily"]:
        return None
    hours = PERIODS[period]
    values = np.array(source["daily"][orientation], dtype = float) if hours is None \
        else np.array(source["hourly"][orientation], dtype = float)[:, hours].sum(axis = 1)
    return values if orientation == "fwd" else values[::-1]


def _index(a, b):
    return (a - b) / (a + b) if a + b > 0 else np.nan


def segment_grades(order, xy, elevations):
    """Gradient of each connection of the fwd direction (None without the elevation of both stops)."""
    grades = []
    for a, b in zip(order[:-1], order[1:]):
        if a in elevations and b in elevations and a in xy and b in xy:
            distance = math.hypot(xy[b][0] - xy[a][0], xy[b][1] - xy[a][1])
            grades.append(round((elevations[b] - elevations[a]) / distance, 4) if distance > 0 else None)
        else:
            grades.append(None)
    return grades


def line_metrics(source, grades):
    """Indicators of the line for each period:
    - direction: (A - B) / (A + B) over all its connections (A: passengers on board in the fwd direction);
    - local: sum |A - B| / sum (A + B), the asymmetry of the connections, also when it cancels out along the line;
    - uphill: (up - down) / (up + down) over the connections climbing at least MIN_GRADE (positive: more passengers uphill);
    and tidal: the mean over the connections, weighted by their passengers in the peaks, of |index morning - index evening| / 2
    (1: everybody goes one way in the morning and the other way in the evening)."""
    if source is None:
        return None
    result = {}
    for period in PERIODS:
        f, r = period_flows(source, "fwd", period), period_flows(source, "rev", period)
        if f is None or r is None:
            result[period] = None
            continue
        up = down = 0.0
        for k, grade in enumerate(grades):
            if grade is not None and abs(grade) >= MIN_GRADE:
                up, down = (up + f[k], down + r[k]) if grade > 0 else (up + r[k], down + f[k])
        total = f.sum() + r.sum()
        result[period] = {
            "direction": _index(f.sum(), r.sum()),
            "local": np.abs(f - r).sum() / total if total > 0 else np.nan,
            "uphill": _index(up, down),
        }

    flows = {p: (period_flows(source, "fwd", p), period_flows(source, "rev", p)) for p in ("am", "pm")}
    if all(f is not None and r is not None for f, r in flows.values()):
        (fa, ra), (fp, rp) = flows["am"], flows["pm"]
        weights = fa + ra + fp + rp
        with np.errstate(invalid = "ignore", divide = "ignore"):
            change = np.abs(np.nan_to_num((fa - ra) / (fa + ra)) - np.nan_to_num((fp - rp) / (fp + rp))) / 2
        result["tidal"] = float((change * weights).sum() / weights.sum()) if weights.sum() > 0 else np.nan
    else:
        result["tidal"] = np.nan

    return result


def _json_number(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), 3)


def write_tables(output_dir, prefix, lines):
    """Writes the tables of the connections and of the lines; returns {line: {ref, matsim: indicators}} for the dashboard.
    lines: {line: {submode, line_id, titles, order, stops, z, grade, src: {ref, matsim}}} (line_comparison.run)."""
    segment_rows, line_rows = [], []
    for line, d in lines.items():
        d["metrics"] = {s: line_metrics(d["src"][s], d["grade"] or []) for s in SOURCES}

        names = {code: d["stops"][code][0] if code in d["stops"] else code for code in d["order"]}
        for k, (a, b) in enumerate(zip(d["order"][:-1], d["order"][1:])):
            row = dict(line = line, line_id = d["line_id"], from_stop = names[a], to_stop = names[b], position = k,
                       elevation_from = d["z"].get(a), elevation_to = d["z"].get(b), grade = d["grade"][k] if d["grade"] else None)
            for s in SOURCES:
                column = "matsim" if s == "matsim" else prefix
                for period in PERIODS:
                    f, r = period_flows(d["src"][s], "fwd", period), period_flows(d["src"][s], "rev", period)
                    row[f"{period}_ab_{column}"] = np.nan if f is None else f[k]
                    row[f"{period}_ba_{column}"] = np.nan if r is None else r[k]
                    row[f"{period}_index_{column}"] = np.nan if f is None or r is None else _index(f[k], r[k])
            segment_rows.append(row)

        row = dict(line = line, line_id = d["line_id"], submode = d["submode"], direction_a = d["titles"]["fwd"])
        for s in SOURCES:
            column, m = ("matsim" if s == "matsim" else prefix), d["metrics"][s]
            for period in PERIODS:
                for name in ("direction", "local", "uphill"):
                    row[f"{period}_{name}_{column}"] = np.nan if not m or not m[period] else m[period][name]
            row[f"tidal_{column}"] = np.nan if not m else m["tidal"]
        line_rows.append(row)

        d["metrics"] = {s: None if m is None else {
            **{p: None if m[p] is None else {k: _json_number(v) for k, v in m[p].items()} for p in PERIODS},
            "tidal": _json_number(m["tidal"])} for s, m in d["metrics"].items()}

    pd.DataFrame(segment_rows).to_csv(os.path.join(output_dir, f"{prefix}_line_asymmetry_segments.csv"), index = False)
    pd.DataFrame(line_rows).to_csv(os.path.join(output_dir, f"{prefix}_line_asymmetry_lines.csv"), index = False)

    return {line: d["metrics"] for line, d in lines.items()}
