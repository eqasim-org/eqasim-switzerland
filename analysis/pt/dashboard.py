"""Interactive dashboard of a PT count comparison (TL or TPG): one HTML file, <prefix>_dashboard.html, with four tabs.
- Overview: the boardings and the alightings per hour over the perimeter, with the 95 % interval of the reference;
  the boardings - alightings balance; the lines and the SBB / Lemanis comparisons.
- Stops: map of the stops with the boardings and alightings of each stop, hour and line.
- Lines: flows along each line in both directions (line_comparison.run).
- Asymmetries: direction, uphill / downhill and morning / evening asymmetries of the lines (line_asymmetry).
- Transfers: the transfers of the simulated passengers at the stations of the perimeter (analysis.pt.transfers).
- Trends (TL): annual passengers per line over the years of the operator (analysis.pt.TL_comparison.tl_annual).

The comparison stages are separate: the stop comparison (comparison_passenger_counts_lausanne / _geneva) writes
<prefix>_dashboard_stops.json and <prefix>_dashboard_transfers.json, the line comparison (line_comparison.run)
<prefix>_dashboard_lines.json, in the same output folder. Each one then calls assemble(), which writes the page with all the parts in the folder, so the page is
complete once both stages have run. Each part has the time it was written, shown on the page."""
import glob
import json
import math
import os
import re
from datetime import datetime

import numpy as np

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html.template")
TILE_URL = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{x}/{y}.jpeg"
PARTS    = ("stops", "lines", "transfers", "trends")

# Markers of the submodes of one stop are shifted by this distance (m) around the stop, in a direction of their own
SUBMODE_ORDER     = ["metro", "LEB", "train", "tram", "bus", "funicular", "cable car", "ferry"]
SUBMODE_OFFSET_M  = 35.0

# Tolerance (m) of the simplified outline of the perimeter
PERIMETER_TOLERANCE = 50.0


# The parts compared with the counts have a variant per year of the counts (TPG 2024 and 2025, switched on the page);
# the transfers (MATSim only) and the trends (annual passengers) are shared by the variants
VARIANT_PARTS = ("stops", "lines")
PART_FILE     = re.compile(r"(?P<part>stops|lines|transfers|trends)(?:_(?P<variant>[A-Za-z0-9]+))?")


def part_path(output_dir, prefix, part, variant = None):
    return os.path.join(output_dir, f"{prefix}_dashboard_{part}{'_' + str(variant) if variant else ''}.json")


def write_part(output_dir, prefix, part, payload, reference_name, source, variant = None, label = None):
    """Writes a part of the dashboard (part: "stops", "lines", "transfers" or "trends"; variant: the year of the counts when the
    page offers several, label: the name of the counts on the page, e.g. "TPG 2025") and the page with all the parts of
    the folder."""
    payload = dict(payload, reference = reference_name, label = label or reference_name, source = source,
                   generated = datetime.now().strftime("%Y-%m-%d %H:%M"))
    with open(part_path(output_dir, prefix, part, variant), "w", encoding = "utf-8") as f:
        json.dump(payload, f, separators = (",", ":"), ensure_ascii = False, allow_nan = False)

    return assemble(output_dir, prefix)


def assemble(output_dir, prefix):
    """<prefix>_dashboard.html from the parts in output_dir; None without any part. The page opens on the latest
    variant; a part without variant (written before the variants) is left out when the folder has variants."""
    variants, shared = {}, {}
    for path in glob.glob(os.path.join(output_dir, f"{prefix}_dashboard_*.json")):
        match = PART_FILE.fullmatch(os.path.basename(path)[len(f"{prefix}_dashboard_"):-len(".json")])
        if not match:
            continue
        with open(path, encoding = "utf-8") as f:
            payload = json.load(f)
        if match["part"] in VARIANT_PARTS:
            variants.setdefault(match["variant"] or "", {})[match["part"]] = payload
        else:
            shared[match["part"]] = payload

    if len(variants) > 1:
        variants.pop("", None)
    if not variants and not shared:
        return None

    order   = sorted(variants, reverse = True)
    labels  = {v: next(p.get("label", p["reference"]) for p in parts.values()) for v, parts in variants.items()}   # parts written before the labels: the reference
    title   = labels[order[0]] if order else next(p["reference"] for p in shared.values())
    payload = json.dumps({"variants": variants, "order": order, "labels": labels, **shared},
                         separators = (",", ":"), ensure_ascii = False).replace("</", "<\\/")

    with open(TEMPLATE, encoding = "utf-8") as f:
        html = f.read()
    html = html.replace("__TILE_URL__", TILE_URL).replace("__REF__", title).replace("__DATA__", payload)

    output_path = os.path.join(output_dir, f"{prefix}_dashboard.html")
    with open(output_path, "w", encoding = "utf-8") as f:
        f.write(html)

    contents = [f"{labels[v]}: {', '.join(sorted(variants[v]))}" for v in order] + sorted(shared)
    print(f"Dashboard ({'; '.join(contents)}) written to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Stops part
# ---------------------------------------------------------------------------

def _round(values, digits = 1):
    """Rounded numbers for the page: integers when they are, no NaN."""
    result = []
    for v in np.nan_to_num(np.asarray(values, dtype = float)):
        v = round(float(v), digits)
        result.append(int(v) if v.is_integer() else v)
    return result


def _hours(frame, column):
    """Array of 24 hourly values of a column of frame (indexed by hour)."""
    return frame[column].reindex(range(24), fill_value = 0.0).to_numpy()


def _submode_offset(submode, lat):
    """(dlat, dlon) in degrees of the marker of a submode: the first submode of SUBMODE_ORDER stays at the stop."""
    index = SUBMODE_ORDER.index(submode) if submode in SUBMODE_ORDER else len(SUBMODE_ORDER)
    if index == 0:
        return 0.0, 0.0
    angle = math.radians(90 - 72 * (index - 1))
    return (SUBMODE_OFFSET_M * math.sin(angle) / 111_320,
            SUBMODE_OFFSET_M * math.cos(angle) / (111_320 * math.cos(math.radians(lat))))


def _perimeter_outline(perimeter_shapefile):
    if not perimeter_shapefile or not os.path.exists(perimeter_shapefile):
        return None
    import geopandas as gpd

    outline = gpd.read_file(perimeter_shapefile).to_crs("EPSG:2056").geometry.simplify(PERIMETER_TOLERANCE)
    return json.loads(gpd.GeoSeries(outline, crs = "EPSG:2056").to_crs("EPSG:4326").to_json(drop_id = True))


def stop_records(mofr, gtfs_stops, stops_in_perimeter, line_column):
    """One record per stop (and submode when mofr has one) of the perimeter: hourly boardings and alightings of the
    reference (mean and variance) and of MATSim, in total and per line.

    mofr: one row per stop (gtfs_code), line (line_column) and hour, with stop_name, boardings_raw_mean,
    boardings_raw_std, alightings_raw_mean, alightings_raw_std, boardings_matsim, alightings_matsim and optionally
    submode. The variances of the lines and hours are summed, i.e. taken as independent."""
    df = mofr[mofr["gtfs_code"].isin(stops_in_perimeter)].copy()
    df["line"] = df[line_column].astype(str).str.replace(r"_[HR]$", "", regex = True)   # TPG 2024: 12_H and 12_R are line 12
    df["boardings_raw_var"]  = df["boardings_raw_std"].fillna(0) ** 2
    df["alightings_raw_var"] = df["alightings_raw_std"].fillna(0) ** 2
    if "submode" not in df.columns:
        df["submode"] = ""

    columns = ["boardings_raw_mean", "boardings_raw_var", "alightings_raw_mean", "alightings_raw_var",
               "boardings_matsim", "alightings_matsim"]
    by_line = df.groupby(["gtfs_code", "submode", "line", "hour"])[columns].sum()
    by_stop = by_line.groupby(level = ["gtfs_code", "submode", "hour"]).sum()

    coordinates = gtfs_stops.drop_duplicates("stop_id").set_index("stop_id")[["stop_lat", "stop_lon"]]
    names       = df.drop_duplicates(["gtfs_code", "submode"]).set_index(["gtfs_code", "submode"])["stop_name"]

    lines_of = {}
    for (code, submode, line), group in by_line.groupby(level = ["gtfs_code", "submode", "line"]):
        group = group.droplevel(["gtfs_code", "submode", "line"])
        lines_of.setdefault((code, submode), {})[line] = [_round(_hours(group, c)) for c in columns]

    records, missing = [], 0
    for (code, submode), group in by_stop.groupby(level = ["gtfs_code", "submode"]):
        if code not in coordinates.index:
            missing += 1
            continue
        lat, lon   = coordinates.loc[code, ["stop_lat", "stop_lon"]]
        dlat, dlon = _submode_offset(submode, lat) if submode else (0.0, 0.0)
        group      = group.droplevel(["gtfs_code", "submode"])
        records.append({
            "k": f"{code}|{submode}" if submode else code, "c": code, "n": names.get((code, submode), code),
            "s": submode or None, "y": round(lat + dlat, 6), "x": round(lon + dlon, 6),
            "h": [_round(_hours(group, c)) for c in columns],
            "l": lines_of.get((code, submode), {}),
        })

    if missing:
        print(f"Dashboard: {missing} stop(s) without coordinates left out")

    return records


def _sbb_records(sbb_station_df):
    """SBB stations: SBB boardings + alightings per day (ref), MATSim boardings + alightings (matsim), and when known
    the MATSim boardings (mb) and alightings (ma) per day and per hour (mh: [boardings x 24, alightings x 24])."""
    if sbb_station_df is None or sbb_station_df.empty:
        return []
    hourly = sbb_station_df.attrs.get("matsim_hourly", {})
    records = []
    for r in sbb_station_df.itertuples():
        record = {"n": r.station, "c": str(r.uic), "y": round(r.lat, 6), "x": round(r.lon, 6), "year": int(r.sbb_year),
                  "ref": float(r.sbb_total), "matsim": float(r.matsim_total)}
        if hasattr(r, "matsim_boardings"):
            record.update(mb = round(float(r.matsim_boardings), 1), ma = round(float(r.matsim_alightings), 1))
        if r.uic in hourly:
            record["mh"] = hourly[r.uic]
        records.append(record)
    return records


def _border_records(border_crossing_df):
    if border_crossing_df is None or border_crossing_df.empty:
        return []
    frame = border_crossing_df.replace({np.nan: None})
    return [{"line": str(r.line), "direction": str(r.direction), "ref": r.lemanis_load, "matsim": r.matsim_load,
             "y": r.marker_lat, "x": r.marker_lon} for r in frame.itertuples()]


def _lemanis_records(lemanis_period_mofr, gtfs_stops, periods):
    """Léman Express stops of the Lemanis 2022 counts, per period instead of per hour."""
    if lemanis_period_mofr is None or lemanis_period_mofr.empty:
        return None

    df = lemanis_period_mofr.copy()
    df["boardings_raw_var"]  = df["boardings_raw_std"].fillna(0) ** 2
    df["alightings_raw_var"] = df["alightings_raw_std"].fillna(0) ** 2
    columns = ["boardings_raw_mean", "boardings_raw_var", "alightings_raw_mean", "alightings_raw_var",
               "boardings_matsim", "alightings_matsim"]
    coordinates = gtfs_stops.drop_duplicates("stop_id").set_index("stop_id")[["stop_lat", "stop_lon"]]

    stops = []
    for (code, name), group in df.groupby(["gtfs_code", "stop_name"]):
        if code not in coordinates.index:
            continue
        group = group.groupby("period")[columns].sum().reindex(periods, fill_value = 0.0)
        lat, lon = coordinates.loc[code, ["stop_lat", "stop_lon"]]
        stops.append({"k": f"lemanis|{code}", "c": code, "n": name, "y": round(lat, 6), "x": round(lon, 6),
                      "p": [_round(group[c]) for c in columns]})

    return {"periods": list(periods), "stops": stops}


def write_stops(output_dir, prefix, reference_name, year, mofr, gtfs_stops, stops_in_perimeter, perimeter_shapefile,
                hour_range, line_column, sample_note = "", sbb_station_df = None, border_crossing_df = None,
                lemanis_period_mofr = None, lemanis_periods = None, source = "", variant = None):
    """Writes the stops part of the dashboard (and the page). The overview of the page is computed from these records."""
    payload = {
        "year":      year,
        "hours":     list(hour_range),
        "note":      sample_note,
        "stops":     stop_records(mofr, gtfs_stops, stops_in_perimeter, line_column),
        "perimeter": _perimeter_outline(perimeter_shapefile),
        "sbb":       _sbb_records(sbb_station_df),
        "border":    _border_records(border_crossing_df),
        "lemanis":   _lemanis_records(lemanis_period_mofr, gtfs_stops, lemanis_periods or []),
    }
    print(f"Dashboard: {len(payload['stops'])} stops, {len(payload['sbb'])} SBB stations")

    return write_part(output_dir, prefix, "stops", payload, reference_name, source, variant, f"{reference_name} {year}")


def write_transfers(output_dir, prefix, reference_name, simulation_path, schedule_path, perimeter_shapefile, input_downsampling):
    """Writes the transfers part of the dashboard (MATSim only) and the page; nothing without the transit schedule."""
    if schedule_path is None:
        print(f"No transit schedule in {simulation_path}: the dashboard has no transfers tab")
        return None
    from analysis.pt import transfers

    payload = transfers.build(simulation_path, schedule_path, perimeter_shapefile, input_downsampling)
    return write_part(output_dir, prefix, "transfers", payload, reference_name, simulation_path)
