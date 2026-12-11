import argparse
import glob
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "transit_schedule"))
sys.path.insert(0, os.path.join(HERE, "..", "TPG_comparison"))

import visualize # pyright: ignore[reportMissingImports]
from analysis.pt import dashboard
import passenger_profiles # pyright: ignore[reportMissingImports]
import line_asymmetry # pyright: ignore[reportMissingImports]
import gtfs_utils # pyright: ignore[reportMissingImports]
import matsim_events # pyright: ignore[reportMissingImports]
from analysis import simulation_run
from analysis.pt.counts_matching import filter_to_simulated_flow
from comparison_passenger_counts_lausanne import TL_TO_MATSIM_LINE, SUBMODE_NAMES, SUBMODE_OF_LINE

# Folder of the outputs of the TL comparisons in the simulation folder (comparison_passenger_counts_lausanne)
TL_OUTPUT_FOLDER = "pt_comparison_tl"

MAX_SNAP_DISTANCE = 250.0

# Elevations of the network nodes (relative to data_path), for the uphill / downhill connections of the asymmetry map
ELEVATION_PATH = os.path.join("osm", "elevations.csv")


def configure(context):
    # TL stops are placed at the stops of the GTFS of the simulation
    context.stage("data.gtfs.cleaned")
    context.config("data_path")
    context.config("input_downsampling")
    simulation_run.configure_simulation_run(context)

    context.config("analysis.pt.tl_processed_counts_path", default = "Lausanne_passenger_counts/tl data 2024/processed")

    # Rebuild the processed TL counts from the raw ones first (analysis.pt.TL_comparison.tl_2024)
    context.config("analysis.pt.tl_rebuild_counts", default = False)
    if context.config("analysis.pt.tl_rebuild_counts"):
        context.stage("analysis.pt.TL_comparison.tl_2024")

    # Add the MBC counts (Morges region, analysis.pt.TL_comparison.mbc_2024) to the TL ones
    context.config("analysis.pt.include_mbc", default = True)
    if context.config("analysis.pt.include_mbc"):
        context.stage("analysis.pt.TL_comparison.mbc_2024")
    context.config("analysis.pt.night_hours",       default = 5)

    context.config("analysis.pt.line_comparison_output_id", default = None)  # the run of output_id by default
    context.config("analysis.pt.tl_line_comparison_lines",  default = [])    # MATSim line names; empty: all the lines of the TL data


def execute(context):
    data_path = context.config("data_path")
    simulation_path = simulation_run.simulation_path(context, context.config("analysis.pt.line_comparison_output_id"))

    lines = context.config("analysis.pt.tl_line_comparison_lines")
    if isinstance(lines, str):
        lines = [line.strip() for line in lines.split(",") if line.strip()]

    mbc_path = context.stage("analysis.pt.TL_comparison.mbc_2024")["path"] if context.config("analysis.pt.include_mbc") else None
    output_dir = run(
        simulation_path, read_tl_table(os.path.join(data_path, context.config("analysis.pt.tl_processed_counts_path")), mbc_path),
        "%s/output" % context.path("data.gtfs.cleaned"),
        input_downsampling = context.config("input_downsampling"), lines = lines,
        night_hours = context.config("analysis.pt.night_hours"),
        output_dir = os.path.join(simulation_path, TL_OUTPUT_FOLDER),
        reference_name = "TL + MBC" if mbc_path else "TL", prefix = "tl", elevation_path = os.path.join(data_path, ELEVATION_PATH),
        label = ("TL + MBC" if mbc_path else "TL") + " 2024",
    )

    return dict(done = True, path = output_dir)


def validate(context):
    # run again when another simulation is read (analysis.simulation_run: latest)
    return simulation_run.validation_token(context, context.config("analysis.pt.line_comparison_output_id"))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# Stop codes of the platforms of a stop (French quays, which have their own ids) merged into one code: register_stops
STOP_ALIASES = {}


def base_code(stop_id):
    """The stop of a platform, a MATSim stop facility or a GTFS stop: its station code (gtfs_utils.stop_code), e.g.
    8592910:0:W, Parent8592910, 8592910.link:123 and the SLOID ch:1:sloid:92910:0:1 -> 8592910."""
    return gtfs_utils.stop_code(stop_id)


def code_of(stop_id):
    code = base_code(stop_id)
    return STOP_ALIASES.get(code, code)


def register_stops(stops):
    """The platforms that are not Swiss stops (no UIC number, e.g. the French quays) with the same name within
    MAX_SNAP_DISTANCE of each other get one code, so the two directions of a line share their stops."""
    STOP_ALIASES.clear()
    by_name = defaultdict(dict)
    for stop_id, info in stops.items():
        code = base_code(stop_id)
        if not code.isdigit() and info["x"] is not None:
            by_name[info["name"]].setdefault(code, (info["x"], info["y"]))

    for platforms in by_name.values():
        kept = []
        for code, (x, y) in sorted(platforms.items()):
            main = next((c for c, (cx, cy) in kept if math.hypot(x - cx, y - cy) <= MAX_SNAP_DISTANCE), None)
            if main is None:
                kept.append((code, (x, y)))
            else:
                STOP_ALIASES[code] = main


def submode_of(line, mode):
    return SUBMODE_OF_LINE.get(line) or SUBMODE_NAMES.get(mode, mode)


def stop_coordinates(gtfs_path, codes):
    with gtfs_utils.open_gtfs_file(gtfs_path, "stops.txt") as f:
        stops = pd.read_csv(f, dtype = {"stop_id": str}, usecols = ["stop_id", "stop_lat", "stop_lon"])

    stops["code"] = stops["stop_id"].map(code_of)
    stops = stops[stops["code"].isin(codes)].groupby("code")[["stop_lat", "stop_lon"]].mean()
    to_lv95 = Transformer.from_crs("EPSG:4326", visualize.NETWORK_CRS, always_xy = True)

    return {code: to_lv95.transform(row.stop_lon, row.stop_lat) for code, row in stops.iterrows()}


def read_tl_table(processed_dir, mbc_path = None):
    """The latest processed TL counts, with the MBC counts of mbc_path (mbc_2024: same columns, line names of the
    simulation) when given."""
    candidates = sorted(
        path for path in glob.glob(os.path.join(processed_dir, "tl2024_agg_workday_*.csv"))
        if re.fullmatch(r"tl2024_agg_workday_\d{8}\.csv", os.path.basename(path))
    )
    if not candidates:
        raise FileNotFoundError(f"No processed TL stats in {processed_dir}: run analysis.pt.TL_comparison.tl_2024 first")

    print(f"TL counts: {candidates[-1]}")
    tl = pd.read_csv(candidates[-1])
    if mbc_path:
        print(f"MBC counts: {mbc_path}")
        tl = pd.concat([tl, pd.read_csv(mbc_path)], ignore_index = True)
    tl["tl_line"]   = tl["line_direction"].str.rsplit("_", n = 1).str[0]
    tl["line"]      = tl["tl_line"].replace(TL_TO_MATSIM_LINE)
    tl["direction"] = tl["line_direction"].str[-1]
    tl["code"]      = tl["gtfs_code"].astype(str).str.split(".").str[0]

    return tl


def choose_line(routes_of_name, tl_codes, tl_xy, xy):
    """Among the transit lines (line_id) of a name, the one that serves most of the TL stops (within 250 m)."""
    scores = {}
    for route in routes_of_name:
        scores.setdefault(route["line_id"], set()).update(code_of(s) for s in route["stop_ids"])

    best = None
    for line_id, stops in scores.items():
        points = [xy[c] for c in stops if c in xy]
        served = sum(
            any(math.hypot(tl_xy[code][0] - p[0], tl_xy[code][1] - p[1]) <= MAX_SNAP_DISTANCE for p in points)
            for code in tl_codes if code in tl_xy
        )
        if best is None or served > best[0]:
            best = (served, line_id)

    return best[1], best[0], len(scores)


def line_order(routes, line_id):
    """Stop codes of the longest route of the transit line."""
    candidates = [route for route in routes if route["line_id"] == line_id]
    order = []
    for stop_id in max(candidates, key = lambda route: len(route["stop_ids"]))["stop_ids"]:
        if not order or order[-1] != code_of(stop_id):
            order.append(code_of(stop_id))

    return order


def prepare_counts(simulation_path, scale, night_hours):
    # pt_passenger_counts.csv of the run, or the same counts rebuilt from its events (as the stop comparisons)
    columns = ["stop_id", "line_id", "line_name", "route_direction", "time_bin", "boardings", "alightings"]
    path = matsim_events.output_file(simulation_path, matsim_events.COUNTS_FILE)
    if path is not None:
        counts = pd.read_csv(path, sep = ";", usecols = columns)
    else:
        counts = matsim_events.read_counts_from_events(simulation_path, gtfs_utils.find_schedule_file(simulation_path))[columns]
    counts["hour"] = counts["time_bin"].str.extract(r"^(\d{1,2})").astype(int)

    if night_hours > 0:
        counts = counts[(counts["hour"] >= night_hours) & (counts["hour"] < 30)].copy()
        counts["hour"] %= 24
    else:
        counts = counts[counts["hour"] < 24]

    counts["code"] = counts["stop_id"].map(code_of)
    counts[["boardings", "alightings"]] *= scale

    return counts


def read_matsim(counts, line, line_id, order, names):
    """{orientation: DataFrame(code, hour, boardings, alightings)} of the transit line; orientation is fwd when the route
    runs in the order of the longest route of the line, rev otherwise."""
    index = {names[code]: k for k, code in enumerate(order)}
    frame = counts[counts["line_id"] == line_id].copy()

    def orientation(direction):
        origin, _, destination = str(direction).partition("->")
        if origin in index and destination in index:
            return "fwd" if index[origin] < index[destination] else "rev"
        return None

    frame["orientation"] = frame["route_direction"].map(orientation)
    dropped = frame["orientation"].isna().sum()
    if dropped:
        print(f"  {line}: {dropped} count rows of routes with an unknown direction left out")

    return {
        name: group.groupby(["code", "hour"])[["boardings", "alightings"]].sum().reset_index()
        for name, group in frame.dropna(subset = ["orientation"]).groupby("orientation")
    }


def _cumulative_flow(table, order):
    """Passengers on board after each stop of the order (daily): the boardings minus the alightings so far."""
    daily = table.groupby("code")[["boardings", "alightings"]].sum()
    flow, total = [], 0.0
    for code in order[:-1]:
        if code in daily.index:
            total += daily.loc[code, "boardings"] - daily.loc[code, "alightings"]
        flow.append(total)

    return np.array(flow)


def _hourly_flow(table, order):
    """Passengers on board after each stop of the order for each hour (array stops - 1 x 24): the boardings minus the
    alightings of that hour so far. The passengers that board in an hour and alight in the next one are not followed,
    so this is an approximation of the flow of the hour, computed the same way for both sources."""
    hours = np.arange(24)
    per_hour = {code: group.set_index("hour")[["boardings", "alightings"]].reindex(hours, fill_value = 0.0)
                for code, group in table.groupby("code")}
    flow, total = [], np.zeros(24)
    for code in order[:-1]:
        if code in per_hour:
            total = total + per_hour[code]["boardings"].to_numpy() - per_hour[code]["alightings"].to_numpy()
        flow.append(np.clip(total, 0, None))

    return np.array(flow)


def read_tl(tl_line, line, order, xy, tl_xy):
    """{orientation: DataFrame(code, hour, boardings, alightings)}; the TL stops are moved to the closest stop of the line
    (within 250 m) and the orientation is the one that gives a consistent flow (never negative, back to 0)."""
    frame = tl_line

    mapping = {}
    for code in set(frame["code"]):
        if code in order:
            mapping[code] = code
        elif code in tl_xy:
            distances = [(math.hypot(tl_xy[code][0] - xy[c][0], tl_xy[code][1] - xy[c][1]), c) for c in order if c in xy]
            if distances and min(distances)[0] <= MAX_SNAP_DISTANCE:
                mapping[code] = min(distances)[1]

    unmatched = sorted(set(frame["code"]) - set(mapping))
    if unmatched:
        print(f"  {line}: counted stops without a stop of the line within {MAX_SNAP_DISTANCE:.0f} m, left out: {unmatched}")

    frame = frame.assign(code = frame["code"].map(mapping)).dropna(subset = ["code"])
    result = {}

    for direction, group in frame.groupby("direction"):
        table = (group.groupby(["code", "hour"])[["boardings_raw_mean", "alightings_raw_mean"]].sum()
                 .rename(columns = {"boardings_raw_mean": "boardings", "alightings_raw_mean": "alightings"}).reset_index())

        best = None
        for orientation, stops_order in (("fwd", order), ("rev", order[::-1])):
            flow  = _cumulative_flow(table, stops_order)
            score = abs(flow[-1]) + abs(min(flow.min(), 0))
            if best is None or score < best[0]:
                best = (score, orientation)

        if best[1] in result:  # two TL directions on the same side: add them up
            table = pd.concat([result[best[1]], table]).groupby(["code", "hour"], as_index = False)[["boardings", "alightings"]].sum()
        result[best[1]] = table

    return result


def _hours_by_stop(table):
    """{code: [boardings per hour, alightings per hour]}, rounded to keep the page small."""
    def clean(values):
        return [int(v) if float(v).is_integer() else round(float(v), 1) for v in values]

    result = {}
    for code, group in table.groupby("code"):
        boardings, alightings = np.zeros(24), np.zeros(24)
        boardings[group["hour"].to_numpy()]  = group["boardings"].to_numpy()
        alightings[group["hour"].to_numpy()] = group["alightings"].to_numpy()
        result[code] = [clean(boardings), clean(alightings)]

    return result


# ---------------------------------------------------------------------------

def run(simulation_path, reference, gtfs_path, input_downsampling = 1.0, lines = (), night_hours = 5, output_dir = None,
        reference_name = "TL", prefix = "tl", elevation_path = None, dashboard_dir = None, variant = None, label = None):
    """Map comparing the passengers of the lines in MATSim and in the counts of an operator.
    reference: the counts of the operator (read_tl_table, or read_tpg_table of analysis.pt.TPG_comparison.line_comparison),
    columns line (MATSim line name), direction, code (stop code), hour, boardings_raw_mean and alightings_raw_mean.
    The connections between consecutive stops are drawn as straight lines.
    Writes <prefix>_line_stops_and_flows.csv, <prefix>_line_hourly_flows.csv, the asymmetry tables of the same lines
    (line_asymmetry) and the lines and asymmetries tabs of the dashboard (analysis.pt.dashboard: <prefix>_dashboard.html);
    elevation_path: the elevation cache of the pipeline (osm/elevations.csv), for the uphill / downhill connections.
    The part of the dashboard goes to dashboard_dir (output_dir by default), as the variant of the page (the year of the
    counts when it has several) named label (e.g. "TPG 2025")."""
    schedule_path = visualize._find_output_file(simulation_path, "output_transitSchedule.xml.gz")
    output_dir    = output_dir or os.path.join(simulation_path, f"pt_line_comparison_{prefix}")
    os.makedirs(output_dir, exist_ok = True)
    scale = 1.0 / input_downsampling

    stops, routes = visualize.load_transit_schedule(schedule_path)
    register_stops(stops)

    names, coordinates = {}, defaultdict(list)
    for stop_id, info in stops.items():
        names.setdefault(code_of(stop_id), info["name"])
        if info["x"] is not None:
            coordinates[code_of(stop_id)].append((info["x"], info["y"]))
    xy = {code: tuple(np.mean(points, axis = 0)) for code, points in coordinates.items()}

    routes_by_name = defaultdict(list)
    for route in routes:
        routes_by_name[route["line_name"]].append(route)

    tl = reference
    tl_xy = stop_coordinates(gtfs_path, set(tl["code"]))

    wanted = list(lines) if lines else sorted(set(tl["line"]))
    print("Reading the MATSim passenger counts ...")
    counts = prepare_counts(simulation_path, scale, night_hours)

    to_wgs = Transformer.from_crs(visualize.NETWORK_CRS, "EPSG:4326", always_xy = True)
    data, tables, hourly_rows, asymmetry, totals = {}, [], [], {}, {}

    for line in wanted:
        tl_line = tl[tl["line"] == line]
        if line not in routes_by_name or tl_line.empty:
            print(f"Line {line}: {'not in the transit schedule' if line not in routes_by_name else 'not in the ' + reference_name + ' data'}, skipped")
            continue

        line_id, served, candidates = choose_line(routes_by_name[line], set(tl_line["code"]), tl_xy, xy)
        if candidates > 1:
            print(f"Line {line}: {candidates} transit lines with this name, {line_id} serves {served} of the {tl_line['code'].nunique()} {reference_name} stops")
        if served == 0:
            print(f"Line {line}: no transit line serves a {reference_name} stop, skipped")
            continue

        order = line_order(routes, line_id)
        matsim = read_matsim(counts, line, line_id, order, names)
        tl_data = read_tl(tl_line, line, order, xy, tl_xy)
        simulated = pd.concat(matsim.values(), ignore_index = True) if matsim else pd.DataFrame(
            columns = ["code", "hour", "boardings", "alightings"])
        tl_data = {direction: filter_to_simulated_flow(table, simulated, ["code"])
                   for direction, table in tl_data.items()}
        compared_codes = {code for table in tl_data.values() for code in table["code"]}
        order = [code for code in order if code in compared_codes]
        if len(order) < 2:
            print(f"Line {line}: fewer than two compared stops with simulated movements, skipped")
            continue
        matsim = {direction: table[table["code"].isin(compared_codes)].copy()
                  for direction, table in matsim.items()}
        mode = next(route["mode"] for route in routes_by_name[line] if route["line_id"] == line_id)
        titles = {"fwd": f"{names[order[0]]} → {names[order[-1]]}", "rev": f"{names[order[-1]]} → {names[order[0]]}"}

        sources = {"matsim": matsim, "tl": tl_data}
        daily_flows, hourly_flows = {name: {} for name in sources}, {name: {} for name in sources}
        for orientation in ("fwd", "rev"):
            stops_order = order if orientation == "fwd" else order[::-1]
            flows = {name: (_cumulative_flow(source[orientation], stops_order) if orientation in source else np.full(len(order) - 1, np.nan))
                     for name, source in (("matsim", matsim), ("tl", tl_data))}

            for k, code in enumerate(stops_order):
                row = dict(line = line, line_id = line_id, direction = titles[orientation], stop = names[code], stop_code = code, position = k)
                for name, source in (("matsim", matsim), ("tl", tl_data)):
                    table = source.get(orientation)
                    daily = table[table["code"] == code][["boardings", "alightings"]].sum() if table is not None else None
                    column = name if name == "matsim" else prefix  # columns of the reference: <measure>_<prefix>
                    row[f"boardings_{column}"]    = np.nan if daily is None else daily["boardings"]
                    row[f"alightings_{column}"]   = np.nan if daily is None else daily["alightings"]
                    row[f"flow_to_next_{column}"] = flows[name][k] if k < len(order) - 1 else np.nan
                tables.append(row)

            for name, source in (("matsim", matsim), ("tl", tl_data)):
                if orientation not in source:
                    continue
                flow = _hourly_flow(source[orientation], stops_order)
                daily_flows[name][orientation], hourly_flows[name][orientation] = flows[name], flow
                for k, (a, b) in enumerate(zip(stops_order[:-1], stops_order[1:])):
                    hourly_rows += [dict(line = line, direction = titles[orientation], from_stop = names[a], to_stop = names[b],
                                         source = name if name == "matsim" else prefix, hour = h, passengers = flow[k][h]) for h in range(24)]

        totals[line] = {name: float(sum(t["boardings"].sum() for t in source.values())) for name, source in (("matsim", matsim), ("tl", tl_data))}
        data[line] = {
            "submode": submode_of(line, mode), "line_id": line_id, "titles": titles, "order": order,
            "stops": {code: [names[code], *reversed(to_wgs.transform(*xy[code]))] for code in order if code in xy},
            "matsim": {o: _hours_by_stop(t) for o, t in matsim.items()},
            "ref": {o: _hours_by_stop(t) for o, t in tl_data.items()},
        }
        asymmetry[line] = {
            **{k: data[line][k] for k in ("submode", "line_id", "titles", "order", "stops")},
            "src": {("ref" if name == "tl" else name): line_asymmetry.source_data(
                daily_flows[name], hourly_flows[name],
                {o: t.groupby("hour")["boardings"].sum().reindex(range(24), fill_value = 0.0).to_numpy() for o, t in source.items()},
                _hours_by_stop(pd.concat(source.values()).groupby(["code", "hour"], as_index = False)[["boardings", "alightings"]].sum())
                if source else {},
            ) for name, source in sources.items()},
        }

    table = pd.DataFrame(tables)
    for measure in ("boardings", "alightings"):
        table[f"{measure}_ratio"] = table[f"{measure}_matsim"] / table[f"{measure}_{prefix}"]
    table["flow_ratio"] = table["flow_to_next_matsim"] / table[f"flow_to_next_{prefix}"]
    table.to_csv(os.path.join(output_dir, f"{prefix}_line_stops_and_flows.csv"), index = False)
    pd.DataFrame(hourly_rows).to_csv(os.path.join(output_dir, f"{prefix}_line_hourly_flows.csv"), index = False)

    # who travels on the lines: the attributes of the simulated passengers, on the whole line and on each connection
    profiles = passenger_profiles.build(simulation_path, routes, {d["line_id"] for d in data.values()}, code_of)
    if profiles is not None:
        for d in data.values():
            d["profile"] = profiles["lines"].get(d["line_id"])
        profiles = {k: v for k, v in profiles.items() if k != "lines"}

    # asymmetries between the directions and between the morning and the evening
    elevations = line_asymmetry.stop_elevations(elevation_path, {c: xy[c] for d in asymmetry.values() for c in d["order"] if c in xy})
    for line, d in asymmetry.items():
        d["z"] = {c: elevations[c] for c in d["order"] if c in elevations}
        d["grade"] = line_asymmetry.segment_grades(d["order"], xy, elevations) if elevations else None
    metrics = line_asymmetry.write_tables(output_dir, prefix, asymmetry)
    for line, d in data.items():
        d.update(z = asymmetry[line]["z"], grade = asymmetry[line]["grade"], metrics = metrics[line])

    dashboard.write_part(dashboard_dir or output_dir, prefix, "lines", {
        "lines": data, "profiles": profiles, "minGrade": line_asymmetry.MIN_GRADE,
        "periods": line_asymmetry.PERIOD_NAMES, "hours": line_asymmetry.PERIODS,
    }, reference_name, simulation_path, variant, label or reference_name)

    summary = pd.DataFrame(totals).T
    summary["ratio"] = summary["matsim"] / summary["tl"]
    print(summary.rename(columns = {"tl": reference_name}).round(2).to_string())
    print(f"{len(data)} lines compared")

    return output_dir




def main(argv = None):
    parser = argparse.ArgumentParser(description = "Map comparing the MATSim and TL passengers of the lines")
    parser.add_argument("--simulation-path", required = True, help = "MATSim output folder (pt_passenger_counts.csv.gz and transit schedule)")
    parser.add_argument("--tl-processed", required = True, help = "Folder with tl2024_agg_workday_<date>.csv")
    parser.add_argument("--mbc-counts", default = None, help = "mbc2024_agg_workday.csv of analysis.pt.TL_comparison.mbc_2024, added to the TL counts")
    parser.add_argument("--gtfs", required = True, help = "GTFS of the simulated schedule: output folder of data.gtfs.cleaned (or a zip)")
    parser.add_argument("--input-downsampling", type = float, required = True)
    parser.add_argument("--lines", nargs = "*", default = [], help = "MATSim line names (default: all the lines of the TL data)")
    parser.add_argument("--night-hours", type = int, default = 5)
    parser.add_argument("--output-dir", default = None)
    parser.add_argument("--elevations", default = None, help = "Elevation cache of the pipeline (<data_path>/osm/elevations.csv)")
    args = parser.parse_args(argv)

    run(args.simulation_path, read_tl_table(args.tl_processed, args.mbc_counts), args.gtfs, args.input_downsampling, args.lines,
        args.night_hours, args.output_dir, reference_name = "TL + MBC" if args.mbc_counts else "TL", elevation_path = args.elevations)


if __name__ == "__main__":
    main()
