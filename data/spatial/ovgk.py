"""Compute ARE-style public-transport quality classes from the scenario GTFS."""
import json
import logging
from pathlib import Path
import zipfile

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from joblib import Parallel, delayed

logger = logging.getLogger("synpp")

RAIL_TYPES = {2, 12, *range(100, 118), 300}
TRAM_BUS_TYPES = {0, 1, 3, 4, 11, *range(200, 210), *range(400, 406),
                  *range(700, 718), 800, *range(900, 907), 1000, 1200}
CABLE_TYPES = {5, 6, 7, *range(1300, 1308), *range(1400, 1403)}
COUNTING_WINDOW_START_MIN = 360
COUNTING_WINDOW_END_MIN = 1200
KURSINTERVALL_WINDOW_MIN = 840
CAT_RANK = {"I": 0, "II": 1, "III": 2, "IV": 3, "V": 4, "X": 5}
RAIL_BYPASS_MAX_DETOUR = 1.5
# Full buffers are unioned by class, then better classes are subtracted. This
# produces continuous 300/500/750/1000 m bands without one-metre gaps.
CATCHMENTS = {
    "I": {"A": 500, "B": 750, "C": 1000},
    "II": {"A": 300, "B": 500, "C": 750, "D": 1000},
    "III": {"B": 300, "C": 500, "D": 750},
    "IV": {"C": 300, "D": 500},
    "V": {"D": 300},
}


def configure(context):
    context.config("data_path")
    context.config("threads", volatile=True)
    context.config("compute_ovgk_from_gtfs", default=True)
    if context.config("compute_ovgk_from_gtfs"):
        context.stage("data.gtfs.cleaned")


def execute(context):

    # Retain the optional legacy file input; the default calculation uses GTFS.

    if not context.config("compute_ovgk_from_gtfs"):
        path = Path(context.config("data_path")) / "spatial/ov_guteklasse/OeV_Gueteklassen_ARE.gpkg"
        areas = gpd.read_file(path, layer="OeV_Gueteklassen_ARE").to_crs(2056)
        return areas[["KLASSE", "geometry"]].rename(columns={"KLASSE": "ovgk"})

    # Select a representative weekday from the feed and compute station frequencies.

    gtfs_path = Path(context.path("data.gtfs.cleaned")) / "output"
    stops = compute_stop_category(gtfs_path)

    # Export the computed classes and the station-level audit, preserving the stage contract.

    areas = compute_ovgk_areas(stops).rename(columns={"ovgk_class": "ovgk"})
    areas.to_file(Path(context.path()) / "rings.gpkg", driver="GPKG")
    stops.to_csv(Path(context.path()) / "stops.csv", index=False)
    (Path(context.path()) / "metadata.json").write_text(json.dumps(stops.attrs, indent=2))
    return areas


def read_gtfs(gtfs_path):
    """Read only calculation inputs; IDs remain strings, including leading zeros."""
    def read_files(open_fn, names):
        for required in ["stops.txt", "routes.txt", "trips.txt", "stop_times.txt"]:
            if required not in names:
                raise ValueError(f"GTFS is missing {required}")
        def read(name, columns, ids=()):
            if name not in names:
                return None
            with open_fn(name) as stream:
                return pd.read_csv(stream, usecols=lambda c: c in columns,
                                   dtype={c: str for c in ids}, low_memory=False)
        return (
            read("stops.txt", ["stop_id", "stop_name", "stop_lat", "stop_lon", "parent_station"], ["stop_id", "parent_station"]),
            read("routes.txt", ["route_id", "agency_id", "route_short_name", "route_type"], ["route_id", "agency_id"]),
            read("trips.txt", ["trip_id", "route_id", "service_id", "direction_id"], ["trip_id", "route_id", "service_id", "direction_id"]),
            read("stop_times.txt", ["trip_id", "stop_id", "stop_sequence", "departure_time", "pickup_type"], ["trip_id", "stop_id"]),
            read("calendar.txt", ["service_id", "start_date", "end_date", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"], ["service_id"]),
            read("calendar_dates.txt", ["service_id", "date", "exception_type"], ["service_id"]),
            read("frequencies.txt", ["trip_id", "start_time", "end_time", "headway_secs", "exact_times"], ["trip_id"]),
        )
    path = Path(gtfs_path)
    if path.is_dir():
        return read_files(lambda name: (path / name).open("rb"), {p.name for p in path.iterdir()})
    with zipfile.ZipFile(path) as archive:
        return read_files(archive.open, set(archive.namelist()))


def service_ids_for_date(calendar, calendar_dates, target_date=None):
    """Apply weekday flags, inclusive validity dates, and GTFS additions/removals."""
    if target_date is None:
        raise ValueError("OVGK needs a concrete reference date")
    day = pd.Timestamp(str(target_date))
    number = int(day.strftime("%Y%m%d"))
    active = set()
    if calendar is not None:
        weekday = day.day_name().lower()
        valid = (pd.to_numeric(calendar[weekday]).eq(1)
                 & pd.to_numeric(calendar.start_date).le(number)
                 & pd.to_numeric(calendar.end_date).ge(number))
        active.update(calendar.loc[valid, "service_id"].astype(str))
    if calendar_dates is not None:
        exceptions = calendar_dates.loc[pd.to_numeric(calendar_dates.date).eq(number)]
        kind = pd.to_numeric(exceptions.exception_type)
        active.update(exceptions.loc[kind.eq(1), "service_id"].astype(str))
        active.difference_update(exceptions.loc[kind.eq(2), "service_id"].astype(str))
    return sorted(active)


def select_representative_day(calendar, calendar_dates, service_departures):
    """Choose the active weekday closest to the 75th percentile of 06–20 departures.

    Aggregate calendar ranges with difference arrays, rather than scanning all
    services for every date. Calendar exceptions adjust only their affected day.
    Ties select the earliest date. Weekdays without service are not candidates.
    """
    weights = service_departures.loc[service_departures.gt(0)]
    base = calendar.loc[calendar.service_id.isin(weights.index)].copy() if calendar is not None else pd.DataFrame()
    exceptions = calendar_dates.loc[calendar_dates.service_id.isin(weights.index)].copy() if calendar_dates is not None else pd.DataFrame()
    bounds = []
    if not base.empty:
        for column in ("start_date", "end_date"):
            base[column] = pd.to_datetime(base[column].astype(str), format="%Y%m%d")
            bounds.extend([base[column].min(), base[column].max()])
    if not exceptions.empty:
        exceptions["date"] = pd.to_datetime(exceptions.date.astype(str), format="%Y%m%d")
        bounds.extend([exceptions.date.min(), exceptions.date.max()])
    if not bounds:
        raise ValueError("No active weekday departures in the GTFS calendar")
    days = pd.date_range(min(bounds), max(bounds), freq="B")
    totals = pd.Series(0., index=days)
    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday"]
    if not base.empty:
        base["weight"] = base.service_id.map(weights)
        for weekday, name in enumerate(weekdays):
            dates = days[days.dayofweek == weekday]
            rows = base.loc[pd.to_numeric(base[name]).eq(1)]
            delta = np.zeros(len(dates) + 1)
            starts = dates.searchsorted(rows.start_date, side="left")
            ends = dates.searchsorted(rows.end_date, side="right")
            np.add.at(delta, starts, rows.weight.to_numpy())
            np.add.at(delta, ends, -rows.weight.to_numpy())
            totals.loc[dates] = delta.cumsum()[:-1]
    if not exceptions.empty:
        exceptions = exceptions.loc[exceptions.date.dt.dayofweek.lt(5)].copy()
        if base.empty:
            was_active = np.zeros(len(exceptions), dtype=bool)
        else:
            regular = base.set_index("service_id").reindex(exceptions.service_id)
            flags = regular[weekdays].fillna(0).to_numpy(dtype=int)
            was_active = ((regular.start_date.to_numpy() <= exceptions.date.to_numpy())
                          & (regular.end_date.to_numpy() >= exceptions.date.to_numpy())
                          & (flags[np.arange(len(flags)), exceptions.date.dt.dayofweek] == 1))
        now_active = pd.to_numeric(exceptions.exception_type).eq(1).to_numpy()
        adjustment = (now_active.astype(int) - was_active.astype(int)) * exceptions.service_id.map(weights).to_numpy()
        changes = pd.Series(adjustment, index=exceptions.date).groupby(level=0).sum()
        totals = totals.add(changes, fill_value=0.)
    active = totals.loc[totals.gt(0)]
    if active.empty:
        raise ValueError("No active weekday departures in the GTFS calendar")
    target = active.quantile(0.75)
    selected = (active - target).abs().idxmin()
    logger.info("OVGK representative weekday %s: %.1f departures (weekday 75th percentile %.1f, %d active weekdays)",
                selected.date(), active.loc[selected], target, len(active))
    return selected


def service_departure_counts(trips, stop_times, frequencies):
    """Scan stop times once; reuse each service's departure total for all dates."""
    calls = stop_times[["trip_id", "stop_sequence", "departure_time"]].copy()
    # GTFS repeats clock times extensively: parse distinct values only.
    times = pd.Series(calls.departure_time.unique())
    calls["dep_min"] = calls.departure_time.map(pd.Series(parse_time_to_min(times).to_numpy(), index=times))
    sequence = calls.groupby("trip_id").stop_sequence
    first = calls.loc[calls.stop_sequence.eq(sequence.transform("min"))].set_index("trip_id").dep_min
    calls["first_dep_min"] = calls.trip_id.map(first)
    pickup = pd.to_numeric(stop_times.get("pickup_type", pd.Series(0, index=stop_times.index))).fillna(0)
    usable = calls.stop_sequence.lt(sequence.transform("max")) & pickup.ne(1)
    calls = calls.loc[usable].copy()
    calls["departures"] = departure_weights(calls, frequencies)
    counts = calls.groupby("trip_id").departures.sum()
    return trips.assign(departures=trips.trip_id.map(counts).fillna(0)).groupby("service_id").departures.sum()


def station_mapping(stops):
    """Resolve platforms/boarding areas to one root station, without altering GTFS."""
    if stops.stop_id.duplicated().any():
        raise ValueError("Duplicate GTFS stop_id values")
    parents = stops.set_index("stop_id").get("parent_station", pd.Series(dtype=str)).fillna("").to_dict()
    roots = {}
    for stop in stops.stop_id:
        chain, current = [], stop
        seen = set()
        while current not in roots:
            if current in seen:
                raise ValueError(f"Cycle in GTFS parent_station at {current}")
            seen.add(current)
            chain.append(current)
            parent = str(parents.get(current, "")).strip()
            if not parent:
                break
            current = parent
        root = roots.get(current, current)
        roots.update(dict.fromkeys(chain, root))
    return pd.Series({stop: roots[stop] for stop in stops.stop_id})


def station_centres(stops, mapping, station_ids):
    """Prefer root-station coordinates; use one child centroid if the root is absent."""
    members = stops.assign(station_id=stops.stop_id.map(mapping)).copy()
    coordinates = members[["stop_lat", "stop_lon"]].apply(pd.to_numeric, errors="coerce")
    valid = (np.isfinite(coordinates).all(axis=1) & coordinates.stop_lat.between(-90, 90)
             & coordinates.stop_lon.between(-180, 180))
    members[["stop_lat", "stop_lon"]] = coordinates
    members = members.loc[valid]
    fallback = members.groupby("station_id").agg(stop_lat=("stop_lat", "mean"),
                                                stop_lon=("stop_lon", "mean"), stop_name=("stop_name", "first"))
    fallback["centre_source"] = "child_centroid"
    roots = members.loc[members.stop_id.eq(members.station_id)].set_index("station_id")
    centres = roots[["stop_lat", "stop_lon", "stop_name"]].copy()
    centres["centre_source"] = "station"
    centres = centres.combine_first(fallback).reindex(station_ids)
    if centres[["stop_lat", "stop_lon"]].isna().any(axis=None):
        raise ValueError("An active GTFS station has no valid centre coordinates")
    centres["stop_id"] = centres.index
    return centres.reset_index()


def classify_routes(routes):
    result = routes.copy()
    mode = pd.to_numeric(result.route_type, errors="raise")
    result["mode_group"] = "UNCLASSIFIED"
    for group, types in [("A", RAIL_TYPES), ("B", TRAM_BUS_TYPES), ("C", CABLE_TYPES)]:
        result.loc[mode.isin(types), "mode_group"] = group
    label = result.get("route_short_name", pd.Series(index=result.index, dtype=str)).astype("string").fillna("").str.strip()
    label = label.where(label.ne(""), result.route_id)
    agency = result.get("agency_id", pd.Series("", index=result.index)).fillna("")
    result["route_key"] = agency.astype(str) + ":" + label
    unknown = result.loc[result.mode_group.eq("UNCLASSIFIED"), "route_type"].unique()
    if len(unknown):
        logger.warning("OVGK: ignoring unsupported route types %s", sorted(unknown))
    return result[["route_id", "route_key", "mode_group"]]


def parse_time_to_min(values):
    parts = values.astype("string").str.split(":", expand=True).reindex(columns=range(3))
    return pd.to_numeric(parts[0], errors="coerce") * 60 + pd.to_numeric(parts[1], errors="coerce") + pd.to_numeric(parts[2], errors="coerce") / 60


def interval_and_mode_to_stopcat(stop_cat_mode, interval_min):
    if pd.isna(interval_min) or interval_min > 60:
        return None
    for upper, a1, a2, b in [(5, "I", "I", "II"), (10, "I", "II", "III"),
                              (20, "II", "III", "IV"), (40, "III", "IV", "V"),
                              (np.inf, "IV", "V", "V")]:
        if interval_min < upper:
            return {"A1": a1, "A2": a2, "B": b}[stop_cat_mode]


def departure_weights(calls, frequencies):
    """Count scheduled calls or expected headway-based departures in [06:00,20:00)."""
    times = calls.dep_min.to_numpy()
    weights = ((times >= COUNTING_WINDOW_START_MIN) & (times < COUNTING_WINDOW_END_MIN)).astype(float)
    if frequencies is None or frequencies.empty:
        return weights
    frequency_trips = frequencies.trip_id.unique()
    selected = calls.trip_id.isin(frequency_trips)
    weights[selected] = 0.
    templates = calls.loc[selected, ["trip_id", "dep_min", "first_dep_min"]].copy()
    templates["row"] = np.flatnonzero(selected)
    expanded = templates.merge(frequencies, on="trip_id", how="inner")
    headway = pd.to_numeric(expanded.headway_secs).to_numpy()
    start = np.rint(parse_time_to_min(expanded.start_time).to_numpy() * 60)
    end = np.rint(parse_time_to_min(expanded.end_time).to_numpy() * 60)
    if not np.isfinite(headway).all() or (headway <= 0).any() or not np.isfinite(start + end).all() or (end <= start).any():
        raise ValueError("Invalid GTFS frequency period or headway")
    offset = np.rint((expanded.dep_min - expanded.first_dep_min).to_numpy() * 60)
    if not np.isfinite(offset).all():
        raise ValueError("Frequency trips require valid template departure times")
    lower = np.maximum(start, COUNTING_WINDOW_START_MIN * 60 - offset)
    upper = np.minimum(end, COUNTING_WINDOW_END_MIN * 60 - offset)
    count = np.maximum(upper - lower, 0.) / headway
    exact = pd.to_numeric(expanded.get("exact_times", pd.Series(0, index=expanded.index))).fillna(0).eq(1).to_numpy()
    count[exact] = np.maximum(np.ceil((upper[exact] - start[exact]) / headway[exact])
                              - np.ceil((lower[exact] - start[exact]) / headway[exact]), 0.)
    np.add.at(weights, expanded.row.to_numpy(), count)
    return weights


def estimate_group_departures(st_timed, group_label):
    """Correct direction counts per station and line before summing the mode group."""
    group = st_timed.loc[st_timed.mode_group.eq(group_label)]
    if group.empty:
        return pd.DataFrame(columns=["station_id", "departures"])
    lines = group.groupby(["station_id", "route_key"])
    directions = lines.direction_id.nunique().clip(lower=1, upper=2)
    counts = lines.departures.sum() / directions
    return counts.groupby(level="station_id").sum().rename("departures").reset_index()


def rail_junctions(calls, stops, mapping):
    """Infer branching rail corridors, instead of counting parallel service names.

    GTFS contains stopping patterns rather than tracks. Add shorter station
    connections first and omit express bypasses already connected by a local
    path within 1.5 times their straight-line length. Degree >= 3 then denotes
    a junction. This inference cannot resolve every parallel/curving railway.
    """
    rail = calls.loc[calls.mode_group.eq("A"), ["trip_id", "stop_sequence", "station_id"]]
    if rail.empty:
        return pd.Series(dtype=bool)
    rail = rail.sort_values(["trip_id", "stop_sequence"])
    following = rail.groupby("trip_id").station_id.shift(-1)
    pairs = pd.DataFrame({"a": rail.station_id, "b": following}).dropna()
    pairs = pairs.loc[pairs.a.ne(pairs.b)]
    centres = station_centres(stops, mapping, pd.Index(sorted(rail.station_id.unique()), name="station_id"))
    points = gpd.GeoSeries(gpd.points_from_xy(centres.stop_lon, centres.stop_lat), crs=4326).to_crs(2056)
    xy = np.column_stack([points.x, points.y])
    # Coincident identifiers must not manufacture an extra rail direction.
    _, groups = np.unique(np.round(xy, 0), axis=0, return_inverse=True)
    canonical = centres.assign(group=groups).groupby("group").station_id.min()
    aliases = pd.Series(canonical.loc[groups].to_numpy(), index=centres.station_id)
    positions = pd.DataFrame(xy, index=centres.station_id, columns=["x", "y"])
    pairs = pairs.apply(lambda column: column.map(aliases))
    pairs = pd.DataFrame(np.sort(pairs.to_numpy(), axis=1), columns=["a", "b"]).drop_duplicates()
    pairs = pairs.loc[pairs.a.ne(pairs.b)].copy()
    pairs["length"] = np.hypot(positions.loc[pairs.a, "x"].to_numpy() - positions.loc[pairs.b, "x"].to_numpy(),
                                positions.loc[pairs.a, "y"].to_numpy() - positions.loc[pairs.b, "y"].to_numpy())
    graph = nx.Graph()
    graph.add_nodes_from(aliases.unique())
    for edge in pairs.sort_values(["length", "a", "b"]).itertuples(index=False):
        reachable = nx.single_source_dijkstra_path_length(graph, edge.a, cutoff=edge.length * RAIL_BYPASS_MAX_DETOUR)
        if edge.b not in reachable:
            graph.add_edge(edge.a, edge.b, weight=edge.length)
    return aliases.map(dict(graph.degree())).ge(3)


def compute_stop_category(gtfs_path, date=None):
    stops, routes, trips, stop_times, calendar, calendar_dates, frequencies = read_gtfs(gtfs_path)
    trips = trips.merge(classify_routes(routes), on="route_id", validate="many_to_one")
    trips = trips.loc[trips.mode_group.ne("UNCLASSIFIED")]
    day = (select_representative_day(calendar, calendar_dates,
                                   service_departure_counts(trips, stop_times, frequencies))
           if date is None else pd.Timestamp(str(date)))
    services = service_ids_for_date(calendar, calendar_dates, day)
    trips = trips.loc[trips.service_id.isin(services)]
    if trips.empty:
        raise ValueError(f"No active GTFS trips on OVGK reference date {day.date()}; check the timetable and date")
    logger.info("OVGK reference day %s: %d active service IDs, %d trips", day.date(), len(services), len(trips))
    mapping = station_mapping(stops)
    calls = stop_times.merge(trips, on="trip_id", how="inner", validate="many_to_one")
    del stop_times
    calls["station_id"] = calls.stop_id.map(mapping)
    if calls.station_id.isna().any():
        raise ValueError("Active stop_times reference an unknown GTFS stop_id")
    calls["dep_min"] = parse_time_to_min(calls.departure_time)
    junctions = rail_junctions(calls, stops, mapping)
    sequences = calls.groupby("trip_id").stop_sequence
    first = calls.loc[calls.stop_sequence.eq(sequences.transform("min"))].set_index("trip_id")
    last_sequence = sequences.transform("max")
    last = calls.loc[calls.stop_sequence.eq(last_sequence)].set_index("trip_id")
    calls["first_dep_min"] = calls.trip_id.map(first.dep_min)
    # direction_id is optional. Ordered trip endpoints distinguish reverse trips
    # when absent; a one-way/circular route with one orientation is not halved.
    inferred = calls.trip_id.map(first.station_id) + ">" + calls.trip_id.map(last.station_id)
    calls["direction_id"] = calls.get("direction_id", inferred).fillna(inferred)
    pickup = pd.to_numeric(calls.get("pickup_type", pd.Series(0, index=calls.index))).fillna(0)
    usable = calls.stop_sequence.lt(last_sequence) & pickup.ne(1) & calls.mode_group.ne("UNCLASSIFIED")
    calls = calls.loc[usable].drop_duplicates(["trip_id", "station_id", "departure_time"]).copy()
    calls["departures"] = departure_weights(calls, frequencies)
    calls = calls.loc[calls.departures.gt(0)]
    stations = pd.Index(sorted(calls.station_id.unique()), name="station_id")
    result = station_centres(stops, mapping, stations)
    for group, name in [("A", "A_Intervall"), ("B", "B_Intervall")]:
        count = estimate_group_departures(calls, group).set_index("station_id").departures
        result["departures_" + group.lower()] = result.station_id.map(count)
        result[name] = KURSINTERVALL_WINDOW_MIN / result["departures_" + group.lower()]
    lines = calls.loc[calls.mode_group.eq("A")].groupby("station_id").route_key.nunique()
    result["num_rail_lines"] = result.station_id.map(lines).fillna(0).astype(int)
    result["Bahnknoten"] = result.station_id.map(junctions).fillna(False).astype(int)
    for group, name in [("A", "Bahnlinie_Anz"), ("B", "TramBus_Anz")]:
        total = calls.loc[calls.mode_group.eq(group)].groupby("station_id").departures.sum()
        result[name] = result.station_id.map(total).fillna(0)
    result["Seilbahn_Anz"] = result.station_id.isin(calls.loc[calls.mode_group.eq("C"), "station_id"]).astype(int)
    def category(row):
        options = [interval_and_mode_to_stopcat("A1" if row.Bahnknoten else "A2", row.A_Intervall),
                   interval_and_mode_to_stopcat("B", row.B_Intervall), "V" if row.Seilbahn_Anz else None]
        return min((c for c in options if c is not None), key=CAT_RANK.get, default=None)
    result["stop_cat"] = result.apply(category, axis=1)
    result["Hst_Kat"] = result.stop_cat
    result.attrs = {"reference_date": str(day.date()),
                    "date_selection": "representative_weekday_p75" if date is None else "explicit_diagnostic_date", "active_service_ids": len(services),
                    "active_trips": len(trips), "station_centres": len(result),
                    "direction_rule": "Count per station/line; halve two-way lines, retain one-way/terminal departures.",
                    "rail_junction_rule": "GTFS station graph: at least three corridors after express bypass removal.",
                    "rail_bypass_max_detour": RAIL_BYPASS_MAX_DETOUR,
                    "methodology": "ARE 2022, GTFS calculation; no official accessibility polygons used."}
    return result


def compute_ovgk_areas(stops):
    points = gpd.GeoSeries(gpd.points_from_xy(stops.stop_lon, stops.stop_lat), index=stops.index, crs=4326).to_crs(2056)
    collected = {quality: [] for quality in "ABCD"}
    for category, radii in CATCHMENTS.items():
        selected = points.loc[stops.stop_cat.eq(category)]
        for quality, radius in radii.items():
            if len(selected):
                collected[quality].extend(selected.buffer(radius).to_numpy())
    covered = shapely.GeometryCollection()
    rows = []
    for quality in "ABCD":
        merged = shapely.union_all(collected[quality])
        geometry = shapely.difference(merged, covered)
        rows.append({"ovgk_class": quality, "geometry": geometry})
        covered = shapely.union(covered, merged)
    return gpd.GeoDataFrame(rows, crs=2056)


def impute(context, df_ovgk, df, on, point_type="", chunk_size=100):
    indices = np.array_split(np.arange(len(df)), chunk_size)
    df_join = []

    logger.info(f"Imputing ÖV Güteklasse for {len(df)} {point_type} coordinates...")
    for chunk in context.progress(indices, total=len(indices), label="Imputing ÖV Güteklasse..."):
        df_join.append(gpd.sjoin(df.iloc[chunk], df_ovgk, predicate="within")[on + ["ovgk"]])

    df_join = pd.concat(df_join)
    df_join = pd.merge(df, df_join, on=on, how="left")
    df_join.loc[df_join["ovgk"].isna(), "ovgk"] = "None"
    df_join["ovgk"] = df_join["ovgk"].astype("category")

    return df_join[on + ["ovgk"]]


def impute_parallel(context, df, x="x", y="y", geometry="geometry", output_column="ovgk", point_type="", chunk_size=5000, n_jobs=8):
    if geometry not in df.columns:
        if x not in df.columns or y not in df.columns:
            raise ValueError(f"df must contain either a {geometry} column or both {x} and {y} columns")
        df[geometry] = gpd.points_from_xy(df[x], df[y], crs="epsg:2056")
        df = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:2056")

    
    df_ovgk = context.stage("data.spatial.ovgk").copy()
    df_ovgk.rename(columns={"ovgk": output_column}, inplace=True)
    assert df_ovgk.crs==df.crs, "CRS of df and df_ovgk must match"

    total_points = len(df)
    logger.info("Imputing OeV Gueteklasse for %d %s coordinates in parallel...", total_points, point_type)

    if total_points == 0:
        result = df.copy()
        result[output_column] = pd.Series(dtype="category")
        return result

    if n_jobs is None:
        n_jobs = int(context.config("threads"))

    chunk_count = max(1, int(np.ceil(total_points / chunk_size)))
    row_ids = np.arange(total_points)
    id_chunks = np.array_split(row_ids, chunk_count)

    left = gpd.GeoDataFrame(
        {"__row_id": row_ids, "geometry": df[geometry].values},
        geometry="geometry",
        crs=df.crs
    )
    right = df_ovgk[[output_column, "geometry"]]

    def process_chunk(ids):
        chunk = left.iloc[ids]
        joined = gpd.sjoin(chunk, right, how="left")
        joined = joined[["__row_id", output_column]].drop_duplicates("__row_id", keep="first")
        return joined

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_chunk)(ids)
        for ids in context.progress(id_chunks, total=len(id_chunks), label="Imputing OeV Gueteklasse (parallel)...")
    )

    joined = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=["__row_id", output_column])

    out = df.copy()
    out["__row_id"] = row_ids
    out = out.merge(joined, on="__row_id", how="left")
    out = out.drop(columns=["__row_id"])

    out.loc[out[output_column].isna(), output_column] = "None"
    out[output_column] = out[output_column].astype("category")
    return out
