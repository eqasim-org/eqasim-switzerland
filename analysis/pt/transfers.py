"""Transfers of the simulated public transport passengers, for the Transfers tab of the PT dashboard (analysis.pt.dashboard).

A transfer is a pair of consecutive public transport legs of a trip in output_legs.csv.gz: the passenger alights from a
line at a stop, walks (the walk legs between the two, possibly to another station) and waits for the next line. With
the times of the legs (dep_time: arrival at the stop, trav_time: waiting + riding, wait_time: waiting):
- arrival   = dep_time + trav_time of the first leg;
- walking   = dep_time of the second leg - arrival (the walk legs between them, and the time before the next leg starts);
- waiting   = wait_time of the second leg.

The same pass gives, for the Stops tab, the activities before and after the trips of the passengers boarding and
alighting at each station of the perimeter (start and end activity of the trip in output_trips.csv.gz).

The stops are grouped into stations (gtfs_utils.stop_code: the DiDok / UIC number; the stops without one that have the
same name within STATION_DISTANCE are one station). Only the transfers whose alighting or boarding station lies in the
perimeter are kept, on all the simulated lines (not only the ones of the operator). The counts are simulated legs: the
page scales them by 1 / input_downsampling."""
import math
import os
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

from analysis.output_files import find_simulation_output

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "TPG_comparison"))
sys.path.insert(0, os.path.join(HERE, "transit_schedule"))

import gtfs_utils  # pyright: ignore[reportMissingImports]
import visualize   # pyright: ignore[reportMissingImports]

STATION_DISTANCE = 250.0   # m: stops without a DiDok number and with the same name within this distance are one station
MAX_TRANSFERS    = 5       # the trips are counted by number of transfers 0, 1, ... MAX_TRANSFERS or more
MODE_NAMES       = {"rail": "train", "subway": "metro"}

# Activities of the trips before / after boarding and alighting: the _secondary activities are their main type
ACTIVITIES = ["Home", "Work", "Education", "Shopping", "Leisure", "Other", "Border crossing"]
ACTIVITY_INDEX = {"home": 0, "home_secondary": 0, "work": 1, "work_secondary": 1, "education": 2, "education_secondary": 2,
                  "shop": 3, "leisure": 4, "other": 5, "border": 6}

LEG_COLUMNS = ["trip_id", "dep_time", "trav_time", "wait_time", "distance", "mode", "access_stop_id", "egress_stop_id", "transit_line"]


def _seconds(values):
    parts = values.str.split(":", expand = True).astype(int)
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]).to_numpy()


def _stations(stops):
    """{stop facility id: station code}, {station code: (name, x, y)} (LV95) of the stops of the transit schedule."""
    rows = [(stop_id, gtfs_utils.stop_code(stop_id), info["name"], info["x"], info["y"]) for stop_id, info in stops.items()]
    frame = pd.DataFrame(rows, columns = ["stop_id", "code", "name", "x", "y"])

    # the platforms without a DiDok number (e.g. the two sides of a French bus stop): the same name within STATION_DISTANCE
    alias = {}
    for name, group in frame[~frame["code"].str.isdigit() & frame["x"].notna()].groupby("name"):
        kept = []
        for code, x, y in group.drop_duplicates("code")[["code", "x", "y"]].itertuples(index = False):
            main = next((c for c, cx, cy in kept if math.hypot(x - cx, y - cy) <= STATION_DISTANCE), None)
            if main is None:
                kept.append((code, x, y))
            else:
                alias[code] = main
    frame["code"] = frame["code"].replace(alias)

    places = frame.dropna(subset = ["x"]).groupby("code").agg(name = ("name", "first"), x = ("x", "mean"), y = ("y", "mean"))
    return dict(zip(frame["stop_id"], frame["code"])), places


def _in_perimeter(places, perimeter_shapefile):
    import geopandas as gpd

    area = gpd.read_file(perimeter_shapefile).to_crs("EPSG:2056").geometry.union_all()
    points = gpd.GeoSeries(gpd.points_from_xy(places["x"], places["y"]), index = places.index, crs = "EPSG:2056")
    return set(places.index[points.within(area)])


def build(simulation_path, schedule_path, perimeter_shapefile, input_downsampling):
    """The transfers part of the dashboard (dashboard.write_part(..., "transfers", ...))."""

    # Read the legs of the trips with public transport.

    legs = pd.read_csv(find_simulation_output(simulation_path, "output_legs.csv.gz"), sep = ";", usecols = LEG_COLUMNS,
                       dtype = {c: str for c in LEG_COLUMNS if c != "distance"})
    legs["order"] = np.arange(len(legs))
    is_pt = (legs["mode"] == "pt") & legs["transit_line"].notna()
    legs = legs[legs["trip_id"].isin(legs.loc[is_pt, "trip_id"].unique())].sort_values(["trip_id", "order"])
    is_pt = (legs["mode"] == "pt") & legs["transit_line"].notna()

    # walking distance before each leg since the start of its trip: the walks between two PT legs are the difference
    walked = legs["distance"].where(~is_pt, 0.0).fillna(0.0).groupby(legs["trip_id"]).cumsum()
    pt = legs[is_pt].assign(walked = walked[is_pt])
    pt["start"]  = _seconds(pt["dep_time"])
    pt["arrive"] = pt["start"] + _seconds(pt["trav_time"])
    pt["wait"]   = _seconds(pt["wait_time"])

    # Stations of the stops and lines of the transit schedule.

    stops, routes = visualize.load_transit_schedule(schedule_path)
    station_of, places = _stations(stops)
    inside = _in_perimeter(places, perimeter_shapefile)
    pt["board_station"]  = pt["access_stop_id"].map(station_of).fillna(pt["access_stop_id"].map(gtfs_utils.stop_code))
    pt["alight_station"] = pt["egress_stop_id"].map(station_of).fillna(pt["egress_stop_id"].map(gtfs_utils.stop_code))

    # Pair each PT leg with the next one of its trip.

    first, second = pt.iloc[:-1].reset_index(drop = True), pt.iloc[1:].reset_index(drop = True)
    pairs = first["trip_id"].to_numpy() == second["trip_id"].to_numpy()
    first, second = first[pairs].reset_index(drop = True), second[pairs].reset_index(drop = True)
    transfers = pd.DataFrame({
        "alight": first["alight_station"], "board": second["board_station"],
        "from_line": first["transit_line"], "to_line": second["transit_line"],
        "hour": (first["arrive"] // 3600) % 24,
        "walk": np.clip(second["start"] - first["arrive"], 0, None), "wait": np.clip(second["wait"], 0, None),
        "distance": np.clip(second["walked"].to_numpy() - first["walked"].to_numpy(), 0, None),
    })
    transfers = transfers[transfers["alight"].isin(inside) | transfers["board"].isin(inside)].reset_index(drop = True)

    # PT trips touching the perimeter, by hour of their first boarding and number of transfers.

    touching = pt["board_station"].isin(inside) | pt["alight_station"].isin(inside)
    trips = pt[pt["trip_id"].isin(pt.loc[touching, "trip_id"].unique())].groupby("trip_id").agg(start = ("start", "first"), legs = ("start", "size"))
    trip_table = np.zeros((24, MAX_TRANSFERS + 1), dtype = int)
    np.add.at(trip_table, ((trips["start"] // 3600) % 24, np.minimum(trips["legs"] - 1, MAX_TRANSFERS)), 1)

    # Activities before and after the trips of the passengers boarding and alighting at the stations of the perimeter.

    trips_file = pd.read_csv(find_simulation_output(simulation_path, "output_trips.csv.gz"), sep = ";",
                             usecols = ["trip_id", "start_activity_type", "end_activity_type"], dtype = str).set_index("trip_id")
    before = pt["trip_id"].map(trips_file["start_activity_type"]).map(ACTIVITY_INDEX).fillna(ACTIVITY_INDEX["other"]).astype(int)
    after  = pt["trip_id"].map(trips_file["end_activity_type"]).map(ACTIVITY_INDEX).fillna(ACTIVITY_INDEX["other"]).astype(int)

    # Indexed stations (all the stations of the perimeter, and the ones of the transfers) and lines for the page.

    codes = pd.Index(sorted(inside | set(transfers["alight"]) | set(transfers["board"])))

    # per station: boarding (before, after), alighting (before, after), per hour (of the boarding / of the alighting),
    # counts per activity
    activities = np.zeros((len(codes), 4, 24, len(ACTIVITIES)), dtype = int)
    boarding = (pt["start"] + pt["wait"].clip(lower = 0)).to_numpy()   # the leg starts at the stop, the passenger boards after the wait
    for column, time, (k_before, k_after) in (("board_station", boarding, (0, 1)), ("alight_station", pt["arrive"].to_numpy(), (2, 3))):
        where = codes.get_indexer(pt[column])
        keep = (where >= 0) & pt[column].isin(inside).to_numpy()
        hour = ((time // 3600) % 24).astype(int)[keep]
        np.add.at(activities, (where[keep], k_before, hour, before.to_numpy()[keep]), 1)
        np.add.at(activities, (where[keep], k_after, hour, after.to_numpy()[keep]), 1)
    known = places.reindex(codes)
    to_wgs = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy = True)
    lon, lat = to_wgs.transform(known["x"].fillna(0).to_numpy(), known["y"].fillna(0).to_numpy())
    stations = [[code, name if isinstance(name, str) else code, round(float(la), 6), round(float(lo), 6), int(code in inside)]
                if not np.isnan(x) else [code, code, None, None, 0]
                for code, name, x, la, lo in zip(codes, known["name"], known["x"], lat, lon)]

    line_info = {}
    for route in routes:
        line_info.setdefault(route["line_id"], (route["line_name"], MODE_NAMES.get(route["mode"], route["mode"])))
    line_ids = pd.Index(sorted(set(transfers["from_line"]) | set(transfers["to_line"])))
    lines = [[line_id, *line_info.get(line_id, (line_id, "other"))] for line_id in line_ids]

    print(f"Transfers: {len(transfers)} simulated transfers, {len(codes)} stations ({len(trips)} PT trips touching the perimeter)")

    return {
        "scale":    1.0 / input_downsampling,
        "maxTransfers": MAX_TRANSFERS,
        "stations": stations,
        "lines":    lines,
        "trips":    trip_table.tolist(),
        "activities": {"labels": ACTIVITIES, "hourly": _sparse_activities(activities)},
        "records": {
            "a": codes.get_indexer(transfers["alight"]).tolist(), "b": codes.get_indexer(transfers["board"]).tolist(),
            "f": line_ids.get_indexer(transfers["from_line"]).tolist(), "t": line_ids.get_indexer(transfers["to_line"]).tolist(),
            "h": transfers["hour"].astype(int).tolist(), "w": transfers["wait"].astype(int).tolist(),
            "k": transfers["walk"].astype(int).tolist(), "d": transfers["distance"].round().astype(int).tolist(),
        },
    }


def _sparse_activities(activities):
    """{station index: [cell, count, cell, count ...]} of the non-zero counts of activities (stations x 4 x 24 x activities),
    cell = (k * 24 + hour) * len(ACTIVITIES) + activity: about one tenth of the dense arrays."""
    flat = activities.reshape(len(activities), -1)
    result = {}
    for i in np.flatnonzero(flat.sum(axis = 1)):
        cells = np.flatnonzero(flat[i])
        result[int(i)] = np.column_stack([cells, flat[i][cells]]).ravel().tolist()
    return result
