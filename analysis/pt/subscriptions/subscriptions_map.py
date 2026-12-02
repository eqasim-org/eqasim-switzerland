"""Interactive map of the PT subscriptions of the agents: subscriptions_map.html, in the stage folder and in output_path.

The French subscribers (data.external_population.subscription_zones: the network declared in the EDGT model, and the
zones and lines found from the commute) and, optionally, the Swiss Verbundabos and Léman Pass holders
(synthesis.population.models.subscription_zones) are drawn on one page, built like the PT dashboard (analysis.pt.dashboard):
- the fare zones held, shaded by the number of holders of the selection (the zone polygons of data.pt_pricing.zones;
  a zone without a polygon, such as the zones of the French urban networks, is outlined around its stops);
- the line subscriptions (Haute-Savoie lines priced by origin and destination, TER and cars Région Express stretches),
  drawn through their stops, with a width by number of holders;
- the homes of the agents, by network; a click shows what the subscription of that agent covers and its commute.
The side panel filters the agents (population, network, method, funding, purpose, fare network held) and gives the
summary of the selection and the zones and lines most held. The counts are those of the synthetic population (the
sample of the scenario); when there are more agents than subscriptions_map_agents, a random sample of them is drawn
and weighted so that the counts stay those of all the agents.
"""
import json
import logging
import os
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint

from data.external_population.subscription_zones import commutes as french_commutes
from utils.gtfs_router.pricing import line_stop_key
from utils.gtfs_router.tracks import TO_LV95, TO_WGS84
from utils.gtfs_router.verbund import commutes as swiss_commutes

logger = logging.getLogger("synpp")

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subscriptions_map.html.template")
TILE_URL = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{x}/{y}.jpeg"

SIMPLIFY_M = 30       # the tolerance of the simplified zone outlines, in metres
HULL_BUFFER_M = 400   # a zone without a polygon: the area within this distance of its stops
NAME_CELL_M = 1000    # the stops of one name in one place (TER platforms): one per square of this side
COORD_DIGITS = 5      # decimals of the coordinates on the page (about 1 m)


def configure(context):
    context.config("random_seed")
    context.config("output_path")

    # The agents drawn on the map: a random sample of them beyond this number (the counts are weighted back)
    context.config("subscriptions_map_agents", default = 120000)
    # The populations on the map: the French subscribers and the Swiss Verbundabos
    context.config("subscriptions_map_french", default = True)
    context.config("subscriptions_map_swiss", default = True)

    if context.config("subscriptions_map_french"):
        context.stage("data.external_population.subscription_zones")
        context.stage("data.external_population.read_outputs")
    if context.config("subscriptions_map_swiss"):
        context.stage("synthesis.population.models.subscription_zones")
        context.stage("synthesis.population.spatial.primary.locations")

    context.stage("data.pt_pricing.zones")
    context.stage("data.pt_pricing.pt_pricing")
    context.stage("data.gtfs.cleaned")


def execute(context):

    # Load the subscribers of each population, with their home and commute destination.

    parts = []
    if context.config("subscriptions_map_french"):
        parts.append(french_agents(context.stage("data.external_population.subscription_zones"),
                                   *context.stage("data.external_population.read_outputs")[:2]))
    if context.config("subscriptions_map_swiss"):
        work, education = context.stage("synthesis.population.spatial.primary.locations")[:2]
        parts.append(swiss_agents(context.stage("synthesis.population.models.subscription_zones"), work, education))
    agents = pd.concat(parts, ignore_index = True)
    logger.info("Subscriptions on the map: " + ", ".join(f"{p} {n}" for p, n in agents["population"].value_counts().items()))

    # Draw a sample of the agents when there are too many, weighted back to all of them.

    agents = sample_agents(agents, context.config("subscriptions_map_agents"), context.config("random_seed"))

    # Load the stops of the timetable, with their fare zones and the labels of the lines priced by origin and destination.

    stops = read_stops("%s/output/stops.txt" % context.path("data.gtfs.cleaned"))
    zones_path = context.stage("data.pt_pricing.pt_pricing")[1]
    od_stops_path = os.path.join(os.path.dirname(zones_path), "od_stops.csv")

    # The zones and lines held, with their geometry.

    zone_keys, line_keys = held_keys(agents)
    zones = zone_features(zone_keys, context.stage("data.pt_pricing.zones"), stop_zones(zones_path, stops))
    lines = line_paths(line_keys, stops, od_stops_path)
    logger.info(f"Map: {len(zones['features'])} zones of {len(zone_keys)} held, {sum(1 for l in lines if l['c'])} lines of {len(line_keys)} held drawn")

    # Write the page.

    payload = {"agents": agent_records(agents, zone_keys, line_keys), "zones": zones, "lines": lines,
               "zone_keys": zone_keys, "line_keys": line_keys, "categories": CATEGORIES,
               "totals": agents.groupby("population")["weight"].sum().round().astype(int).to_dict(),
               "sampled": bool((agents["weight"] > 1).any())}
    path = write_page("%s/subscriptions_map.html" % context.path(), payload)
    shutil.copy(path, "%s/subscriptions_map.html" % context.config("output_path"))
    return path


# ---------------------------------------------------------------- the agents

COLUMNS = ["population", "person_id", "age", "group", "product", "method", "funding", "purpose", "zones", "lines",
           "lemanpass", "home_x", "home_y", "destination_x", "destination_y"]
CATEGORIES = {"population": ["France", "Switzerland"],
              "group": ["urban", "departmental_coach", "ter", "unireso", "combined", "other", "Verbundabo", "Léman Pass"],
              "method": [], "funding": [], "purpose": ["education", "work", "none"]}


def french_agents(result, persons, activities):
    """The French subscribers: one row per agent in COLUMNS (group: the network declared in the EDGT model, or Léman Pass
    for the combined holders given one; product: the declared network)."""
    places = french_commutes(persons, activities)
    df = result.merge(places[["person_id", "age", "home_x", "home_y", "destination_x", "destination_y"]], on = "person_id", how = "left")
    group = df["network"].where(df["subscription_product"] != "Léman Pass", "Léman Pass")
    return pd.DataFrame({"population": "France", "person_id": df["person_id"], "age": df["age"], "group": group,
                         "product": df["network"], "method": df["method"], "funding": df["funding"].fillna(""),
                         "purpose": df["purpose"], "zones": df["subscription_zones"].fillna(""),
                         "lines": df["subscription_lines"].fillna(""), "lemanpass": df["lemanpass"].fillna(""),
                         "home_x": df["home_x"], "home_y": df["home_y"],
                         "destination_x": df["destination_x"], "destination_y": df["destination_y"]})[COLUMNS]


def swiss_agents(persons, work, education):
    """The Swiss agents with a Verbundabo: one row per agent in COLUMNS (group: Verbundabo or Léman Pass)."""
    places = swiss_commutes(persons, work, education)
    df = places.merge(persons[["person_id", "subscription_zones", "subscription_zones_method", "subscription_product", "lemanpass"]],
                      on = "person_id", how = "left")
    df = df[df["subscription_product"].fillna("") != ""]
    return pd.DataFrame({"population": "Switzerland", "person_id": df["person_id"], "age": df.get("age", np.nan),
                         "group": df["subscription_product"], "product": df["subscription_product"],
                         "method": df["subscription_zones_method"].replace("", "none"), "funding": "",
                         "purpose": df["purpose"], "zones": df["subscription_zones"].fillna(""), "lines": "",
                         "lemanpass": df["lemanpass"].fillna(""), "home_x": df["home_x"], "home_y": df["home_y"],
                         "destination_x": df["destination_x"], "destination_y": df["destination_y"]})[COLUMNS]


def sample_agents(agents, n, seed):
    """At most n agents, drawn at random in each population in proportion to its size; weight: the agents each one stands for."""
    agents = agents.assign(weight = 1.0)
    if n <= 0 or len(agents) <= n:
        return agents
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in agents.groupby("population"):
        k = max(1, int(round(n * len(group) / len(agents))))
        part = group.iloc[np.sort(rng.choice(len(group), k, replace = False))]
        parts.append(part.assign(weight = len(group) / k))
    logger.info(f"Map: {n} agents drawn of {len(agents)}")
    return pd.concat(parts, ignore_index = True)


def parse_zones(text):
    """"StartEvad:A,B;Unireso:210" -> ["StartEvad:A", "StartEvad:B", "Unireso:210"]."""
    keys = []
    for item in filter(None, (part.strip() for part in str(text or "").split(";"))):
        network, _, zones = item.partition(":")
        keys += [f"{network.strip()}:{z.strip()}" for z in zones.split(",") if z.strip()]
    return keys


def parse_lines(text):
    """"TER:Annemasse|Reignier;Y81:*" -> ["TER:Annemasse|Reignier", "Y81:*"] (one stretch per line)."""
    return [part.strip() for part in str(text or "").split(";") if part.strip()]


def held_keys(agents):
    """The zones and lines held by the agents, sorted."""
    zones = sorted({k for text in agents["zones"] for k in parse_zones(text)})
    lines = sorted({k for text in agents["lines"] for k in parse_lines(text)})
    return zones, lines


def agent_records(agents, zone_keys, line_keys):
    """The agents as compact arrays for the page: [population, group, method, funding, purpose (indices of CATEGORIES),
    lat, lon, destination lat, lon (null without), [zone indices], [line indices], person_id, age, product, Léman Pass, weight]."""
    for column in ("method", "funding"):
        CATEGORIES[column] = sorted(agents[column].unique().tolist(), key = lambda v: (v in ("none", ""), v))
    for column in ("group", "purpose"):
        CATEGORIES[column] += sorted(set(agents[column]) - set(CATEGORIES[column]))
    index = {c: {v: k for k, v in enumerate(values)} for c, values in CATEGORIES.items()}
    zone_index = {k: i for i, k in enumerate(zone_keys)}
    line_index = {k: i for i, k in enumerate(line_keys)}

    lon, lat = TO_WGS84.transform(agents["home_x"].to_numpy(float), agents["home_y"].to_numpy(float))
    dlon, dlat = TO_WGS84.transform(agents["destination_x"].to_numpy(float), agents["destination_y"].to_numpy(float))
    rounded = lambda v: round(float(v), COORD_DIGITS) if np.isfinite(v) else None
    records = []
    for k, row in enumerate(agents.itertuples(index = False)):
        records.append([index["population"][row.population], index["group"][row.group], index["method"][row.method],
                        index["funding"][row.funding], index["purpose"][row.purpose],
                        rounded(lat[k]), rounded(lon[k]), rounded(dlat[k]), rounded(dlon[k]),
                        [zone_index[z] for z in parse_zones(row.zones)], [line_index[l] for l in parse_lines(row.lines)],
                        int(row.person_id), None if pd.isna(row.age) else int(row.age), row.product, row.lemanpass,
                        round(float(row.weight), 3)])
    return records


# ---------------------------------------------------------------- the zones and lines

def read_stops(path):
    """The stops of the timetable: stop_id, stop_name, stop_lat, stop_lon, x, y (LV95)."""
    stops = pd.read_csv(path, usecols = ["stop_id", "stop_name", "stop_lat", "stop_lon"], dtype = {"stop_id": str})
    stops = stops.dropna(subset = ["stop_lat", "stop_lon"])
    stops["x"], stops["y"] = TO_LV95.transform(stops["stop_lon"].to_numpy(), stops["stop_lat"].to_numpy())
    return stops


def stop_zones(zones_path, stops):
    """The fare zones of the stops of gtfs_zones.csv: key (network:zone), x, y."""
    df = pd.read_csv(zones_path, usecols = ["stop_id", "zones"], dtype = {"stop_id": str}).dropna(subset = ["zones"])
    df = df.assign(key = df["zones"].str.split(",")).explode("key")
    df["key"] = df["key"].str.strip()
    return df[df["key"].str.contains(":", na = False)].merge(stops[["stop_id", "x", "y"]], on = "stop_id")[["key", "x", "y"]]


def zone_features(keys, polygons, stops):
    """The GeoJSON (WGS84) of the zones held: their polygon, else the hull of their stops; properties i (index in keys),
    n (name) and hull (whether it is the hull of the stops)."""
    polygons = polygons.assign(key = polygons["network"] + ":" + polygons["zone"].astype(str))
    polygons = polygons[polygons["key"].isin(keys)].dissolve("key", aggfunc = {"name": "first"}).reset_index()
    rows = [{"key": r.key, "n": f"{r.name}", "hull": False, "geometry": r.geometry} for r in polygons.itertuples()]

    missing = [k for k in keys if k not in set(polygons["key"])]
    for key, group in stops[stops["key"].isin(missing)].groupby("key"):
        # the area around its stops, not their hull: Cars Région Ain is one zone over the whole Ain
        area = MultiPoint(list(zip(group["x"], group["y"]))).buffer(HULL_BUFFER_M, quad_segs = 4)
        rows.append({"key": key, "n": "area of its stops", "hull": True, "geometry": area})
    without = sorted(set(missing) - set(stops["key"]))
    if without:
        logger.warning(f"Map: {len(without)} zones held with neither polygon nor stops: {', '.join(without[:10])}")
    if not rows:
        return {"type": "FeatureCollection", "features": []}

    frame = gpd.GeoDataFrame(rows, crs = 2056)
    frame["geometry"] = frame.geometry.simplify(SIMPLIFY_M)
    frame["i"] = frame["key"].map({k: i for i, k in enumerate(keys)})
    frame = frame.to_crs(4326)
    return json.loads(frame[["i", "n", "hull", "geometry"]].to_json(drop_id = True, to_wgs84 = False))


def line_paths(keys, stops, od_stops_path):
    """The path of each line subscription through its stops: {k (key), c ([[lat, lon]]), m (stops not found)}. A line of
    od_stops.csv goes through its stops (chain_stops), from the first to the last stop whose label is held (all of them
    for "*"); a stretch of a fare by distance (TER) through its stops, in the order written."""
    od = pd.read_csv(od_stops_path, dtype = {"stop_id": str}) if os.path.exists(od_stops_path) else pd.DataFrame(columns = ["route_id", "line", "stop_id", "label"])
    od = od.merge(stops[["stop_id", "stop_lat", "stop_lon", "x", "y"]], on = "stop_id")
    od["line"] = od["line"].astype(str)
    chains = {line: chain_stops(group.drop_duplicates("stop_id")) for line, group in od.groupby("line")}
    named = stops.assign(key = stops["stop_name"].map(line_stop_key))
    named = named.assign(cell_x = (named["x"] // NAME_CELL_M), cell_y = (named["y"] // NAME_CELL_M)).drop_duplicates(["key", "cell_x", "cell_y"])
    by_name = {key: group[["stop_lat", "stop_lon", "x", "y"]].to_numpy() for key, group in named.groupby("key")}

    result = []
    for key in keys:
        line, _, held = key.partition(":")
        held = [h for h in held.split("|") if h]
        if line in chains:
            chain, missing = chains[line], 0
            if held not in ([], ["*"]):
                inside = np.flatnonzero(chain["label"].isin(held).to_numpy())
                chain = chain.iloc[inside.min():inside.max() + 1] if len(inside) else chain.iloc[0:0]
                missing = len(set(held) - set(chain["label"]))
        else:
            names = [] if held in ([], ["*"]) else held
            chain = place_names([n for n in names if n in by_name], by_name)
            missing = len(names) - len(chain)
        coords = [[round(float(lat), COORD_DIGITS), round(float(lon), COORD_DIGITS)] for lat, lon in zip(chain["stop_lat"], chain["stop_lon"])]
        result.append({"k": key, "c": coords if len(coords) > 1 else [], "m": int(missing)})
    return result


def place_names(names, by_name):
    """The stops of a stretch written by name ("Centre|Mairie|Val Thoiry"), as a DataFrame of stop_lat, stop_lon. Names
    such as "Centre" are found in many places: each name takes its stop nearest to the names found in one place."""
    if not names:
        return pd.DataFrame(columns = ["stop_lat", "stop_lon"])
    unique = [by_name[n][0, 2:] for n in names if len(by_name[n]) == 1]
    anchor = np.median(unique, axis = 0) if unique else np.median(np.vstack([by_name[n][:, 2:] for n in names]), axis = 0)
    rows = [by_name[n][np.argmin(((by_name[n][:, 2:] - anchor) ** 2).sum(axis = 1)), :2] for n in names]
    return pd.DataFrame(rows, columns = ["stop_lat", "stop_lon"])


def chain_stops(stops):
    """The stops of a line in an order along it: from the stop farthest from their centre, each time to the nearest
    stop left (od_stops.csv does not keep the order of the stops)."""
    xy = stops[["x", "y"]].to_numpy()
    left = list(range(len(xy)))
    current = int(np.argmax(((xy - xy.mean(axis = 0)) ** 2).sum(axis = 1)))
    order = []
    while left:
        left.remove(current)
        order.append(current)
        if left:
            current = left[int(np.argmin(((xy[left] - xy[current]) ** 2).sum(axis = 1)))]
    return stops.iloc[order]


# ---------------------------------------------------------------- the page

def write_page(path, payload):
    with open(TEMPLATE, encoding = "utf-8") as f:
        html = f.read()
    data = json.dumps(payload, separators = (",", ":"), ensure_ascii = False, allow_nan = False).replace("</", "<\\/")
    html = html.replace("__TILE_URL__", TILE_URL).replace("__DATA__", data)
    with open(path, "w", encoding = "utf-8") as f:
        f.write(html)
    logger.info(f"Subscription map written to {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path
