"""What the PT subscriptions of the French population cover, from the network they declare and their commute.

The French synthetic population (eqasim-france, EDGT 74 model) gives each subscriber a network (pt_subscription_network):
urban (one urban network of the survey area), departmental_coach (the coaches of the Ain or of Haute-Savoie), ter,
unireso (TPG or TPN), combined (a subscription for at least two networks; for the holders working or studying in
Switzerland, calibrated on the Léman Pass) or other. It does not say which zones, lines or stations it covers. These
are found from the commute, the trip the subscription is most likely bought for, as for the Swiss Verbundabos
(utils.gtfs_router.verbund):

1. The commute (home to the place of education, else of work) is routed on the timetable, and each ride is put in a
   family (ride_family): urban (a French local network: STAR'T and EVA'D, TAC, SIBRA...), coach (Cars Région Ain, a
   Haute-Savoie line priced by origin and destination, the cars Région Express), ter (a TER train in France), unireso
   or other (another fare network).
2. The subscription covers the rides of the families of its network (FAMILIES): urban -> urban; departmental_coach ->
   coach; ter -> ter; combined (not to Switzerland) -> urban, coach, ter and unireso; other -> all. A zone network gives
   its zones ("StartEvad:A,B", the subscription_zones of the zone subscriptions), a line of od_fares its labels
   ("Y02:TANINGES|ANNEMASSE") and a fare by distance the stops of the stretch ("TER:Annemasse|Reignier|La Roche-sur-
   Foron"): the line subscriptions of utils.gtfs_router.pricing (parse_line_subscriptions).
3. Without a commute, or when the commute uses none of these families: the network of the nearest stop of the family
   to the home (within FALLBACK_M), else to the destination: its zone, or the whole line ("Y81:*"). A TER subscription
   needs its two stations: those nearest to the home and to the destination (within STATION_M, method stations; the
   commute is often driven to the station), else it is left empty (method none).
4. A subscription still empty takes the zones and lines of the nearest holder of the same network living within
   NEIGHBOUR_M whose subscription holds some (copy_neighbours, method neighbour); else it stays empty (method none).

The unireso holders, and the combined holders working or studying in Switzerland, get their zones as the Swiss
Verbundabos (verbund.verbund_zones): the Unireso zones of their commute, and for the combined holders a Léman Pass
subscription when it goes into the Léman Pass area abroad.

assign() returns one row per subscriber: person_id, network, purpose, method (own_route, home_stop, destination_stop,
stations, neighbour, none, or a method of verbund_zones), subscription_zones, subscription_lines, subscription_product (the declared
network, or Léman Pass), lemanpass and lemanpass_annual_chf.
"""
import logging
import multiprocessing
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .pricing import line_stop_key
from .tracks import TO_LV95, TO_WGS84
from .verbund import VERBUND_CODES, verbund_zones

logger = logging.getLogger("synpp")

# the French local networks (data.pt_pricing.french_networks) by family; the others are unireso or other
URBAN = ("StartEvad", "TAC", "Arvi", "ProximiTi", "SIBRA", "MobiVals", "PaysDeGex")
COACH_ZONES = ("CarsRegionAin",)
COACH_FARES = ("CarsRegionExpress",)   # the fares by distance of the coaches (distance_fares); the others are trains
UNIRESO = "Unireso"
# the families of rides a subscription of each network covers (unireso: verbund_zones)
FAMILIES = {"urban": {"urban"}, "departmental_coach": {"coach"}, "ter": {"ter"},
            "combined": {"urban", "coach", "ter", "unireso"}, "other": {"urban", "coach", "ter", "unireso", "other"}}
# the families of the nearest stop to the home (or destination) when the commute gives nothing (none for ter)
FALLBACK = {"urban": ("urban",), "departmental_coach": ("coach",), "combined": ("urban", "coach"), "other": ("urban", "coach")}
FALLBACK_M = 2000
STATION_M = 5000   # a TER subscription without a TER ride on the commute: the stations this close to its two ends
NEIGHBOUR_M = 10000   # a subscription still empty: that of the nearest holder of its network living this close

_shared = {}   # what the routing workers use (set before they fork)


# ------------------------------------------------------------------ the rides

def ride_family(net, pricing, ride):
    """The family of a ride and what a subscription for it holds: (family, key, held), key a zone network, a line of
    od_fares or a fare by distance, held its zones, labels or stop names; ("none", None, ()) in no network."""
    whole = pricing.ride(net, ride, single = False)
    if pricing.od is not None:
        found = pricing.od.labels(net, ride)
        if found is not None:
            return "coach", found[0], (found[1], found[2])
    if pricing.distance_fares is not None:
        fare = pricing.distance_fares.fare(net, ride, whole)
        if fare is not None:
            names = tuple(dict.fromkeys(line_stop_key(net.stop_names[s]) for s in ride.stops))
            return ("coach" if fare.name in COACH_FARES else "ter"), fare.name, names
    zones = {n: z for n, z in whole.zones.items() if n != "SBB" and z}
    for names, family in ((URBAN, "urban"), (COACH_ZONES, "coach"), ((UNIRESO,), "unireso")):
        for n in names:
            if n in zones:
                return family, n, tuple(zones[n])
    if zones:
        n = sorted(zones)[0]
        return "other", n, tuple(zones[n])
    return "none", None, ()


def coverage(rides, families):
    """The zones and lines of the rides (ride_family of each) of the families: ({network: [zones]}, {line: [held]})."""
    zones, lines = {}, {}
    for family, key, held in rides:
        if family not in families or key is None:
            continue
        target = lines if family in ("coach", "ter") and key not in COACH_ZONES else zones
        target.setdefault(key, [])
        target[key].extend(h for h in held if h not in target[key])
    return zones, lines


def as_text(entries, separator):
    """{key: [values] or None} as "key:v1<sep>v2;key2:*"."""
    return ";".join(f"{k}:{separator.join(v) if v else '*'}" for k, v in sorted(entries.items()))


def _route_one(task):
    """The families of the rides of one commute (index, home, destination as (lat, lon)): (index, [ride_family]), or
    (index, None) when no journey is found."""
    k, home, destination = task
    router, net, pricing, departure = _shared["router"], _shared["net"], _shared["pricing"], _shared["departure"]
    try:
        journey = router.route(home, destination, departure)
    except Exception as error:   # a place the router cannot handle: as if no journey
        logger.debug(f"No journey for {k}: {error}")
        return k, None
    if journey is None:
        return k, None
    return k, [ride_family(net, pricing, r) for r in journey.rides]


def route(agents, router, net, pricing, departure, workers = 1):
    """The families of the rides of the commutes of the agents with a destination: {agent index: [ride_family] or None}."""
    todo = agents[agents["purpose"] != "none"]
    lon, lat = TO_WGS84.transform(todo["home_x"].to_numpy(), todo["home_y"].to_numpy())
    dlon, dlat = TO_WGS84.transform(todo["destination_x"].to_numpy(), todo["destination_y"].to_numpy())
    tasks = [(int(k), (float(a), float(b)), (float(c), float(d))) for k, a, b, c, d in zip(todo.index, lat, lon, dlat, dlon)]
    logger.info(f"Routing {len(tasks)} commutes of French subscribers, {workers} worker(s)")

    _shared.update(router = router, net = net, pricing = pricing, departure = departure)
    started, results = time.time(), {}
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:   # the workers share the network of this process
            for n, (k, rides) in enumerate(pool.imap_unordered(_route_one, tasks, chunksize = 64), 1):
                results[k] = rides
                if n % 5000 == 0:
                    logger.info(f"  {n} of {len(tasks)} in {time.time() - started:.0f} s")
    else:
        for n, task in enumerate(tasks, 1):
            k, rides = _route_one(task)
            results[k] = rides
            if n % 2000 == 0:
                logger.info(f"  {n} of {len(tasks)} in {time.time() - started:.0f} s")
    logger.info(f"  {len(tasks)} commutes in {time.time() - started:.0f} s, {sum(v is None for v in results.values())} without a journey")
    return results


# ------------------------------------------------------------------ the stops near the home

class NearestStops:
    """The stops of the network of each family (urban, coach), to find the nearest one to a place: its zone network and
    zone, or its line of od_fares."""

    def __init__(self, net, pricing):
        x, y = TO_LV95.transform(net.stop_lon, net.stop_lat)
        self.found = {}   # family -> (cKDTree, [(key, held)] by stop)
        entries = {"urban": [], "coach": [], "ter": []}
        for s, stop_id in enumerate(net.stop_ids.astype(str)):
            for auth, zone in pricing._stop_zones(stop_id):
                family = "urban" if auth.id in URBAN else "coach" if auth.id in COACH_ZONES else None
                if family:
                    entries[family].append((s, auth.id, (zone,)))
        if pricing.od is not None:
            index = {stop_id: s for s, stop_id in enumerate(net.stop_ids.astype(str))}
            for (route_id, stop_id), _ in pricing.od.label_of.items():
                if stop_id in index:
                    entries["coach"].append((index[stop_id], pricing.od.line_of[route_id], None))
        # the TER stations: the stops in France of the routes of the fares by distance of the trains
        trains = [f for f in (pricing.distance_fares.fares if pricing.distance_fares is not None else []) if f.name not in COACH_FARES]
        fare_of = {}   # route row -> its fare
        for r, (name, mode, agency) in enumerate(zip(net.routes["name"].astype(str), net.routes["mode"].astype(str), net.routes["agency"].astype(str))):
            fare = next((f for f in trains if f.matches(name, mode, agency)), None)
            if fare is not None:
                fare_of[r] = fare
        for trip in np.flatnonzero(np.isin(net.trip_route, list(fare_of))):
            fare = fare_of[int(net.trip_route[trip])]
            for s in np.unique(net.t_stop[net.t_start[trip]:net.t_start[trip + 1]]):
                lat, lon = net.stop_lat[s], net.stop_lon[s]
                inside = fare.box is None or (fare.box[0] <= lon <= fare.box[2] and fare.box[1] <= lat <= fare.box[3])
                if inside and not pricing.is_swiss_stop(str(net.stop_ids[s])):
                    entries["ter"].append((int(s), fare.name, (line_stop_key(net.stop_names[s]),)))
        entries["ter"] = list({e[0]: e for e in entries["ter"]}.values())
        for family, rows in entries.items():
            if rows:
                stops = np.array([r[0] for r in rows])
                self.found[family] = (cKDTree(np.column_stack([x[stops], y[stops]])), [(r[1], r[2]) for r in rows])

    def nearest(self, families, x, y, max_m = FALLBACK_M):
        """(family, key, held) of the nearest stop of the families to (x, y) in LV95 within max_m (held None: a whole
        line), or None."""
        best = None
        for family in families:
            if family not in self.found or not np.isfinite(x):
                continue
            tree, rows = self.found[family]
            d, i = tree.query((x, y), distance_upper_bound = max_m)
            if np.isfinite(d) and (best is None or d < best[0]):
                best = (d, family) + rows[i]
        return best[1:] if best else None


# ------------------------------------------------------------------ the whole

def assign(agents, zones, router, net, pricing, departure = "07:30", seed = 0, workers = 1, lemanpass = None, swiss = None,
           neighbour_m = NEIGHBOUR_M, neighbour_commuters = True):
    """The subscriptions of the French subscribers, as a DataFrame (see the module).

    agents: person_id, age, network (pt_subscription_network), home_x, home_y, purpose (education, work or none),
    destination_x, destination_y (LV95, NaN without a destination); zones: the zone polygons (tracks.zones); router,
    net, pricing: the router on the network of a date, that network and the Pricing with the tracks; lemanpass: the
    LemanPass (None: no Léman Pass subscriptions); swiss: whether each destination is in Switzerland (a boolean Series
    aligned with agents; default: none). neighbour_m, neighbour_commuters: see copy_neighbours (0: no copies)."""
    agents = agents.reset_index(drop = True)
    swiss = pd.Series(False, index = agents.index) if swiss is None else pd.Series(np.asarray(swiss, bool), index = agents.index)
    columns = ["person_id", "network", "purpose", "method", "subscription_zones", "subscription_lines", "subscription_product",
               "lemanpass", "lemanpass_annual_chf"]

    # The Unireso holders, and the combined holders going to Switzerland: as the Verbundabos (Léman Pass for combined).

    verbund = agents["network"].eq("unireso") | (agents["network"].eq("combined") & swiss)
    parts = []
    for name, mask, lp in (("unireso", verbund & agents["network"].eq("unireso"), None),
                           ("combined", verbund & agents["network"].eq("combined"), lemanpass)):
        if mask.any():
            parts.append(_as_verbund(agents[mask], zones, router, net, pricing, departure, seed, workers, lp))
            logger.info(f"French {name} holders as Verbundabos: {mask.sum()}")

    # The others: the rides of their commute of the families of their network, else the nearest stop.

    others = agents[~verbund]
    routed = route(others, router, net, pricing, departure, workers)
    stops = NearestStops(net, pricing)
    rows = []
    for k, row in others.iterrows():
        families = FAMILIES.get(row["network"], set())
        rides = routed.get(k)
        zone_cover, line_cover = coverage(rides or [], families)
        method = "own_route"
        if row["network"] == "ter" and not line_cover:
            # the stations nearest to the two ends of the commute
            ends = [stops.nearest(("ter",), x, y, STATION_M) for x, y in ((row["home_x"], row["home_y"]), (row["destination_x"], row["destination_y"]))]
            if all(ends) and ends[0][1] == ends[1][1] and ends[0][2] != ends[1][2]:
                line_cover = {ends[0][1]: list(ends[0][2] + ends[1][2])}
                method = "stations"
        if not zone_cover and not line_cover:
            method = "none"
            for where, (x, y) in (("home_stop", (row["home_x"], row["home_y"])), ("destination_stop", (row["destination_x"], row["destination_y"]))):
                hit = stops.nearest(FALLBACK.get(row["network"], ()), x, y)
                if hit is not None:
                    family, key, held = hit
                    (line_cover if held is None else zone_cover)[key] = None if held is None else list(held)
                    method = where
                    break
        rows.append({"person_id": row["person_id"], "network": row["network"], "purpose": row["purpose"], "method": method,
                     "subscription_zones": as_text(zone_cover, ","), "subscription_lines": as_text(line_cover, "|"),
                     "subscription_product": row["network"], "lemanpass": "", "lemanpass_annual_chf": np.nan})
    parts.append(pd.DataFrame(rows, columns = columns))
    result = pd.concat(parts, ignore_index = True)

    # The subscriptions still empty: those of a holder of the same network living nearby.

    result = copy_neighbours(result, agents, neighbour_m, neighbour_commuters)
    logger.info("French subscriptions by network and method:\n" + result.groupby(["network", "method"]).size().to_string())
    return result


def copy_neighbours(result, agents, max_m = NEIGHBOUR_M, commuters = True):
    """The subscriptions that hold nothing (method none) copied from the nearest home, within max_m, of a holder of the
    same network whose subscription holds zones or lines (not itself a copy, nor a Léman Pass, which depends on the
    commute of its holder to Switzerland): its zones and lines. The method becomes neighbour. commuters: also for the subscribers with a commute (else only for those without)."""
    if max_m <= 0:
        return result
    homes = agents.set_index("person_id")[["home_x", "home_y"]]
    xy = homes.reindex(result["person_id"]).to_numpy(float)
    held = (result["subscription_zones"].fillna("") != "") | (result["subscription_lines"].fillna("") != "")
    empty = ~held & (commuters | result["purpose"].eq("none")) & np.isfinite(xy).all(axis = 1)
    copied = ["subscription_zones", "subscription_lines"]
    result = result.copy()
    found = 0
    for network in result.loc[empty, "network"].unique():
        donors = np.flatnonzero((held & result["network"].eq(network) & result["subscription_product"].ne("Léman Pass") & np.isfinite(xy).all(axis = 1)).to_numpy())
        receivers = np.flatnonzero((empty & result["network"].eq(network)).to_numpy())
        if not len(donors):
            continue
        distance, k = cKDTree(xy[donors]).query(xy[receivers], distance_upper_bound = max_m)
        ok = np.isfinite(distance)
        rows, sources = result.index[receivers[ok]], result.index[donors[k[ok]]]
        result.loc[rows, copied] = result.loc[sources, copied].to_numpy()
        result.loc[rows, "method"] = "neighbour"
        found += int(ok.sum())
    logger.info(f"French subscriptions holding nothing: {int(empty.sum())}, {found} copied from a holder of their network within {max_m / 1000:g} km")
    return result


def _as_verbund(agents, zones, router, net, pricing, departure, seed, workers, lemanpass):
    """The agents as Verbundabos (verbund.verbund_zones), in the columns of assign."""
    persons = agents.assign(pt_subscription = VERBUND_CODES[0])
    places = {purpose: _points(agents[agents["purpose"] == purpose]) for purpose in ("work", "education")}
    result = verbund_zones(persons, places["work"], places["education"], zones, router, net, pricing, departure,
                           seed = seed, workers = workers, lemanpass = lemanpass)
    result = result.merge(agents[["person_id", "network"]], on = "person_id")
    return pd.DataFrame({"person_id": result["person_id"], "network": result["network"], "purpose": result["purpose"],
                         "method": result["method"], "subscription_zones": result["verbund_zones"], "subscription_lines": "",
                         "subscription_product": np.where(result["subscription"] == "Léman Pass", "Léman Pass", result["network"]),
                         "lemanpass": result["lemanpass"], "lemanpass_annual_chf": result["lemanpass_annual_chf"]})


def _points(agents):
    """The destinations of agents as a GeoDataFrame (person_id, geometry in LV95), as the work and education places."""
    return gpd.GeoDataFrame({"person_id": agents["person_id"].to_numpy()}, crs = 2056,
                            geometry = gpd.points_from_xy(agents["destination_x"], agents["destination_y"]))
