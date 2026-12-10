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
   ("Y02:TANINGES|ANNEMASSE") and a fare by distance the GTFS stop ids of the places of the stretch (pricing.stop_places:
   "TER:<id>|<id>"): the line subscriptions of utils.gtfs_router.pricing (parse_line_subscriptions). The same lines
   with readable names (line_names: the stop names, with their commune when the name is ambiguous) are for people.
   When the commute uses none of these families, the next steps are tried in order:
3. The PT trips of the agent's plan (plan_trips), routed as the commute: the zones and lines of their rides of the
   families (method plan_trips).
4. The commute, else the PT trips of the plan, routed on the vehicles of the families only (trip_families: the
   agent declares that network; method network_route).
5. A TER subscription: the commute, else the PT trips of the plan, routed on the trains reaching the stations within
   PARK_RIDE_M of the origin at PARK_RIDE_SPEED (by car or local PT) and the destination within PARK_RIDE_EGRESS_M of
   the last station at PARK_RIDE_EGRESS_SPEED (method park_and_ride): the station chosen is the most convenient one.
6. The network of the nearest stop of the family to the home (within FALLBACK_M), else to the destination: its zone,
   or the whole line ("Y81:*") (methods home_stop, destination_stop; none for ter).
7. A TER subscription still empty takes the stretch most held among the TER subscriptions found by routing that start
   at the station nearest the home, at any distance, else that go through it (copy_stations, method home_station).
   Another subscription still empty takes the zones and lines of another subscriber of the same network (copy_neighbours):
   the nearest by home of those living within NEIGHBOUR_M whose destination is within NEIGHBOUR_DESTINATION_M of its
   own (method neighbour_commute), else the nearest one living within NEIGHBOUR_M if it holds some (method neighbour);
   else it stays empty (method none).
8. A zone network of which the subscription holds more than all_zones_above zones (verbund.ALL_ZONES_ABOVE) gives
   all the zones of that network (verbund.whole_network).
9. A subscription found by the stops near the home or destination, or copied, that holds only networks of one zone
   (SIBRA, Arvi...) is the whole network whatever the commute: its method becomes single_zone.

The unireso holders, and the combined holders working or studying in Switzerland, get their zones as the Swiss
Verbundabos (verbund.verbund_zones): the zones of their commute, and for the combined holders a Léman Pass
subscription when it goes into the Léman Pass area abroad. The TER holders going to Switzerland get a Léman Pass in the
same way, since the survey may predate it; when their commute does not go into its area, they are TER holders as the
others. The unireso holders are placed in the Unireso zones only:
a commute beyond them (Thonon - Lausanne) gives the Unireso zones until it leaves the network, never another network.

assign() returns one row per subscriber: person_id, network, purpose, method (own_route, plan_trips, network_route,
park_and_ride, home_stop, destination_stop, home_station, neighbour_commute, neighbour, single_zone, none, or a method of
verbund_zones),
subscription_zones, subscription_lines, subscription_lines_names, subscription_product (the declared network, or Léman
Pass), lemanpass and lemanpass_annual_chf.
"""
import logging
import multiprocessing
import time
from collections import Counter

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .pricing import line_stop_key, stop_places
from .tracks import TO_LV95, TO_WGS84
from .verbund import ALL_ZONES_ABOVE, VERBUND_CODES, verbund_zones, whole_network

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
PARK_RIDE_M, PARK_RIDE_SPEED = 20000, 40 / 3.6   # park and ride of a TER subscription: the stations this close to the
# origin, reached at this speed in m/s (by car, or local PT), the straight-line distance × detour of the router
PARK_RIDE_EGRESS_M, PARK_RIDE_EGRESS_SPEED = 5000, 15 / 3.6   # ... and from the last station to the destination (bike, local PT)
ROUTED = ("own_route", "plan_trips", "network_route", "park_and_ride")   # the methods that route the agent's own trips
NEIGHBOUR_M = 10000   # a subscription still empty: that of the nearest subscriber of its network living this close
NEIGHBOUR_DESTINATION_M = 5000   # ... preferably of one whose destination is this close to its own
FAMILY_BITS = {"urban": 1, "coach": 2, "ter": 4, "unireso": 8, "other": 16}   # the families as bits (trip_families)
APPROXIMATE = ("home_stop", "destination_stop", "neighbour_commute", "neighbour")   # the methods that guess the zones

_shared = {}   # what the routing workers use (set before they fork)


# ------------------------------------------------------------------ the rides

def ride_family(net, pricing, ride):
    """The family of a ride and what a subscription for it holds: (family, key, held), key a zone network, a line of
    od_fares or a fare by distance, held its zones, labels or stop places (pricing.stop_places); ("none", None, ()) in
    no network."""
    whole = pricing.ride(net, ride, single = False)
    if pricing.od is not None:
        found = pricing.od.labels(net, ride)
        if found is not None:
            return "coach", found[0], (found[1], found[2])
    if pricing.distance_fares is not None:
        fare = pricing.distance_fares.fare(net, ride, whole)
        if fare is not None:
            places = stop_places(net)
            return ("coach" if fare.name in COACH_FARES else "ter"), fare.name, tuple(dict.fromkeys(places[s] for s in ride.stops))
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


def merge(cover, more):
    """The zones or lines of more added to cover ({key: [held]}), in place."""
    for key, held in more.items():
        cover.setdefault(key, [])
        cover[key].extend(h for h in held if h not in cover[key])
    return cover


def as_text(entries, separator):
    """{key: [values] or None} as "key:v1<sep>v2;key2:*"."""
    return ";".join(f"{k}:{separator.join(v) if v else '*'}" for k, v in sorted(entries.items()))


def _route_one(task):
    """The families of the rides of one trip (key, origin, destination as (lat, lon), departure, the name of the trips
    that may be ridden in _shared["masks"] or None for all): (key, [ride_family]), or (key, None) when no journey is found."""
    k, home, destination, departure, mask = task
    router, net, pricing = _shared["router"], _shared["net"], _shared["pricing"]
    access_by, egress_by = _shared.get("reach") or (None, None)
    try:
        journey = router.route(home, destination, departure, trips = _shared["masks"][mask] if mask is not None else None,
                               access_by = access_by, egress_by = egress_by)
    except Exception as error:   # a place the router cannot handle: as if no journey
        logger.debug(f"No journey for {k}: {error}")
        return k, None
    if journey is None:
        return k, None
    return k, [ride_family(net, pricing, r) for r in journey.rides]


def trip_tasks(keys, origin_x, origin_y, destination_x, destination_y, departures, masks = None):
    """The tasks of route: (key, origin, destination as (lat, lon), departure, mask) from places in LV95."""
    lon, lat = TO_WGS84.transform(np.asarray(origin_x, float), np.asarray(origin_y, float))
    dlon, dlat = TO_WGS84.transform(np.asarray(destination_x, float), np.asarray(destination_y, float))
    masks = [None] * len(lat) if masks is None else list(masks)
    return [(k, (float(a), float(b)), (float(c), float(d)), t, m)
            for k, a, b, c, d, t, m in zip(keys, lat, lon, dlat, dlon, departures, masks)]


def commute_tasks(agents, departure, masks = None):
    """The tasks of route for the commutes of the agents with a destination (key: their index)."""
    todo = agents[agents["purpose"] != "none"]
    return trip_tasks([int(k) for k in todo.index], todo["home_x"], todo["home_y"], todo["destination_x"], todo["destination_y"],
                      [departure] * len(todo), None if masks is None else [masks[k] for k in todo.index])


def route(tasks, router, net, pricing, workers = 1, masks = None, what = "commutes", reach = None):
    """The families of the rides of trips (tasks of trip_tasks): {key: [ride_family] or None}. masks: {name: the trips
    that may be ridden, booleans by trip}, named by the tasks; reach: (access_by, egress_by) of Router.route (None:
    walking)."""
    logger.info(f"Routing {len(tasks)} {what} of French subscribers, {workers} worker(s)")

    _shared.update(router = router, net = net, pricing = pricing, masks = masks or {}, reach = reach)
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
    logger.info(f"  {len(tasks)} {what} in {time.time() - started:.0f} s, {sum(v is None for v in results.values())} without a journey")
    return results


def trip_families(net, pricing):
    """The families a ride of each trip can be of, as bits (FAMILY_BITS) by trip, as ride_family puts the rides: a line
    of od_fares (coach) or a fare by distance (coach, ter) by its route, else the zone networks of its stops. It holds
    more than ride_family (the fares by distance are not checked against their area, a trip in two zone networks has
    both), which is still applied to the rides found."""
    routes = net.routes
    route_bits = np.zeros(len(routes), np.int64)
    if pricing.od is not None:
        route_bits[routes["route_id"].astype(str).isin(set(pricing.od.line_of)).to_numpy()] = FAMILY_BITS["coach"]
    fares = pricing.distance_fares.fares if pricing.distance_fares is not None else []
    for r, (name, mode, agency) in enumerate(zip(routes["name"].astype(str), routes["mode"].astype(str), routes["agency"].astype(str))):
        if not route_bits[r]:
            fare = next((f for f in fares if f.matches(name, mode, agency)), None)
            if fare is not None:
                route_bits[r] = FAMILY_BITS["coach" if fare.name in COACH_FARES else "ter"]
    stop_bits = np.zeros(len(net.stop_ids), np.int64)
    for s, stop_id in enumerate(net.stop_ids.astype(str)):
        for auth, _ in pricing._stop_zones(stop_id):
            family = ("urban" if auth.id in URBAN else "coach" if auth.id in COACH_ZONES else "unireso" if auth.id == UNIRESO
                      else None if auth.id == "SBB" else "other")
            if family:
                stop_bits[s] |= FAMILY_BITS[family]
    zone_bits = np.bitwise_or.reduceat(stop_bits[net.t_stop], net.t_start[:-1]) if len(net.t_stop) else np.zeros(0, np.int64)
    by_route = route_bits[net.trip_route]
    return np.where(by_route > 0, by_route, zone_bits)


def network_masks(net, pricing, networks):
    """The trips each network may ride (booleans by trip): those of the families it covers (FAMILIES)."""
    bits = trip_families(net, pricing)
    masks = {}
    for network in networks:
        wanted = sum(FAMILY_BITS[f] for f in FAMILIES.get(network, ()))
        masks[network] = (bits & wanted) > 0
        logger.info(f"  {network}: {int(masks[network].sum())} trips of {len(bits)} for the routing on its network")
    return masks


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
        places = stop_places(net)
        entries["ter"] = [(s, fare, (places[s],)) for s, fare, _ in {e[0]: e for e in entries["ter"]}.values()]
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
           neighbour_m = NEIGHBOUR_M, neighbour_commuters = True, all_zones_above = ALL_ZONES_ABOVE, trips = None, communes = None):
    """The subscriptions of the French subscribers, as a DataFrame (see the module).

    agents: person_id, age, network (pt_subscription_network), home_x, home_y, purpose (education, work or none),
    destination_x, destination_y (LV95, NaN without a destination); zones: the zone polygons (tracks.zones); router,
    net, pricing: the router on the network of a date, that network and the Pricing with the tracks; lemanpass: the
    LemanPass (None: no Léman Pass subscriptions); swiss: whether each destination is in Switzerland (a boolean Series
    aligned with agents; default: none). neighbour_m, neighbour_commuters: see copy_neighbours (0: no copies);
    all_zones_above: more zones of one network than this give all its zones (0: never); trips: the PT trips of the
    plans (plan_trips; None: none); communes: name and geometry (LV95) of the communes, to tell apart the stops of
    one name in subscription_lines_names (None: the names alone)."""
    agents = agents.reset_index(drop = True)
    swiss = pd.Series(False, index = agents.index) if swiss is None else pd.Series(np.asarray(swiss, bool), index = agents.index)
    columns = ["person_id", "network", "purpose", "method", "subscription_zones", "subscription_lines", "subscription_product",
               "lemanpass", "lemanpass_annual_chf"]

    # The Unireso holders, and the combined holders going to Switzerland: as the Verbundabos (Léman Pass for combined).

    # A unireso subscription (TPG or TPN) holds Unireso zones only: its holders are placed in the Unireso zones alone, so
    # that a commute to Lausanne gives the Unireso zones until the network is left, never Mobilis zones.

    verbund = agents["network"].eq("unireso") | (agents["network"].eq("combined") & swiss)
    parts = []
    for name, mask, lp, area in (("unireso", verbund & agents["network"].eq("unireso"), None, zones[zones["network"] == UNIRESO]),
                                 ("combined", verbund & agents["network"].eq("combined"), lemanpass, zones)):
        if mask.any():
            parts.append(_as_verbund(agents[mask], area, router, net, pricing, departure, seed, workers, lp, all_zones_above))
            logger.info(f"French {name} holders as Verbundabos: {mask.sum()}")

    # The TER holders going to Switzerland: a Léman Pass when their commute goes into its area abroad (the survey may
    # predate the Léman Pass); the others go on as TER holders.

    ter_swiss = agents["network"].eq("ter") & swiss
    if lemanpass is not None and ter_swiss.any():
        lp = _as_verbund(agents[ter_swiss], zones, router, net, pricing, departure, seed, workers, lemanpass, all_zones_above)
        lp = lp[lp["subscription_product"].eq("Léman Pass")]
        parts.append(lp)
        verbund = verbund | agents["person_id"].isin(lp["person_id"])
        logger.info(f"French ter holders going to Switzerland: {ter_swiss.sum()}, {len(lp)} given a Léman Pass")

    # The others: the zones and lines of their rides of the families of their network, found in turn from the commute,
    # the PT trips of the plan, the same routed on the vehicles of their network only, for TER the same reaching the
    # stations by car (park and ride), and the stops near the home or the destination.

    others = agents[~verbund]
    found = {}   # agent index -> (zone cover, line cover, method)

    def settle(routed, method, owner):
        """The agents still without a subscription whose routed trips ({key: rides}, owner: key -> agent index) have
        rides of the families of their network: the zones and lines of all these trips, found by method."""
        new = {}
        for key, rides in routed.items():
            k = owner(key)
            if k in found or not rides:
                continue
            zone_cover, line_cover = coverage(rides, FAMILIES.get(others.at[k, "network"], set()))
            if zone_cover or line_cover:
                zones_k, lines_k = new.setdefault(k, ({}, {}))
                merge(zones_k, zone_cover)
                merge(lines_k, line_cover)
        for k, (zones_k, lines_k) in new.items():
            found[k] = (zones_k, lines_k, method)
        logger.info(f"  {len(new)} French subscriptions found by {method}")

    settle(route(commute_tasks(others, departure), router, net, pricing, workers), "own_route", lambda k: k)

    plan = plan_tasks(others, trips, departure)
    pending = lambda tasks: [t for t in tasks if t[0][0] not in found]
    settle(route(pending(plan), router, net, pricing, workers, what = "PT trips of the plans"), "plan_trips", lambda key: key[0])

    masks = network_masks(net, pricing, others["network"].unique())
    commuting = set(others.index[others["purpose"] != "none"])
    own = [((k, -1),) + t[1:4] + (others.at[k, "network"],)
           for t in commute_tasks(others, departure) for k in [t[0]] if k not in found]
    planned = [t[:4] + (others.at[t[0][0], "network"],) for t in pending(plan) if t[0][0] not in commuting]
    settle(route(own + planned, router, net, pricing, workers, masks, what = "trips on their network"), "network_route", lambda key: key[0])

    ter = lambda tasks: [t for t in tasks if others.at[t[0][0], "network"] == "ter"]
    own = [t for t in own if t[0][0] not in found]
    planned = [t for t in planned if t[0][0] not in found]
    settle(route(ter(own + planned), router, net, pricing, workers, masks, what = "TER trips by park and ride",
                 reach = ((PARK_RIDE_M, PARK_RIDE_SPEED), (PARK_RIDE_EGRESS_M, PARK_RIDE_EGRESS_SPEED))),
           "park_and_ride", lambda key: key[0])

    stops = NearestStops(net, pricing)
    rows, whole = [], {}
    for k, row in others.iterrows():
        zone_cover, line_cover, method = found.get(k, ({}, {}, "none"))
        if not zone_cover and not line_cover:
            method = "none"
            for where, (x, y) in (("home_stop", (row["home_x"], row["home_y"])), ("destination_stop", (row["destination_x"], row["destination_y"]))):
                hit = stops.nearest(FALLBACK.get(row["network"], ()), x, y)
                if hit is not None:
                    family, key, held = hit
                    (line_cover if held is None else zone_cover)[key] = None if held is None else list(held)
                    method = where
                    break
        for key, held in zone_cover.items():
            if held:
                zone_cover[key], replaced = whole_network(held, key, pricing, all_zones_above)
                whole[key] = whole.get(key, 0) + replaced
        rows.append({"person_id": row["person_id"], "network": row["network"], "purpose": row["purpose"], "method": method,
                     "subscription_zones": as_text(zone_cover, ","), "subscription_lines": as_text(line_cover, "|"),
                     "subscription_product": row["network"], "lemanpass": "", "lemanpass_annual_chf": np.nan})
    parts.append(pd.DataFrame(rows, columns = columns))
    result = pd.concat(parts, ignore_index = True)
    if any(whole.values()):
        logger.info(f"French subscriptions with more than {all_zones_above} zones of a network, given the whole network: "
                    + ", ".join(f"{k} {n}" for k, n in sorted(whole.items()) if n))

    # The subscriptions still empty: for TER, the stretch most held from the station nearest the home; else those of a
    # holder of the same network commuting to the same area, else living nearby.

    result = copy_stations(result, agents, stops)
    result = copy_neighbours(result, agents, neighbour_m, neighbour_commuters)

    # The guesses that hold only networks of one zone: the whole network, whatever the commute.

    single = result["method"].isin(APPROXIMATE) & result["subscription_lines"].fillna("").eq("") & result["subscription_zones"].map(
        lambda text: bool(text) and all(len(pricing.network_zones.get(item.partition(":")[0], ())) == 1 for item in text.split(";")))
    result.loc[single, "method"] = "single_zone"

    # The lines with readable names, for people.

    result["subscription_lines_names"] = line_names(result["subscription_lines"], net, pricing, communes)
    logger.info("French subscriptions by network and method:\n" + result.groupby(["network", "method"]).size().to_string())
    return result


def plan_trips(activities, person_ids):
    """The PT trips of the plans of persons: person_id, trip (its index in the plan), origin_x, origin_y,
    destination_x, destination_y (LV95) and departure (seconds after midnight, NaN if unknown). A trip goes from an
    activity whose following_mode is pt to the next activity of the plan."""
    acts = activities.loc[activities["person_id"].isin(person_ids),
                          ["person_id", "activity_index", "end_time", "following_mode", "destination_x", "destination_y"]]
    acts = acts.sort_values(["person_id", "activity_index"])
    following = acts.groupby("person_id")[["destination_x", "destination_y"]].shift(-1)
    pt = acts["following_mode"].eq("pt").to_numpy() & following["destination_x"].notna().to_numpy()
    result = pd.DataFrame({"person_id": acts["person_id"].to_numpy()[pt], "trip": acts["activity_index"].to_numpy()[pt],
                           "origin_x": acts["destination_x"].to_numpy(float)[pt], "origin_y": acts["destination_y"].to_numpy(float)[pt],
                           "destination_x": following["destination_x"].to_numpy(float)[pt],
                           "destination_y": following["destination_y"].to_numpy(float)[pt],
                           "departure": pd.to_numeric(acts["end_time"], errors = "coerce").to_numpy(float)[pt]})
    moved = np.hypot(result["destination_x"] - result["origin_x"], result["destination_y"] - result["origin_y"]) >= 1.0
    return result[moved].reset_index(drop = True)


def plan_tasks(agents, trips, departure):
    """The tasks of route for the PT trips of the plans of agents (key: (agent index, trip)); departure for the
    trips without a time."""
    if trips is None or not len(trips):
        return []
    index = pd.Series(agents.index, index = agents["person_id"])
    todo = trips[trips["person_id"].isin(index.index)]
    times = [int(t) if np.isfinite(t) else departure for t in todo["departure"]]
    keys = [(int(index[p]), int(t)) for p, t in zip(todo["person_id"], todo["trip"])]
    return trip_tasks(keys, todo["origin_x"], todo["origin_y"], todo["destination_x"], todo["destination_y"], times)


def line_names(lines, net, pricing, communes = None):
    """The line subscriptions (subscription_lines) with readable names: the stop places of the fares by distance as
    their stop names, with the commune of the stop (communes: name and geometry, LV95) when another place has the same
    name; the labels of od_fares and "*" as they are."""
    fares = {f.name for f in pricing.distance_fares.fares} if pricing.distance_fares is not None else set()
    places = stop_places(net)
    index = {stop_id: s for s, stop_id in enumerate(net.stop_ids.astype(str))}
    keys = pd.Series([line_stop_key(n) for n in net.stop_names])
    ambiguous = set(keys[pd.Series(places).groupby(keys.to_numpy()).transform("nunique").to_numpy() > 1])
    held = sorted({p for text in lines.fillna("") for item in filter(None, text.split(";"))
                   for line, _, rest in [item.partition(":")] if line in fares for p in rest.split("|") if p in index})
    commune = {}
    if communes is not None and len(communes) and held:
        x, y = TO_LV95.transform(net.stop_lon[[index[p] for p in held]], net.stop_lat[[index[p] for p in held]])
        points = gpd.GeoDataFrame({"place": held}, geometry = gpd.points_from_xy(x, y), crs = 2056)
        hits = gpd.sjoin(points, communes[["name", "geometry"]].to_crs(2056), predicate = "within").drop_duplicates("place")
        commune = dict(zip(hits["place"], hits["name"]))

    def name(place):
        if place not in index:
            return place
        text = line_stop_key(net.stop_names[index[place]])
        town = line_stop_key(commune.get(place, ""))
        return f"{text} ({town})" if text in ambiguous and town and town.lower() not in text.lower() else text

    def readable(text):
        items = []
        for item in filter(None, str(text or "").split(";")):
            line, _, rest = item.partition(":")
            items.append(f"{line}:{'|'.join(name(p) for p in rest.split('|'))}" if line in fares and rest != "*" else item)
        return ";".join(items)

    return lines.fillna("").map(readable)


def copy_stations(result, agents, stops):
    """The TER subscriptions that hold nothing: the line subscriptions most held among the TER subscriptions found by
    routing (ROUTED, not a Léman Pass) whose stretch starts at the station nearest the home, at any distance; else whose
    stretch goes through it (method home_station). stops: the NearestStops."""
    is_ter = result["network"].eq("ter")
    held = (result["subscription_zones"].fillna("") != "") | (result["subscription_lines"].fillna("") != "")
    givers = result[is_ter & held & result["method"].isin(ROUTED) & result["subscription_product"].ne("Léman Pass")]
    starting, passing = {}, {}   # (fare, place) -> Counter of the subscription_lines
    for text in givers["subscription_lines"]:
        for item in text.split(";"):
            fare, _, rest = item.partition(":")
            places = rest.split("|")
            if rest == "*":
                continue
            starting.setdefault((fare, places[0]), Counter())[text] += 1
            for place in set(places):
                passing.setdefault((fare, place), Counter())[text] += 1
    receivers = result.index[is_ter & ~held]
    homes = agents.set_index("person_id")[["home_x", "home_y"]]
    result = result.copy()
    copied = 0
    for r in receivers:
        x, y = homes.loc[result.at[r, "person_id"]].to_numpy(float)
        hit = stops.nearest(("ter",), x, y, np.inf)
        if hit is None:
            continue
        _, fare, (place,) = hit
        counts = starting.get((fare, place)) or passing.get((fare, place))
        if counts:
            # the most held, ties by text for the same result at each run
            result.at[r, "subscription_lines"] = min(counts.items(), key = lambda item: (-item[1], item[0]))[0]
            result.at[r, "method"] = "home_station"
            copied += 1
    logger.info(f"TER subscriptions holding nothing: {len(receivers)}, {copied} given the stretch most held from the "
                f"station nearest the home")
    return result


def copy_neighbours(result, agents, max_m = NEIGHBOUR_M, commuters = True, destination_m = NEIGHBOUR_DESTINATION_M):
    """The subscriptions that hold nothing (method none) copied from another subscriber of the same network whose own
    subscription holds zones or lines and is not a Léman Pass (which depends on the commute of its holder to
    Switzerland). The copies are made from the subscriptions found before any copy.

    1. A subscriber with a destination copies the subscriber living nearest to it within max_m among those whose
       destination is within destination_m of its own (method neighbour_commute): the same commute, hence the same
       zones or line.
    2. The others look at the nearest other subscriber living within max_m, and only that one: when it holds nothing,
       the subscription stays empty rather than taking that of a subscriber farther away (method neighbour).

    commuters: also for the subscribers with a commute (else only for those without, in step 2 alone)."""
    if max_m <= 0:
        return result
    places = agents.set_index("person_id")[["home_x", "home_y", "destination_x", "destination_y"]].reindex(result["person_id"])
    xy = places[["home_x", "home_y"]].to_numpy(float)
    dxy = places[["destination_x", "destination_y"]].to_numpy(float)
    located = np.isfinite(xy).all(axis = 1)
    commuting = np.isfinite(dxy).all(axis = 1)
    held = (result["subscription_zones"].fillna("") != "") | (result["subscription_lines"].fillna("") != "")
    can_give = (held & result["subscription_product"].ne("Léman Pass") & result["method"].ne("home_station")).to_numpy()
    empty = (~held & (commuters | result["purpose"].eq("none"))).to_numpy() & located
    copied = ["subscription_zones", "subscription_lines"]
    result = result.copy()
    by_commute, found, nearest_empty = 0, 0, 0
    for network in result.loc[empty, "network"].unique():
        in_network = result["network"].eq(network).to_numpy() & located

        # 1. the nearest subscriber with a destination close to its own
        givers = np.flatnonzero(in_network & can_give & commuting)
        receivers = np.flatnonzero(empty & in_network & commuting)
        if len(givers) and len(receivers):
            near = cKDTree(dxy[givers]).query_ball_point(dxy[receivers], destination_m)
            for r, candidates in zip(receivers, near):
                candidates = givers[candidates]
                candidates = candidates[candidates != r]
                if not len(candidates):
                    continue
                distance = np.hypot(*(xy[candidates] - xy[r]).T)
                if distance.min() <= max_m:
                    source = candidates[int(np.argmin(distance))]
                    result.loc[result.index[r], copied] = result.loc[result.index[source], copied].to_numpy()
                    result.loc[result.index[r], "method"] = "neighbour_commute"
                    empty[r] = False
                    by_commute += 1

        # 2. the nearest other subscriber of the network: the nearest member, or the second one when the nearest is
        # the receiver itself (another member at the same home can come first); -1 beyond max_m
        members = np.flatnonzero(in_network)
        receivers = np.flatnonzero(empty & in_network)
        if len(members) < 2 or not len(receivers):
            continue
        distance, k = cKDTree(xy[members]).query(xy[receivers], k = 2, distance_upper_bound = max_m)
        padded = np.append(members, -1)
        first, second = padded[k[:, 0]], padded[k[:, 1]]
        nearest = np.where(first == receivers, second, first)

        ok = nearest >= 0
        ok[ok] = can_give[nearest[ok]]
        nearest_empty += int(((nearest >= 0) & ~ok).sum())
        rows, sources = result.index[receivers[ok]], result.index[nearest[ok]]
        result.loc[rows, copied] = result.loc[sources, copied].to_numpy()
        result.loc[rows, "method"] = "neighbour"
        found += int(ok.sum())
    logger.info(f"French subscriptions holding nothing: {int(held.eq(False).sum())}, {by_commute} copied from a subscriber of "
                f"their network commuting within {destination_m / 1000:g} km of their destination, {found} from the nearest "
                f"subscriber of their network within {max_m / 1000:g} km, {nearest_empty} left empty as that subscriber "
                f"holds nothing (or a Léman Pass)")
    return result


def _as_verbund(agents, zones, router, net, pricing, departure, seed, workers, lemanpass, all_zones_above = ALL_ZONES_ABOVE):
    """The agents as Verbundabos (verbund.verbund_zones), in the columns of assign."""
    persons = agents.assign(pt_subscription = VERBUND_CODES[0])
    places = {purpose: _points(agents[agents["purpose"] == purpose]) for purpose in ("work", "education")}
    result = verbund_zones(persons, places["work"], places["education"], zones, router, net, pricing, departure,
                           seed = seed, workers = workers, lemanpass = lemanpass, all_zones_above = all_zones_above)
    result = result.merge(agents[["person_id", "network"]], on = "person_id")
    return pd.DataFrame({"person_id": result["person_id"], "network": result["network"], "purpose": result["purpose"],
                         "method": result["method"], "subscription_zones": result["verbund_zones"], "subscription_lines": "",
                         "subscription_product": np.where(result["subscription"] == "Léman Pass", "Léman Pass", result["network"]),
                         "lemanpass": result["lemanpass"], "lemanpass_annual_chf": result["lemanpass_annual_chf"]})


def _points(agents):
    """The destinations of agents as a GeoDataFrame (person_id, geometry in LV95), as the work and education places."""
    return gpd.GeoDataFrame({"person_id": agents["person_id"].to_numpy()}, crs = 2056,
                            geometry = gpd.points_from_xy(agents["destination_x"], agents["destination_y"]))
