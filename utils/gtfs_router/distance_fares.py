"""Fares by distance: the price of a ride is a function of its length (network_km), for the rides that no fare network
prices well: the TER trains in France and the coaches priced as them (cars Région Express, the X lines).

Each fare is a <distanceFare> element of pricingDescription.xml (written by scripts/fit_ter_prices.py, from prices found
for some trips: data/ter_requests.csv, data/unpriced_ter_requests.csv):

    <distanceFare name="TER" ticket="TER">
        <appliesTo mode="rail" agencies="SNCF VOYAGEURS; ..." box="3.5, 44.0, 7.2, 47.3"/>
        <flatRatePrice value="0.819"/>
        <pricePerKM value="0.2415"/>
        <power2Factor value="-0.00039"/>
        <maximumDistance value="200"/>
        <childPrice age_max="11" factor="0.5"/>
    </distanceFare>
    <distanceFare name="CarsRegionExpress" ticket="Cars Région Express">
        <appliesTo routes="^X\\d" box="3.5, 44.0, 7.2, 47.3"/>
        <flatRatePrice value="0.913"/>
        <pricePerKM value="0.1616"/>
    </distanceFare>

as <distanceBasedDefault>: price (CHF) = flatRatePrice + pricePerKM × km + power2Factor × km², with km the network
distance (at most maximumDistance; power2Factor, maximumDistance and childPrice are optional). A ride has a fare if all
its stops are in box (lon min, lat min, lon max, lat max) and none in Switzerland, and its route matches <appliesTo>:
its name matches the regular expression routes, or its mode is mode and its agency (name) is one of agencies. The first
fare that matches is used (the coaches before the trains).

Rides with a fare one after the other are one ticket, priced on their total distance: by the fare of the trains if one
of them is a train (a TER ticket with a coach part), else by the fare of the coaches (the "illico AUTOCARS" reduction:
coaches only). Up to the age_max of <childPrice> (from 6: the younger travel free everywhere), the price is times its factor. No
half fare with the Swiss card, no 1st class.
"""
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

TRAIN_MODE = "rail"


@dataclass(frozen = True)
class DistanceFare:
    """A fare by distance: see the module."""
    name: str
    ticket: str
    a: float
    b: float
    c: float = 0.0
    max_km: float = float("inf")
    routes: str = None          # regular expression on the name of the route
    mode: str = None
    agencies: frozenset = frozenset()
    box: tuple = None           # (lon min, lat min, lon max, lat max)
    child_age_max: int = -1
    child_factor: float = 1.0

    def price(self, km, age):
        km = min(km, self.max_km)
        price = self.a + self.b * km + self.c * km * km
        if age <= self.child_age_max:
            price *= self.child_factor
        return round(price, 2)

    def matches(self, name, mode, agency):
        if self.routes is not None:
            return re.search(self.routes, name) is not None
        return mode == self.mode and agency in self.agencies


class DistanceFares:
    """The <distanceFare> of a pricing description."""

    def __init__(self, fares):
        self.fares = list(fares)

    @classmethod
    def read(cls, path):
        """The DistanceFares of pricingDescription.xml, or None if it has none."""
        fares = []
        for e in ET.parse(path).getroot().findall("distanceFare"):
            value = lambda tag, default = None: float(e.find(tag).get("value")) if e.find(tag) is not None else default
            scope = e.find("appliesTo")
            box = tuple(float(v) for v in scope.get("box").split(",")) if scope.get("box") else None
            agencies = frozenset(a.strip() for a in scope.get("agencies", "").split(";") if a.strip())
            child = e.find("childPrice")
            fares.append(DistanceFare(e.get("name"), e.get("ticket") or e.get("name"), value("flatRatePrice"), value("pricePerKM"),
                                      value("power2Factor", 0.0), value("maximumDistance", float("inf")), scope.get("routes"),
                                      scope.get("mode"), agencies, box,
                                      int(child.get("age_max")) if child is not None else -1,
                                      float(child.get("factor")) if child is not None else 1.0))
        return cls(fares) if fares else None

    def fare(self, network, ride, whole):
        """The DistanceFare of a ride of the router (whole: its RideZones), or None."""
        if whole.in_switzerland:   # a stop in Switzerland: the Swiss fares, the Léman Pass
            return None
        route = network.trip_route[ride.trip]
        name, mode, agency = (str(network.routes[c].iat[route]) for c in ("name", "mode", "agency"))
        lat, lon = network.stop_lat[ride.stops], network.stop_lon[ride.stops]
        for fare in self.fares:
            if fare.box is not None and not ((lon >= fare.box[0]) & (lat >= fare.box[1]) & (lon <= fare.box[2]) & (lat <= fare.box[3])).all():
                continue
            if fare.matches(name, mode, agency):
                return fare
        return None

    def prices(self, network, rides, wholes, age, priced = None):
        """The tickets of the rides of a journey with a fare by distance: {index of the first ride: (ticket, price CHF)}
        and the indices of all the rides they cover (see the module). wholes: the RideZones of the rides; priced(k):
        whether ride k is to be paid (default: all)."""
        found = [self.fare(network, r, w) if priced is None or priced(k) else None for k, (r, w) in enumerate(zip(rides, wholes))]
        tickets, covered, k = {}, set(), 0
        while k < len(found):
            if found[k] is None:
                k += 1
                continue
            end = k
            while end + 1 < len(found) and found[end + 1] is not None:
                end += 1
            group = found[k:end + 1]
            fare = next((f for f, r in zip(group, rides[k:end + 1])
                         if str(network.routes["mode"].iat[network.trip_route[r.trip]]) == TRAIN_MODE), group[0])
            km = sum(w.network_km for w in wholes[k:end + 1])
            tickets[k] = (fare.ticket, fare.price(km, age))
            covered.update(range(k, end + 1))
            k = end + 1
        return tickets, covered
