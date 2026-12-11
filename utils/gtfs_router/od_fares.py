"""Fares by origin and destination on a line: the price of a ride is read from a table of its line, by the stops where
it boards and alights, rather than from the zones it crosses (pricing.Pricing).

Some coach lines are priced this way (the cars Région Haute-Savoie and line 271: gtfs_router.haute_savoie). Their stops are grouped
under the labels of the fare grid of their line (all the stops of a town), and the grid gives the fare class of each
pair of labels, and its price. Each ride of these lines is a ticket of its own, at the full price (no half fare with the
Swiss card, no 1st class), or at the child price up to the childAgeMax of the line where the class has one. Rides on the same
line one after the other (a change between two copies of the line in the feed) are one ticket, from the first boarding to
the last alighting. A ride whose stops or pair of labels the table does not have is priced as usual.

The inputs, in the pricing folder (written by haute_savoie.write_inputs):
- pricingDescription.xml: the prices, in CHF, as <odFares> elements (one per line, with its ticket name and the highest
  age of the child price), each with the prices of its fare classes (the ticket of a class, if given, instead of the
  line's: a SIBRA ticket within Grand Annecy):

      <odFares line="Y02" ticket="Cars Région Y02" childAgeMax="9">
          <fareClass id="zone1" price="1.60" childPrice="0.75"/>
      </odFares>

- od_fares.csv: line, from_label, to_label, fare_class: the class of each pair of labels, both ways;
- od_stops.csv: route_id, line, stop_id, label: the label of each stop of each route of the lines. A line priced the
  same everywhere has the label "*" for all its stops.
"""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import pandas as pd

STOPS_FILE, FARES_FILE, DESCRIPTION_FILE = "od_stops.csv", "od_fares.csv", "pricingDescription.xml"
ANY = "*"   # the label of all the stops of a line with a single price


@dataclass(frozen = True)
class OdFare:
    """The fare of a pair of labels of a line."""
    fare_class: str
    ticket: str            # the name of the ticket in the price breakdown
    price: float           # CHF
    child_price: float     # CHF, NaN: no child price


class OdFares:
    """The fares by origin and destination of the lines of od_stops.csv, od_fares.csv and the <odFares> of
    pricingDescription.xml."""

    def __init__(self, stops, cells, classes):
        """stops, cells: the DataFrames of od_stops.csv and od_fares.csv; classes: {line: (child_age_max, {class id:
        OdFare})}, the <odFares> of pricingDescription.xml (read_classes). The pairs whose class has no price are left
        out (priced as usual)."""
        self.line_of = dict(zip(stops["route_id"], stops["line"]))
        self.label_of = {(r, s): label for r, s, label in zip(stops["route_id"], stops["stop_id"], stops["label"])}
        self.child_age_max = {line: age for line, (age, _) in classes.items()}
        self.fares = {}
        for line, a, b, c in zip(cells["line"], cells["from_label"], cells["to_label"], cells["fare_class"]):
            fare = classes.get(line, (None, {}))[1].get(c)
            if fare is not None:
                self.fares[(line, a, b)] = fare

    @staticmethod
    def read_classes(path):
        """The <odFares> of a pricing description: {line: (child_age_max, {class id: OdFare})}."""
        classes = {}
        for element in ET.parse(path).getroot().findall("odFares"):
            ticket = element.get("ticket")
            own = {}
            for c in element.findall("fareClass"):
                child = c.get("childPrice")
                own[c.get("id")] = OdFare(c.get("id"), c.get("ticket") or ticket, float(c.get("price")),
                                          float(child) if child else float("nan"))
            classes[element.get("line")] = (int(element.get("childAgeMax", "-1")), own)
        return classes

    @classmethod
    def load(cls, folder):
        """The OdFares of a pricing folder, or None without its files or without any <odFares>."""
        paths = [os.path.join(folder, name) for name in (STOPS_FILE, FARES_FILE, DESCRIPTION_FILE)]
        if not all(os.path.exists(p) for p in paths):
            return None
        classes = cls.read_classes(paths[2])
        if not classes:
            return None
        stops = pd.read_csv(paths[0], dtype = str, keep_default_na = False)
        cells = pd.read_csv(paths[1], dtype = str, keep_default_na = False)
        return cls(stops, cells, classes)

    def labels(self, network, ride):
        """(line, the label where a ride of the router boards, where it alights), or None if it is not on these lines or
        its stops have no label."""
        route_id = network.routes["route_id"].iat[network.trip_route[ride.trip]]
        line = self.line_of.get(route_id)
        if line is None:
            return None
        a = self.label_of.get((route_id, str(network.stop_ids[ride.stops[0]])))
        b = self.label_of.get((route_id, str(network.stop_ids[ride.stops[-1]])))
        return (line, a, b) if a is not None and b is not None else None

    def _price(self, line, fare, age):
        child = age <= self.child_age_max.get(line, -1) and fare.child_price == fare.child_price
        return fare.ticket, fare.child_price if child else fare.price

    def prices(self, network, rides, age, priced = None):
        """The tickets of the rides of a journey on these lines: {index of the first ride: (ticket, price in CHF)} and the
        indices of all the rides they cover. Consecutive rides on the same line are one ticket. priced(k): whether ride k
        is to be paid (default: all)."""
        found = [self.labels(network, r) if priced is None or priced(k) else None for k, r in enumerate(rides)]
        tickets, covered, k = {}, set(), 0
        while k < len(found):
            if found[k] is None:
                k += 1
                continue
            line, a, b = found[k]
            end = k
            while end + 1 < len(found) and found[end + 1] is not None and found[end + 1][0] == line:
                end += 1
                b = found[end][2]
            fare = self.fares.get((line, a, b))
            if fare is not None:
                tickets[k] = self._price(line, fare, age)
                covered.update(range(k, end + 1))
            k = end + 1
        return tickets, covered
