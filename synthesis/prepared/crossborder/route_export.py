"""Keep the measured reference routes when balancing duplicates whole journeys."""
import csv
import gzip
import json
from pathlib import Path

from lxml import etree
from synthesis.prepared.crossborder.endpoints import _seconds

FIELDS = ("person_id", "trip_index", "mode", "origin_x", "origin_y", "destination_x", "destination_y",
          "departure_time", "travel_time", "travel_distance", "route")


def elements(path, tag):
    with gzip.open(path, "rb") as stream:
        for _, item in etree.iterparse(stream, events=("end",), tag=tag):
            yield item
            item.clear()
            while item.getprevious() is not None:
                del item.getparent()[0]


def export_routes(directory, copies):
    directory = Path(directory)
    locations = {item.get("id"): (float(item.get("x")), float(item.get("y")))
                 for item in elements(directory / "facilities.xml.gz", "facility")}
    # Java's generic XML writer rounds times. Import validation must use the
    # original precise planned departures, which final preparation restores.
    departures = {}
    for person in elements(directory / "population.xml.gz", "person"):
        for index, act in enumerate(a for a in person.findall("plan/activity") if not a.get("type", "").endswith(" interaction")):
            # Only departures from original activities define trip indices.
            if act.get("end_time") is not None:
                departures[person.get("id"), index] = _seconds(act.get("end_time"))
    target = directory / "reference_routes.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for person in elements(directory / "routed_population.xml.gz", "person"):
            pid = person.get("id")
            plan = person.find("plan")
            for index, (origin_act, destination_act, elements_) in enumerate(trips(plan)):
                legs = [item for item in elements_ if item.tag == "leg"]
                if not any(leg.get("mode") == "car" for leg in legs):
                    continue
                departure = departures[pid, index]
                parts = [route_part(item) for item in elements_]
                first_departure = parts[0]["departureTime"]
                shift = departure - first_departure
                travel_time = parts[-1]["departureTime"] + parts[-1]["travelTime"] - first_departure
                distance = sum(part["route"]["distance"] for part in parts if part["kind"] == "leg")
                for part in parts:
                    for field in ("departureTime", "startTime", "endTime"):
                        if part.get(field) is not None:
                            part[field] += shift
                itinerary = dict(version=1, mode="car", departureTime=departure, parts=parts)
                origin, destination = (activity_location(act, locations) for act in (origin_act, destination_act))
                for new in copies.get(pid, [pid]):
                    writer.writerow(dict(person_id=new, trip_index=index, mode="car", origin_x=origin[0], origin_y=origin[1],
                                         destination_x=destination[0], destination_y=destination[1], departure_time=departure,
                                         travel_time=travel_time, travel_distance=distance,
                                         route=json.dumps(itinerary, separators=(",", ":"), allow_nan=False)))
    return str(target)


def trips(plan):
    """Group access/egress legs and stage activities between real activities."""
    if plan is None:
        raise ValueError("Reference population needs a selected plan")
    origin, parts = None, []
    for item in plan:
        if item.tag == "activity" and not item.get("type", "").endswith(" interaction"):
            if origin is not None:
                if not parts or parts[0].tag != "leg" or parts[-1].tag != "leg":
                    raise ValueError("Reference trip must start and end with a leg")
                yield origin, item, parts
            origin, parts = item, []
        elif item.tag in {"leg", "activity"} and origin is not None:
            parts.append(item)


def activity_location(activity, locations):
    facility = activity.get("facility")
    if facility in locations:
        return locations[facility]
    return float(activity.get("x")), float(activity.get("y"))


def route_part(item):
    """Match the runtime's ReusableRoute v1 leg and stage-activity schema."""
    if item.tag == "activity":
        part = dict(kind="activity", mode=item.get("type"), link=item.get("link"), facility=item.get("facility"))
        for field, attribute, convert in (("x", "x", float), ("y", "y", float),
                ("startTime", "start_time", _seconds), ("endTime", "end_time", _seconds),
                ("maximumDuration", "max_dur", _seconds)):
            value = item.get(attribute)
            if value not in (None, "undefined"):
                part[field] = convert(value)
        return part
    route = item.find("route")
    if route is None:
        raise ValueError("Missing route on reference trip leg")
    sequence = None
    start, end = route.get("start_link"), route.get("end_link")
    if route.get("type") == "links":
        sequence = (route.text or "").split()
        if not sequence or sequence[0] != start:
            sequence.insert(0, start)
        if sequence[-1] != end:
            sequence.append(end)
        if start == end and sequence == [start, start]:
            sequence = [start]
    travel_time = _seconds(item.get("trav_time"))
    return dict(kind="leg", mode=item.get("mode"),
                routingMode=item.findtext("attributes/attribute[@name='routingMode']") or "car",
                departureTime=_seconds(item.get("dep_time")), travelTime=travel_time,
                route=dict(type=route.get("type"), startLink=start, endLink=end,
                           description=" ".join(sequence) if sequence is not None else (route.text or ""),
                           distance=float(route.get("distance")),
                           travelTime=_seconds(route.get("trav_time", item.get("trav_time"))), links=sequence))


def merge_routes(shared, mode_choice, target):
    """Shared fixed-demand paths take precedence over later route probes."""
    import polars as pl
    if not mode_choice:
        return shared
    schema = {"person_id": pl.String, "trip_index": pl.Int64, "mode": pl.String, "route": pl.String}
    fixed = pl.scan_csv(shared, schema_overrides=schema)
    other = pl.scan_csv(mode_choice, schema_overrides=schema)
    other = other.join(fixed.select("person_id", "trip_index"), on=["person_id", "trip_index"], how="anti")
    pl.concat([fixed, other.select(FIELDS)], how="vertical_relaxed").sink_csv(target)
    return str(target)
