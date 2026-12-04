"""Keep the measured reference routes when balancing duplicates whole journeys."""
import csv
import gzip
import json
from pathlib import Path

from lxml import etree
from matsim.simulation.border_endpoints import _seconds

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
        for index, act in enumerate(person.findall("plan/activity")[:-1]):
            if act.get("end_time") is not None:
                departures[person.get("id"), index] = _seconds(act.get("end_time"))
    target = directory / "reference_routes.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for person in elements(directory / "routed_population.xml.gz", "person"):
            pid = person.get("id")
            plan = person.find("plan")
            acts = plan.findall("activity")
            legs = plan.findall("leg")
            if len(legs) != len(acts)-1:
                raise ValueError("Reference road routing must retain one leg per activity pair")
            for index, leg in enumerate(legs):
                if leg.get("mode") != "car":
                    continue
                route = leg.find("route")
                if route is None or route.get("type") != "links":
                    raise ValueError(f"Missing routed car path for {pid}/{index}")
                sequence = (route.text or "").split()
                start, end = route.get("start_link"), route.get("end_link")
                if not sequence or sequence[0] != start:
                    sequence.insert(0, start)
                if sequence[-1] != end:
                    sequence.append(end)
                # MATSim may serialize the same endpoint twice for a zero-
                # intermediate-link route; ReusableRoute represents it once.
                if start == end and sequence == [start, start]:
                    sequence = [start]
                departure = departures[pid, index]
                travel_time = _seconds(leg.get("trav_time"))
                distance = float(route.get("distance"))
                itinerary = dict(version=1, mode="car", departureTime=departure, parts=[
                    dict(kind="leg", mode="car", routingMode="car", departureTime=departure,
                         travelTime=travel_time,
                         route=dict(type="links", startLink=start, endLink=end, description=" ".join(sequence),
                                    distance=distance, travelTime=_seconds(route.get("trav_time", leg.get("trav_time"))),
                                    links=sequence))])
                origin, destination = (locations[act.get("facility")] for act in (acts[index], acts[index+1]))
                for new in copies.get(pid, [pid]):
                    writer.writerow(dict(person_id=new, trip_index=index, mode="car", origin_x=origin[0], origin_y=origin[1],
                                         destination_x=destination[0], destination_y=destination[1], departure_time=departure,
                                         travel_time=travel_time, travel_distance=distance,
                                         route=json.dumps(itinerary, separators=(",", ":"), allow_nan=False)))
    return str(target)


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
