"""Audit artificial connectors in the mapped timetable without loading the road graph."""
import csv
import math

from lxml import etree
from xopen import xopen

from matsim.config.tools import resolve_output_file


def _elements(path, tags):
    with xopen(resolve_output_file(path), "rb") as stream:
        for _, element in etree.iterparse(stream, events=("end",), tag=tags, no_network=True, resolve_entities=False):
            yield element
            element.clear()
            while element.getprevious() is not None:
                del element.getparent()[0]


def _seconds(offset):
    if not offset or offset == "undefined":
        return None
    if ":" not in offset:
        return float(offset)
    h, m, s = offset.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _segments(route, facilities):
    """Yield the calls bounding each traversal, including repeated visits to the same facility."""
    calls = route.findall("routeProfile/stop")
    links = [link.get("refId") for link in route.iterfind("route/link")]
    if len(calls) < 2 or not links:
        return
    previous = calls[0]
    index = 0
    # Stop offsets refer to the end of a link. A vehicle starts at its first stop.
    for current in calls[1:]:
        target = facilities.get(current.get("refId"))
        start = index + 1
        if previous.get("refId") == current.get("refId") or links[index] != target:
            try:
                index = links.index(target, start)
            except ValueError:
                yield None, None, None, links[start:]
                return
        if index >= start:
            departure = _seconds(previous.get("departureOffset"))
            if departure is None and previous is calls[0]:
                departure = 0
            arrival = _seconds(current.get("arrivalOffset"))
            gap = None if arrival is None or departure is None else arrival - departure
            yield previous.get("refId"), current.get("refId"), gap, links[start:index + 1]
        previous = current
    if index + 1 < len(links):
        yield None, None, None, links[index + 1:]


def write_reports(network_path, schedule_path, folder):
    """One row per suspect connector traversal per route. Free-flow times exclude congestion and dwell."""
    connectors = {}
    for element in _elements(network_path, ("node", "link")):
        if element.tag != "link":
            continue
        modes = element.get("modes", "").split(",")
        if "artificial" in modes and "stopFacilityLink" not in modes:
            connectors[element.get("id")] = (float(element.get("length")), float(element.get("freespeed")))

    facilities = {}
    locations = {}
    flagged = set()
    conflicts = 0
    with (open(folder / "artificial_pt_links.csv", "w", newline="", encoding="utf-8") as output,
          open(folder / "pt_schedule_conflicts.csv", "w", newline="", encoding="utf-8") as issues):
        timing = csv.writer(issues)
        timing.writerow(["line_id", "line_name", "mode", "route_id", "from_stop", "to_stop",
                         "scheduled_gap_s", "departures", "straight_line_m", "artificial_links"])
        writer = csv.writer(output)
        writer.writerow(["link_id", "length_m", "freespeed_m_s", "line_id", "line_name", "mode", "route_id",
                         "from_stop", "to_stop", "scheduled_gap_s", "departures", "free_flow_s",
                         "free_flow_vehicle_hours", "reason"])
        for element in _elements(schedule_path, ("stopFacility", "relation", "transitRoute")):
            if element.tag == "stopFacility":
                facilities[element.get("id")] = element.get("linkRefId")
                locations[element.get("id")] = (float(element.get("x")), float(element.get("y")))
            if element.tag != "transitRoute":
                continue
            line = element.getparent()
            count = len(element.findall("departures/departure"))
            for origin, destination, gap, links in _segments(element, facilities):
                # A successful road match can still leave an impossible timetable.
                bad_time = gap is None or not math.isfinite(gap) or gap <= 0
                if origin is not None and bad_time:
                    distance = math.dist(locations[origin], locations[destination])
                    if distance > 0:
                        timing.writerow([line.get("id"), line.get("name"), element.findtext("transportMode"),
                                         element.get("id"), origin, destination, gap, count, round(distance, 2),
                                         sum(link in connectors for link in links)])
                        conflicts += 1
                for link in links:
                    if link not in connectors:
                        continue
                    length, speed = connectors[link]
                    if origin is None:
                        reason = "unmatched stop sequence"
                    elif bad_time:
                        reason = "missing or non-positive scheduled time"
                    elif speed <= 1:
                        reason = "speed at or below 1 m/s"
                    else:
                        continue
                    seconds = length / speed if speed > 0 else None
                    flagged.add(link)
                    writer.writerow([link, length, speed, line.get("id"), line.get("name"), element.findtext("transportMode"),
                                     element.get("id"), origin, destination, gap, count,
                                     round(seconds, 3) if seconds is not None else None,
                                     round(seconds * count / 3600, 4) if seconds is not None else None, reason])
    return len(flagged), conflicts
