"""Restore shared link/terminal fields after MATSim's generic facility placement.

This writes existing prepared values; it never chooses crossings, changes demand
weights, or recomputes a correction. Java's generic writer rounds planned times,
so corrected terminal times must be restored before final population routing.
"""
import gzip
import os
import pandas as pd
from lxml import etree


def restore_population(path, facility_links, population, *, facilities_path, freight_endpoints=None):
    freight_endpoints = {} if freight_endpoints is None else freight_endpoints
    changes = {}
    background = {}
    if population is not None:
        frame = population.activities
        if "crossborder_corrected" in frame:
            frame = frame.loc[frame.crossborder_corrected.fillna(False)]
            for pid, rows in frame.groupby("person_id", sort=False):
                changes[str(pid)] = rows.set_index("activity_index").to_dict("index")
        frame = population.background_crossings
        if frame is not None and "crossborder_corrected" in frame:
            frame = frame.loc[frame.crossborder_corrected.fillna(False)]
            background = frame.set_index("agent_id").to_dict("index")

    # Use the exported facility coordinates, whose XML precision can differ
    # from the stored geometry. MATSim requires exact coordinate equality.
    identifiers = {str(row["destination_id"]) for rows in changes.values() for row in rows.values()}
    identifiers.update(str(row["border_facility"]) for row in background.values())
    identifiers.update(str(row[end + "_facility_id"]) for row in freight_endpoints.values()
                       for end in ("origin", "destination"))
    coordinates = _facility_coordinates(facilities_path, identifiers)

    temporary = str(path) + ".shared.tmp"
    with gzip.open(path, "rb") as source, gzip.open(temporary, "wb", compresslevel=1) as target:
        parser = etree.iterparse(source, events=("start", "end"), no_network=True, resolve_entities=False)
        _, root = next(parser)
        with etree.xmlfile(target, encoding="utf-8") as writer:
            writer.write_declaration()
            if root.getroottree().docinfo.doctype:
                writer.write_doctype(root.getroottree().docinfo.doctype)
            with writer.element(root.tag, dict(root.attrib)):
                for event, person in parser:
                    if event != "end" or person.getparent() is not root:
                        continue
                    if person.tag == "person":
                        pid = person.get("id")
                        plan = person.find("plan")
                        if plan is not None and pid in freight_endpoints:
                            row = freight_endpoints[pid]
                            acts = plan.findall("activity")
                            if len(acts) != 2:
                                raise ValueError(f"Expected one commercial trip for {pid}")
                            for act, end in zip(acts, ("origin", "destination")):
                                act.set("facility", str(row[end + "_facility_id"]))
                                act.set("link", str(row[end + "_link_id"]))
                            for leg in plan.findall("leg"):
                                for route in leg.findall("route"):
                                    leg.remove(route)
                        if plan is not None and pid in changes:
                            acts, legs = plan.findall("activity"), plan.findall("leg")
                            for index, row in changes[pid].items():
                                act = acts[int(index)]
                                act.set("facility", str(row["destination_id"]))
                                act.set("link", facility_links.get(str(row["destination_id"]), str(row["link_id"])))
                                act.attrib.pop("max_dur", None)
                                for name in ("start_time", "end_time"):
                                    if pd.notna(row[name]):
                                        act.set(name, str(row[name]))
                                if int(index) in (0, len(acts)-1) and legs:
                                    leg = legs[0] if int(index)==0 else legs[-1]
                                    leg.attrib.pop("trav_time", None)
                                    for route in leg.findall("route"):
                                        leg.remove(route)
                                    if int(index) == 0:
                                        leg.set("dep_time", str(row["end_time"]))
                        if plan is not None and pid in background:
                            row = background[pid]
                            for act in plan.findall("activity"):
                                if act.get("type")=="border":
                                    act.set("facility", str(row["border_facility"]))
                        for act in person.iter("activity"):
                            facility = act.get("facility")
                            link = facility_links.get(facility)
                            if link is not None:
                                act.set("link", link)
                            if facility in coordinates:
                                x, y = coordinates[facility]
                                act.set("x", x)
                                act.set("y", y)
                    writer.write(person)
                    person.clear()
                    while person.getprevious() is not None:
                        del root[0]
    os.replace(temporary, path)


def _facility_coordinates(path, identifiers):
    """Read only restored facilities into memory, preserving serialized values."""
    coordinates = {}
    if not identifiers:
        return coordinates
    with gzip.open(path, "rb") as stream:
        for _, facility in etree.iterparse(stream, events=("end",), tag="facility",
                                           no_network=True, resolve_entities=False):
            identifier = facility.get("id")
            if identifier in identifiers:
                coordinates[identifier] = facility.attrib["x"], facility.attrib["y"]
            facility.clear()
            while facility.getprevious() is not None:
                del facility.getparent()[0]
    missing = identifiers - coordinates.keys()
    if missing:
        raise ValueError(f"Missing facilities for restored activities: {sorted(missing)[:10]}")
    return coordinates
