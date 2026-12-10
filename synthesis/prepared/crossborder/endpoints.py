"""Truncate foreign approaches with source/sink facilities on directed roads."""
import gzip
import math
import os

import numpy as np
import pandas as pd
import shapely
from lxml import etree as ET


def select_visitors(destinations, original_population, generated_population, through_crossings=None):
    """Recover survey IDs from the existing, order-preserving ID renumbering."""
    # generate_cross_border_traffic copies population rows without reordering and
    # replaces their IDs. Check that contract instead of guessing an ID offset.
    old = original_population.reset_index(drop=True)
    new = generated_population.reset_index(drop=True)
    if len(old) != len(new) or not old.mz_person_id.equals(new.mz_person_id):
        raise ValueError("Cross-border population order changed during ID renumbering.")
    for column in ["home_x", "home_y", "age", "sex"]:
        if not old[column].equals(new[column]):
            raise ValueError("Cross-border population alignment changed: " + column)
    if not old.person_id.is_unique or not new.person_id.is_unique:
        raise ValueError("Cross-border person identifiers must be unique.")
    mapping = pd.DataFrame({"cross_border_person_id": old.person_id,
                            "person_id": new.person_id.astype(str)})
    selected = destinations.loc[
        destinations.label.isin(["From-To", "Through"]) & destinations.trip_mode.eq("car"),
        ["cross_border_person_id", "label", "entry_interview_point_id", "exit_interview_point_id"],
    ]
    selected = selected.copy()
    selected["exit_source"] = "visitor_assigned"
    selected["inferred_exit_link"] = None
    transit = selected.label.eq("Through")
    if transit.any():
        if through_crossings is None:
            raise ValueError("Transit boundary endpoints require through-crossing assignments.")
        crossings = through_crossings.set_index("cross_border_person_id")
        ids = selected.loc[transit, "cross_border_person_id"]
        selected.loc[transit, "exit_source"] = ids.map(crossings.exit_source).to_numpy()
        # destinations defaults to the entry's exit facility when no reported
        # exit exists. Never mistake that fallback for an assigned transit exit.
        selected.loc[transit, "exit_interview_point_id"] = ids.map(crossings.exit_facility_id).to_numpy()
        inferred = transit & selected.exit_interview_point_id.isna()
        selected.loc[inferred, "inferred_exit_link"] = selected.loc[
            inferred, "cross_border_person_id"].map(crossings.route_exit_link_id)
    return selected.merge(mapping, on="cross_border_person_id", validate="one_to_one")


def make_endpoint(direction, link, nodes, geometry):
    """Place a source/sink one metre right of a real directed link's midpoint."""
    if direction not in ("in", "out"):
        raise ValueError(f"Unknown boundary direction {direction}")
    start = nodes.loc[link.from_node, ["x", "y"]].to_numpy(float)
    end = nodes.loc[link.to_node, ["x", "y"]].to_numpy(float)
    if geometry is None:
        geometry = shapely.LineString([start, end])
    coordinates = np.asarray(geometry.coords)[:, :2]
    if np.linalg.norm(coordinates[0] - start) > .1 or np.linalg.norm(coordinates[-1] - end) > .1:
        raise ValueError(f"Geometry direction differs from boundary link {link.link_id}")
    lengths = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
    if not np.isfinite(lengths).all() or lengths.sum() <= 0:
        raise ValueError(f"Degenerate boundary link geometry {link.link_id}")
    # A proper offset handles a midpoint at a bend: a tangent shift there can
    # end up closer than one metre to the adjacent road segment.
    right = geometry.offset_curve(-1.0, join_style="mitre")
    if right.is_empty:
        raise ValueError(f"Cannot offset boundary link {link.link_id} to its right")
    point = np.asarray(shapely.shortest_line(geometry.interpolate(lengths.sum() / 2), right).coords[-1])
    if not math.isclose(geometry.distance(shapely.Point(point)), 1.0, abs_tol=1e-6):
        raise ValueError(f"Invalid right-side offset for boundary link {link.link_id}")
    identifier = f"borderEndpoint:{direction}:{link.link_id}:facility"
    return dict(facility_id=identifier, link_id=str(link.link_id), reference_link=str(link.link_id),
                direction=direction, x=float(point[0]), y=float(point[1]))


def create_endpoints(network, border_links, selected, border):
    """Choose real exterior approaches, keeping counted crossings inside routes."""
    from matsim.scenario.network.utils.link_geometry import GEOMETRY_COLUMN
    from matsim.scenario.network.utils.connectivity import turn_restrictions

    keys = {(direction, str(border_links[facility]))
            for direction, column in (('in', 'entry_interview_point_id'), ('out', 'exit_interview_point_id'))
            for facility in selected[column].dropna()}
    keys.update(('out', str(value)) for value in selected.inferred_exit_link.dropna())
    links = network.links.set_index('link_id', drop=False)
    nodes = network.nodes.set_index('node_id')
    for _, identifier in keys:
        if identifier not in links.index or 'car' not in links.loc[identifier, 'modes'].split(','):
            raise ValueError(f'Boundary facility references absent car link {identifier}')
    car = network.links.loc[network.links.modes.str.split(',').map(lambda modes: 'car' in modes)]
    incoming_nodes = {links.loc[identifier, 'from_node'] for direction, identifier in keys if direction == 'in'}
    outgoing_nodes = {links.loc[identifier, 'to_node'] for direction, identifier in keys if direction == 'out'}
    nearby = car.loc[car.to_node.isin(incoming_nodes) | car.from_node.isin(outgoing_nodes)]
    restrictions = network.link_attrs.loc[network.link_attrs.name.eq('disallowedNextLinks')]
    bans = {str(row.link_id): turn_restrictions({'disallowedNextLinks': row.value})
            for row in restrictions.itertuples(index=False)}
    nearby_nodes = nodes.loc[pd.unique(pd.concat([nearby.from_node, nearby.to_node]))]
    outside = pd.Series(~shapely.covers(border, shapely.points(nearby_nodes.x, nearby_nodes.y)), index=nearby_nodes.index)
    nearby = nearby.loc[nearby.from_node.map(outside) & nearby.to_node.map(outside)]
    result = {}
    for direction, identifier in sorted(keys):
        crossing = links.loc[identifier]
        incoming = direction == 'in'
        candidates = nearby.loc[nearby.to_node.eq(crossing.from_node) if incoming
                                else nearby.from_node.eq(crossing.to_node)]
        shape = crossing[GEOMETRY_COLUMN]
        crossing_tangent = tangent(shape, at_start=incoming)
        choices = []
        for _, link in candidates.iterrows():
            first, second = (str(link.link_id), identifier) if incoming else (identifier, str(link.link_id))
            if any(sequence == [second] for sequence in bans.get(first, {}).get('car', [])):
                continue
            geometry = link[GEOMETRY_COLUMN]
            try:
                facility = make_endpoint(direction, link, nodes, geometry)
            except ValueError:
                continue
            if border.covers(shapely.Point(facility['x'], facility['y'])):
                continue
            alignment = float(np.dot(crossing_tangent, tangent(geometry, at_start=not incoming)))
            choices.append((-alignment, -float(link.capacity), str(link.link_id), facility, link))
        if not choices:
            raise ValueError(f'No legal exterior {"approach" if incoming else "continuation"} for crossing {identifier}; '
                             'extend the physical network beyond this border instead of adding terminal links')
        _, _, _, facility, link = min(choices, key=lambda choice: choice[:3])
        facility.update(reference_link=identifier, facility_id=f'borderEndpoint:{direction}:{identifier}:facility',
                        access_time_s=float(crossing.length / crossing.freespeed if incoming else link.length / link.freespeed))
        result[direction, identifier] = facility
    return result


def tangent(geometry, *, at_start):
    """Directed unit vector adjacent to a junction, ignoring repeated vertices."""
    vectors = np.diff(np.asarray(geometry.coords)[:, :2], axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    vectors, lengths = vectors[lengths > 0], lengths[lengths > 0]
    index = 0 if at_start else -1
    return vectors[index] / lengths[index]


def _seconds(value):
    if value is None or value == "undefined":
        raise ValueError("missing planned border time")
    parts = value.split(":")
    seconds = float(value) if len(parts) == 1 else sum(float(v) * f for v, f in zip(parts, [3600, 60, 1]))
    if not math.isfinite(seconds):
        raise ValueError("nonfinite planned border time")
    return seconds


def patch_person(person, entry, exit, entry_facility, exit_facility, transit=False):
    """Retain the interior itinerary and nominal border time of a single plan."""
    plans = person.findall("plan")
    if len(plans) != 1:
        raise ValueError("expected one prepared visitor plan")
    plan = plans[0]
    acts, legs = plan.findall("activity"), plan.findall("leg")
    expected = (3 if pd.isna(exit_facility) else 4) if transit else 5
    if len(acts) != expected or len(legs) != expected - 1 or any(l.get("mode") != "car" for l in legs):
        raise ValueError("unexpected car transit/visitor activity chain")
    explicit_exit = not transit or pd.notna(exit_facility)
    exit_activity = acts[-2] if explicit_exit else None
    if (acts[1].get("facility") != entry_facility
            or acts[1].get("link") != entry["reference_link"]
            or (explicit_exit and (exit_activity.get("facility") != exit_facility
                or exit_activity.get("link") != exit["reference_link"]))):
        raise ValueError("prepared crossing differs from directional assignment")
    arrival = _seconds(acts[1].get("start_time"))
    approach = entry['access_time_s']
    departure = arrival - approach
    return_departure = _seconds(exit_activity.get("end_time")) if explicit_exit else None
    # Without an explicit exit activity there is no planned exit time to retain.
    # Keep the original final activity time; actual arrival is determined by routing/QSim.
    returned = (return_departure + exit['access_time_s']
                if explicit_exit else _seconds(acts[-1].get("start_time")))
    if departure < 0 or departure < _seconds(acts[0].get("start_time", "0")):
        raise ValueError("planned entry too early for the short approach")
    # Validate everything before modifying the person, so unsupported plans can
    # retain their original treatment and receive an explicit diagnostic reason.
    old_departure = acts[0].get("end_time")
    for activity, terminal in [(acts[0], entry), (acts[-1], exit)]:
        activity.set("facility", terminal["facility_id"])
        activity.set("link", terminal["link_id"])
        activity.set("x", str(terminal["x"]))
        activity.set("y", str(terminal["y"]))
        activity.attrib.pop("max_dur", None)
    acts[0].set("end_time", str(departure))
    acts[-1].set("start_time", str(returned))
    # Remove stale exterior routing information; preparation routes these legs
    # using the stored directed links. Border and Swiss activity times remain unchanged.
    for leg, time in [(legs[0], departure), (legs[-1], return_departure)]:
        for route in leg.findall("route"):
            leg.remove(route)
        leg.attrib.pop("trav_time", None)
        if "dep_time" in leg.attrib and time is not None:
            leg.set("dep_time", str(time))
    return dict(original_departure=old_departure, departure_s=departure,
                planned_entry_s=arrival, approach_freeflow_s=approach,
                return_arrival_s=returned)


def _patch_population(path, selected, facilities, border_links):
    """Stream one root child at a time, so national populations stay bounded."""
    selected = selected.set_index("person_id").to_dict("index")
    rows, used, seen = [], set(), set()
    tmp = str(path) + ".boundary.tmp"
    with gzip.open(path, "rb") as source, gzip.open(tmp, "wb") as target:
        parser = ET.iterparse(source, events=["start", "end"], resolve_entities=False, no_network=True)
        _, root = next(parser)
        with ET.xmlfile(target, encoding="utf-8") as writer:
            writer.write_declaration()
            if root.getroottree().docinfo.doctype:
                writer.write_doctype(root.getroottree().docinfo.doctype)
            with writer.element(root.tag, dict(root.attrib)):
                for event, element in parser:
                    if event != "end" or element.getparent() is not root:
                        continue
                    pid = element.get("id")
                    if element.tag == "person" and pid in selected:
                        row = dict(person_id=pid, **selected[pid]);seen.add(pid)
                        entry_id, exit_id = row["entry_interview_point_id"], row["exit_interview_point_id"]
                        keys = [("in", border_links.get(entry_id)), ("out", row["inferred_exit_link"] if pd.isna(exit_id) else border_links.get(exit_id))]
                        try:
                            for key in keys:
                                if key not in facilities:
                                    raise ValueError("assigned car crossing facility missing")
                            entry, exit = [facilities[key] for key in keys]
                            row.update(patch_person(element, entry, exit, entry_id, exit_id, transit=row["label"] == "Through"))
                            acts = element.find("plan").findall("activity")
                            for terminal, activity in [(entry, acts[0]), (exit, acts[-1])]:
                                terminal.setdefault("activity_types", set()).add(activity.get("type"))
                            row.update(status="patched", entry_link=entry["reference_link"], exit_link=exit["reference_link"],
                                       source_link=entry['link_id'], sink_link=exit['link_id'],
                                       entry_facility=entry["facility_id"], exit_facility=exit["facility_id"])
                            used.update(keys)
                        except ValueError as error:
                            row.update(status="unchanged", reason=str(error))
                        rows.append(row)
                    writer.write(element)
                    element.clear()
                    while element.getprevious() is not None:
                        del root[0]
    for pid in selected.keys() - seen:
        rows.append(dict(person_id=pid, status="absent_from_prepared_population"))
    os.replace(tmp, path)
    return pd.DataFrame(rows), [facilities[key] for key in sorted(used)]


def _append_facilities(path, facilities):
    """Keep endpoint activities consistent with eqasim's required facilities."""
    tmp = str(path) + ".boundary.tmp"
    written = False
    with gzip.open(path, "rb") as source, gzip.open(tmp, "wb") as target:
        for line in source:
            if line.strip() == b"</facilities>":
                for row in facilities:
                    element = ET.Element("facility", id=row["facility_id"],
                                         x=str(row["x"]), y=str(row["y"]), linkId=row["link_id"])
                    for activity_type in sorted(row["activity_types"]):
                        ET.SubElement(element, "activity", type=activity_type)
                    target.write(ET.tostring(element) + b"\n")
                written = True
            target.write(line)
    if not written:
        os.unlink(tmp)
        raise ValueError("Expected MATSim facilities closing tag on a separate line.")
    os.replace(tmp, path)
