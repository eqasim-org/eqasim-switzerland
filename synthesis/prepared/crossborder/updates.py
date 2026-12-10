"""Translate correction interchange back into the canonical dataframe contracts."""
from dataclasses import replace
import gzip

import pandas as pd
from shapely.geometry import Point
from lxml import etree
from synthesis.prepared.crossborder.endpoints import _seconds


def corrected_tables(source, population_path, facilities_path, assignments, copies):
    population = source["population"]
    with gzip.open(population_path, "rb") as stream:
        affected = set()
        for _, person in etree.iterparse(stream, events=("end",), tag="person"):
            affected.add(person.get("id"))
            person.clear()
            while person.getprevious() is not None:
                del person.getparent()[0]
    numeric = {int(pid) for pid in affected if pid.isdecimal()}
    # Concatenated demand sources can share row labels. Use unique local labels
    # for scalar updates; person_id/activity_index remain the activity identity.
    activities = population.activities.reset_index(drop=True)
    activities["destination_id"] = activities.destination_id.astype(object)
    activities["link_id"] = None
    activities["crossborder_corrected"] = False
    selected = activities.person_id.isin(numeric)
    part = activities.loc[selected, ["person_id", "activity_index"]]
    lookup = dict(zip(zip(part.person_id.astype(str), part.activity_index), part.index))
    background = population.background_crossings.reset_index(drop=True) if population.background_crossings is not None else None
    if background is not None:
        background["crossborder_corrected"] = False
    bg_lookup = {} if background is None else dict(zip(background.agent_id.astype(str), background.index))
    people = population.persons.loc[population.persons.person_id.isin(numeric)]
    homes = dict(zip(people.person_id.astype(str), people.household_id))
    with gzip.open(population_path, "rb") as stream:
        for _, person in etree.iterparse(stream, events=("end",), tag="person"):
            pid = person.get("id")
            plan = person.find("plan")
            acts = [] if plan is None else [a for a in plan.findall("activity") if not a.get("type", "").endswith(" interaction")]
            for order, act in enumerate(acts):
                key = (pid, order)
                if key not in lookup:
                    continue
                i = lookup[key]
                fid = act.get("facility")
                old = str(activities.at[i, "destination_id"])
                expected = f"home{homes[pid]}" if old == "-1" else old
                activities.at[i, "link_id"] = act.get("link")
                if fid != expected:
                    activities.at[i, "destination_id"] = fid
                    activities.at[i, "geometry"] = Point(float(act.get("x")), float(act.get("y")))
                    activities.at[i, "crossborder_corrected"] = True
                for column in ("start_time", "end_time"):
                    value = act.get(column)
                    if value not in (None, "undefined"):
                        activities.at[i, column] = _seconds(value)
                start, end = activities.at[i, "start_time"], activities.at[i, "end_time"]
                if pd.notna(start) and pd.notna(end):
                    activities.at[i, "duration"] = end - start
            if pid in bg_lookup:
                border = [a for a in acts if a.get("type") == "border"]
                if len(border) != 1:
                    raise ValueError(f"Expected one corrected Swiss background crossing for {pid}")
                i = bg_lookup[pid]
                background.at[i, "crossborder_corrected"] = True
                background.at[i, "border_facility"] = border[0].get("facility")
                background.at[i, "border_crossing_point"] = Point(float(border[0].get("x")), float(border[0].get("y")))
            person.clear()
            while person.getprevious() is not None:
                del person.getparent()[0]

    facilities = source["facilities"].facilities.copy()
    facilities["facility_id"] = facilities.facility_id.astype(str)
    facilities["link_id"] = facilities.facility_id.map(assignments).combine_first(
        facilities.get("link_id", pd.Series(None, index=facilities.index, dtype=object)))
    corrected = []
    with gzip.open(facilities_path, "rb") as stream:
        for _, item in etree.iterparse(stream, events=("end",), tag="facility"):
            corrected.append(dict(facility_id=item.get("id"), x=float(item.get("x")), y=float(item.get("y")),
                                  link_id=item.get("linkId"),
                                  activity_options=tuple(a.get("type") for a in item.findall("activity"))))
            item.clear()
            while item.getprevious() is not None:
                del item.getparent()[0]
    if corrected:
        corrected = pd.DataFrame(corrected)
        facilities = pd.concat([facilities.loc[~facilities.facility_id.isin(corrected.facility_id)], corrected], ignore_index=True)
    bundle = replace(population, activities=activities, background_crossings=background)
    result = dict(source, population=bundle, facilities=replace(source["facilities"], facilities=facilities))
    return apply_copies(result, copies)


def replicate(frame, key, copies, transform=None):
    if not copies:
        return frame
    selected = frame[key].astype(str).isin(copies)
    records = []
    for row in frame.loc[selected].to_dict("records"):
        old = str(row[key])
        for new in copies[old]:
            item = dict(row)
            item[key] = int(new) if isinstance(row[key], (int, float)) else new
            if transform is not None:
                transform(item, old, new)
            records.append(item)
    changed = pd.DataFrame(records, columns=frame.columns)
    result = pd.concat([frame.loc[~selected], changed], ignore_index=True)
    return result.astype(frame.dtypes.to_dict())


def apply_copies(source, copies):
    if not copies:
        return source
    population = source["population"]
    donors = population.persons.loc[population.persons.person_id.astype(str).isin(copies)]
    if set(donors.person_id.astype(str)) != set(copies):
        raise ValueError("Gotthard copies must reference prepared foreign people")
    if not donors.household_id.astype(str).eq(donors.person_id.astype(str)).all():
        raise ValueError("Gotthard balancing requires single-person foreign households")
    def person(item, old, new):
        item["household_id"] = int(new)
    def vehicle(item, old, new):
        identifier = str(item["vehicle_id"])
        if not identifier.startswith(old + ":"):
            raise ValueError(f"Unexpected shared cross-border vehicle {identifier}")
        item["vehicle_id"] = new + identifier[len(old):]
    people = replicate(population.persons, "person_id", copies, person).sort_values("person_id").reset_index(drop=True)
    activities = replicate(population.activities, "person_id", copies).sort_values(["person_id", "activity_index"]).reset_index(drop=True)
    owned = replicate(population.vehicles, "owner_id", copies, vehicle).sort_values("owner_id").reset_index(drop=True)
    vehicles = source["vehicles"].vehicles
    owners = {str(row.vehicle_id): str(row.owner_id) for row in population.vehicles.itertuples()}
    vehicle_changes = {vid: [new + vid[len(owner):] for new in copies[owner]]
                       for vid, owner in owners.items() if owner in copies}
    fleet = replicate(vehicles, "vehicle_id", vehicle_changes)
    households = source["households"]
    members = replicate(households.members, "person_id", copies,
                        lambda row, old, new: row.update(household_id=int(new))).sort_values(["household_id", "person_id"]).reset_index(drop=True)
    homes = replicate(households.households, "household_id", copies).sort_values("household_id").reset_index(drop=True)
    # Home activity IDs follow household IDs, so cloned households need matching
    # facility records with the donor's coordinates, options and assigned link.
    facilities = source["facilities"]
    home_copies = {"home" + old: ["home" + new for new in identifiers] for old, identifiers in copies.items()}
    available = set(facilities.facilities.facility_id.astype(str))
    missing = [home for home, identifiers in home_copies.items() if identifiers and home not in available]
    if missing:
        raise ValueError(f"Missing donor home facilities for cross-border copies: {missing[:10]}")
    sites = replicate(facilities.facilities, "facility_id", home_copies)
    if (people.person_id.duplicated().any() or fleet.vehicle_id.duplicated().any()
            or homes.household_id.duplicated().any() or sites.facility_id.duplicated().any()):
        raise ValueError("Cross-border balancing generated conflicting identifiers")
    return dict(source, population=replace(population, persons=people, activities=activities, vehicles=owned),
                households=replace(households, households=homes, members=members),
                facilities=replace(facilities, facilities=sites),
                vehicles=replace(source["vehicles"], vehicles=fleet))
