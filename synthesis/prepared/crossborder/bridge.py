"""Bounded MATSim interchange for the existing Java correction algorithms.

Only border-related car plans are serialized. Public stage results are tables;
this interchange never becomes the shared synthetic demand or an upstream input.
"""
from dataclasses import replace
import json
import gzip

import matsim.writers
from matsim.scenario.population import _write_persons, _write_background_crossings


class View:
    def __init__(self, context, tables, directory):
        self.context, self.tables, self.directory = context, tables, directory
    def stage(self, name):
        return self.tables[name] if name in self.tables else self.context.stage(name)
    def path(self, name=None):
        return str(self.directory) if name is None else self.context.path(name)
    def __getattr__(self, name):
        return getattr(self.context, name)


def write_inputs(context, source, directory):
    population = source["population"]
    activities = population.activities
    border_people = set(activities.loc[activities.purpose.eq("border"), "person_id"])
    car_people = set(activities.loc[activities.person_id.isin(border_people) & activities.following_mode.eq("car"), "person_id"])
    selected = border_people & car_people
    people = population.persons.loc[population.persons.person_id.isin(selected)]
    frame = activities.loc[activities.person_id.isin(selected)]
    background = population.background_crossings
    if background is not None:
        background = background.loc[background["mode"].eq("car")]
    subset = replace(population, persons=people, activities=frame,
                     vehicles=population.vehicles.loc[population.vehicles.owner_id.isin(selected)],
                     freight_trips=None, lcv_trips=None, airport_trips=None,
                     background_crossings=background)
    path = directory / "population.xml.gz"
    with gzip.open(path, "wb", compresslevel=1) as stream:
        writer = matsim.writers.PopulationWriter(stream, source["facilities"].facilities)
        writer.start_population()
        _write_persons(context, writer, subset)
        if background is not None:
            _write_background_crossings(writer, population.persons, background)
        writer.end_population()
    from lxml import etree
    ids = set()
    with gzip.open(path, "rb") as stream:
        for _, element in etree.iterparse(stream, events=("end",), tag=("activity", "person")):
            if element.tag == "activity":
                ids.add(element.get("facility"))
            element.clear()
            if element.tag == "person":
                while element.getprevious() is not None:
                    del element.getparent()[0]
    facilities = source["facilities"].facilities
    facilities = facilities.loc[facilities.facility_id.astype(str).isin(ids)]
    missing = ids - set(facilities.facility_id.astype(str))
    if missing:
        raise ValueError(f"Missing shared facilities for crossing plans: {sorted(missing)[:10]}")
    facility_path = directory / "facilities.xml.gz"
    with gzip.open(facility_path, "wb", compresslevel=1) as stream:
        writer = matsim.writers.FacilitiesWriter(stream)
        writer.start_facilities()
        for row in facilities.itertuples(index=False):
            writer.start_facility(row.facility_id, row.x, row.y, row.link_id)
            for purpose in row.activity_options:
                writer.add_activity(purpose)
            writer.end_facility()
        writer.end_facilities()
    return path, facility_path


def write_auxiliary(context, source, directory):
    from matsim.scenario import households, vehicles
    people, vehicle_ids = set(), set()
    with gzip.open(directory / "population.xml.gz", "rb") as stream:
        from lxml import etree
        for _, person in etree.iterparse(stream, events=("end",), tag="person"):
            people.add(person.get("id"))
            attribute = person.find("attributes/attribute[@name='vehicles']")
            if attribute is not None and attribute.text:
                vehicle_ids.update(json.loads(attribute.text).values())
            person.clear()
            while person.getprevious() is not None:
                del person.getparent()[0]
    original = source["households"]
    members = original.members.loc[original.members.person_id.astype(str).isin(people)]
    homes = original.households.loc[original.households.household_id.isin(members.household_id)]
    fleet = source["vehicles"]
    tables = {"synthesis.prepared.households": replace(original, households=homes, members=members),
              "synthesis.prepared.vehicles": replace(fleet, vehicles=fleet.vehicles.loc[fleet.vehicles.vehicle_id.isin(vehicle_ids)])}
    view = View(context, tables, directory)
    return households.execute(view), vehicles.execute(view)
