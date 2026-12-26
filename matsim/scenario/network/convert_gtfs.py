import os.path

import matsim.runtime.pt2matsim as pt2matsim
from matsim.config.tools import parse_boolean


def configure(context):
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.pt2matsim")
    context.stage("data.gtfs.cleaned")

    context.config("gtfs_date", "dayWithMostServices")
    context.config("gtfs_ignore_on_demand_stops", False)
    context.config("java_memory", "50G", volatile=True)


def execute(context):

    # Convert the selected service day, retaining request calls by default.

    gtfs_path = "%s/output" % context.path("data.gtfs.cleaned")
    crs       = "epsg:2056"

    arguments = [
        gtfs_path,
        context.config("gtfs_date"), crs,
        "%s/transit_schedule.xml.gz" % context.path(),
        "%s/transit_vehicles.xml.gz" % context.path()
    ]
    if parse_boolean(context.config("gtfs_ignore_on_demand_stops"), "gtfs_ignore_on_demand_stops"):
        # Reserve the optional line-info slot. An older converter must fail on the extra
        # argument instead of silently treating the flag as a CSV filename.
        arguments.extend(["", "--ignore-on-demand-stops"])
    pt2matsim.run(context, "org.matsim.pt2matsim.run.Gtfs2TransitSchedule", arguments, [])

    assert(os.path.exists("%s/transit_schedule.xml.gz" % context.path()))
    assert(os.path.exists("%s/transit_vehicles.xml.gz" % context.path()))

    return dict(
        schedule = "%s/transit_schedule.xml.gz" % context.path(),
        vehicles = "%s/transit_vehicles.xml.gz" % context.path()
    )
