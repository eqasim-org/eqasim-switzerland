import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import pandas as pd
import xopen

from matsim.config.tools import resolve_output_file

# The names of the MATSim outputs: they are found also compressed with Zstandard (.zst, the default of MATSim 2026) or
# not compressed, see output_file
EVENTS_FILE = "output_events.xml.gz"
COUNTS_FILE = "pt_passenger_counts.csv.gz"
EVENTS_COUNTS_FILE = "pt_passenger_counts_from_events.csv.gz"

# PT events only: the person events are restricted to the transit vehicles (veh_...), the cars are not needed
_PT_EVENTS = (
    r'type="(TransitDriverStarts|VehicleArrivesAtFacility)"'
    r'|type="Person(Enters|Leaves)Vehicle" .*vehicle="veh_'
)

_ATTRIBUTES = re.compile(r'(\w+)="([^"]*)"')


def output_file(matsim_output_folder, name):
    """The output name (e.g. EVENTS_FILE) of the MATSim output folder, .gz, .zst or not compressed; None if missing."""
    path = resolve_output_file(os.path.join(matsim_output_folder, name), required = False)
    return path if os.path.isfile(path) else None


def grep_lines(path, grep_arguments):
    """The lines of the (.gz, .zst or not compressed) file that grep keeps (grep -a <grep_arguments>)."""
    if path.endswith(".zst"):
        decompress = (["zstd", "-dcq", path] if shutil.which("zstd") else
                      [sys.executable, "-c", "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream("
                       "open(sys.argv[1], 'rb'), sys.stdout.buffer)", path])
    else:
        decompress = ["gzip", "-dc", path] if path.endswith(".gz") else ["cat", path]

    source = subprocess.Popen(decompress, stdout = subprocess.PIPE)
    grep   = subprocess.Popen(["grep", "-a", *grep_arguments], stdin = source.stdout, stdout = subprocess.PIPE, text = True)
    source.stdout.close()

    yield from grep.stdout

    if grep.wait() not in (0, 1) or source.wait() != 0:  # grep exits with 1 when nothing matches
        raise RuntimeError(f"Could not read {path}")


def read_schedule_lines(schedule_path):
    """({stop facility id: name}, {transit line id: name}, {(transit line id, transit route id): 'first stop->last stop'})"""
    stop_names, line_names, route_stops = {}, {}, {}
    line_id = route_id = stops = None

    with xopen.xopen(schedule_path, "rb") as f:
        for event, element in ET.iterparse(f, events = ("start", "end")):
            if event == "start":
                if element.tag == "transitLine":
                    line_id = element.attrib["id"]
                    line_names[line_id] = element.attrib.get("name") or line_id
                elif element.tag == "transitRoute":
                    route_id, stops = element.attrib["id"], []
            elif element.tag == "stopFacility":
                stop_names[element.attrib["id"]] = element.attrib.get("name") or element.attrib["id"]
            elif element.tag == "stop" and stops is not None and "refId" in element.attrib:
                stops.append(element.attrib["refId"])
            elif element.tag == "transitRoute":
                route_stops[(line_id, route_id)] = stops
                route_id = stops = None

    route_directions = {
        key: f"{stop_names.get(stops[0], stops[0])}->{stop_names.get(stops[-1], stops[-1])}"
        for key, stops in route_stops.items() if stops
    }

    return stop_names, line_names, route_directions


def _pt_events(events_path):
    # grep keeps about 1% of the lines: much faster than parsing all the events in Python
    for line in grep_lines(events_path, ["-E", _PT_EVENTS]):
        yield dict(_ATTRIBUTES.findall(line))


def count_passengers(events_path):
    """Boardings and alightings per (stop facility, transit line, transit route, vehicle, hour of the arrival of the vehicle at the stop)."""
    vehicle_service = {}  # vehicle id -> (transit line id, transit route id)
    vehicle_stop    = {}  # vehicle id -> (stop facility the vehicle is at, time of its arrival)
    drivers         = set()
    counts          = defaultdict(lambda: [0, 0])

    for i, event in enumerate(_pt_events(events_path), start = 1):
        kind    = event["type"]
        vehicle = event.get("vehicle") or event.get("vehicleId")

        if kind == "TransitDriverStarts":
            drivers.add(event["driverId"])
            vehicle_service[vehicle] = (event["transitLineId"], event["transitRouteId"])
            vehicle_stop.pop(vehicle, None)
        elif kind == "VehicleArrivesAtFacility":
            vehicle_stop[vehicle] = (event["facility"], event["time"])
        elif event["person"] not in drivers and vehicle in vehicle_service and vehicle in vehicle_stop:
            line_id, route_id = vehicle_service[vehicle]
            stop_id, arrival = vehicle_stop[vehicle]
            key = (stop_id, line_id, route_id, vehicle, int(float(arrival) // 3600))
            counts[key][0 if kind == "PersonEntersVehicle" else 1] += 1

        if i % 5_000_000 == 0:
            print(f"  -> {i} PT events read", flush = True)

    return counts


def read_counts_from_events(matsim_output_folder, schedule_path, use_cache = True):
    """The content of pt_passenger_counts.csv.gz, rebuilt from output_events.xml.gz and the transit schedule. The
    result is saved next to the events and reused as long as they are not newer."""
    events_path = output_file(matsim_output_folder, EVENTS_FILE)
    cache_path  = os.path.join(matsim_output_folder, EVENTS_COUNTS_FILE)

    if events_path is None:
        raise FileNotFoundError(f"No {EVENTS_FILE} (.gz/.zst) in the MATSim output folder {matsim_output_folder}")

    if use_cache and os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(events_path):
        print(f"Passenger counts of the events read from {cache_path}")
        return pd.read_csv(cache_path, sep = ";")

    print(f"Counting the boardings and alightings in {events_path} ...")
    counts = count_passengers(events_path)
    _, line_names, route_directions = read_schedule_lines(schedule_path)

    rows = []
    for (stop_id, line_id, route_id, vehicle_id, hour), (boardings, alightings) in counts.items():
        direction = route_directions.get((line_id, route_id), "")
        rows.append((
            f"{hour:02d}:00", stop_id, line_id, line_names.get(line_id, line_id), route_id, direction, direction,
            vehicle_id, boardings, alightings,
        ))

    columns = ["time_bin", "stop_id", "line_id", "line_name", "route_id", "route_direction", "line_main_direction",
               "vehicle_id", "boardings", "alightings"]
    result = pd.DataFrame(rows, columns = columns)

    try:
        result.to_csv(cache_path, sep = ";", index = False)
    except OSError as error:
        print(f"Could not save the counts of the events ({error}): they will be counted again next time")

    return result
