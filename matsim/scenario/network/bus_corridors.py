"""Find directed roads used by scheduled buses before minor roads are removed."""
import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from lxml import etree
from shapely import intersects_xy, prepare
from xopen import xopen

from matsim.config import tools
from matsim.runtime import pt2matsim
from matsim.scenario.network.utils.pt_link_report import _elements

logger = logging.getLogger(__name__)


def configure(context):
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.pt2matsim")
    context.stage("matsim.scenario.network.convert_osm_pt2matsim")
    context.stage("matsim.scenario.network.convert_pt_schedule")
    context.stage("data.spatial.simulation_region")
    context.config("threads", volatile=True)
    context.config("java_memory", "50G", volatile=True)
    context.config("export_detailed_network", True)


def execute(context):

    # Only services reaching outside the region need a pass before border pruning.

    schedule = context.stage("matsim.scenario.network.convert_pt_schedule")["schedule"]
    region = context.stage("data.spatial.simulation_region")
    network, geometry = context.stage("matsim.scenario.network.convert_osm_pt2matsim")
    with TemporaryDirectory(dir=context.path()) as folder:
        work = Path(folder)
        subset = work / "bus_schedule.xml.gz"
        count = _write_external_buses(schedule, region, subset)
        if not count:
            return set()

        # Map whole routes so stops on either side of the boundary remain connected.

        logger.info("Mapping %d bus routes before border pruning.", count)
        if not context.config("export_detailed_network"):
            geometry = None
        _map_buses(context, work, network, geometry, subset)
        links = _original_links(work / "mapped_schedule.xml.gz", work / "mapped_network.xml.gz")
        logger.info("Bus routes use %d original directed roads before cleaning.", len(links))
        return links


def validate(context):
    helper = Path(__file__).with_name("utils") / "pt_link_report.py"
    return hashlib.sha256(helper.read_bytes()).hexdigest()


def _write_external_buses(schedule, region, destination):
    """Stream lines individually. Transfer times and non-bus routes do not affect road choice."""
    outside = set()
    prepare(region)
    count = 0
    with xopen(destination, "wb") as stream, etree.xmlfile(stream, encoding="utf-8") as writer:
        writer.write_declaration()
        writer.write_doctype('<!DOCTYPE transitSchedule SYSTEM "http://www.matsim.org/files/dtd/transitSchedule_v2.dtd">')
        with writer.element("transitSchedule"):
            for element in _elements(schedule, ("transitStops", "minimalTransferTimes", "transitLine")):
                if element.tag == "transitStops":
                    for stop in element.iterfind("stopFacility"):
                        if not intersects_xy(region, float(stop.get("x")), float(stop.get("y"))):
                            outside.add(stop.get("id"))
                    writer.write(element)
                elif element.tag == "transitLine":
                    for route in element.findall("transitRoute"):
                        if route.findtext("transportMode") != "bus" or not any(
                            call.get("refId") in outside for call in route.iterfind("routeProfile/stop")
                        ):
                            element.remove(route)
                    if element.find("transitRoute") is not None:
                        count += len(element.findall("transitRoute"))
                        writer.write(element)
    return count


def configure_bus_matching(module):
    """Use the same candidate rules and detour limit for both mapping passes."""
    tools.set_param("modeSpecificRules", True, parent=module)
    tools.set_param("maxTravelCostFactor", 10, parent=module)
    tools.set_param("splitLinksAtStops", True, parent=module)
    tools.set_param("stopLinkSplittingModes", "bus", parent=module)
    assignment = tools.get_parameter_set(module, "transportModeAssignment", {"scheduleMode": "bus"})
    tools.set_param("networkModes", "bus", parent=assignment)


def _map_buses(context, work, network, geometry, schedule):
    template = work / "mapper.xml"
    pt2matsim.run(context, "org.matsim.pt2matsim.run.CreateDefaultPTMapperConfig", [str(template)], [])
    tree = tools.read_config(template)
    module = tree.find('module[@name="PublicTransitMapping"]')
    settings = {
        "inputNetworkFile": network, "inputScheduleFile": schedule,
        "inputNetworkGeometryFile": geometry or "", "numOfThreads": context.config("threads"),
        "outputNetworkFile": work / "mapped_network.xml.gz",
        "outputScheduleFile": work / "mapped_schedule.xml.gz",
        "outputStreetNetworkFile": "", "modesToKeepOnCleanUp": "",
    }
    for name, value in settings.items():
        tools.set_param(name, value, parent=module)
    configure_bus_matching(module)
    tools.write_config(tree, template)
    pt2matsim.run(context, "org.matsim.pt2matsim.run.PublicTransitMapper", [str(template)], [])


def _original_links(schedule, network):
    """Only keep travelled directions. The mapper may also output unused opposite links."""
    used = {link.get("refId") for route in _elements(schedule, ("transitRoute",))
            for link in route.iterfind("route/link")}
    original = set()
    for link in _elements(network, ("node", "link")):
        if link.tag != "link" or link.get("id") not in used:
            continue
        modes = link.get("modes", "").split(",")
        if "bus" not in modes or "artificial" in modes:
            continue
        original.add(link.findtext('attributes/attribute[@name="pt2matsim:stopMatchingOriginalLink"]',
                                   default=link.get("id")))
    return original
