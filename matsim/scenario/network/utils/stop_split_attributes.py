"""Keep endpoint attributes on the pt2matsim part that reaches that endpoint."""
from pathlib import Path

from lxml import etree
from xopen import xopen

from data.osm.traffic_lights import SIGNAL_ROAD_MODES
from matsim.config.tools import resolve_output_file
from matsim.scenario.network.utils.traffic_light_matcher import SIGNAL_ATTRIBUTE

PART_INDEX = "pt2matsim:stopMatchingPartIndex"
PART_COUNT = "pt2matsim:stopMatchingPartCount"


def normalize_signal_flags(path):
    """Normalize a stage-owned network without changing compression or link IDs."""
    path = Path(resolve_output_file(path))
    temporary = path.with_name(f".tmp-{path.name}")
    try:
        with xopen(path, "rb", threads=0) as source, xopen(temporary, "wb", threads=0, compresslevel=3) as target:
            removed = rewrite_network(source, target)
        if removed:
            temporary.replace(path)
        return removed
    finally:
        temporary.unlink(missing_ok=True)


def rewrite_network(source, target):
    """Stream the MATSim XML a node or link at a time, preserving section attributes."""
    parser = etree.iterparse(source, events=("start", "end"), resolve_entities=False,
                             no_network=True, huge_tree=True)
    _, root = next(parser)
    removed = 0
    with etree.xmlfile(target, encoding="utf-8") as writer:
        writer.write_declaration()
        if doctype := root.getroottree().docinfo.doctype:
            writer.write_doctype(doctype)
        with writer.element(root.tag, root.attrib, nsmap=root.nsmap):
            writer.write("\n")
            for event, section in parser:
                if event == "start" and section.getparent() is root and section.tag in {"nodes", "links"}:
                    with writer.element(section.tag, section.attrib):
                        writer.write("\n")
                        for event, element in parser:
                            if event != "end":
                                continue
                            if element is section:
                                break
                            if element.getparent() is section:
                                if section.tag == "links":
                                    removed += remove_ineligible_flag(element)
                                writer.write(element, with_tail=False)
                                writer.write("\n")
                                section.remove(element)
                    writer.write("\n")
                    root.remove(section)
                elif event == "end" and section.getparent() is root:
                    writer.write(section, with_tail=False)
                    writer.write("\n")
                    root.remove(section)
    return removed


def remove_ineligible_flag(link):
    attributes = link.find("attributes")
    if attributes is None:
        return 0
    signal = attributes.find(f"attribute[@name='{SIGNAL_ATTRIBUTE}']")
    if signal is None:
        return 0
    index = attributes.findtext(f"attribute[@name='{PART_INDEX}']")
    count = attributes.findtext(f"attribute[@name='{PART_COUNT}']")
    upstream = index is not None and count is not None and int(index) < int(count) - 1
    if SIGNAL_ROAD_MODES.intersection(link.get("modes", "").split(",")) and not upstream:
        return 0
    attributes.remove(signal)
    return 1
