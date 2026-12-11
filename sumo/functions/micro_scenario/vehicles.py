"""Prepare microscopic vehicle types without parsing or changing routed vehicles."""

import gzip
import re
import shutil
from pathlib import Path

from lxml import etree


DEFAULT_PARAMETERS = {
    "carFollowModel": "Krauss",
    "laneChangeModel": "LC2013",
    "tau": 1.0,
    "sigma": 0.5,
    "minGap": 2.5,
    "lcStrategic": 1.0,
    "lcCooperative": 1.0,
    "lcSpeedGain": 1.0,
    "lcKeepRight": 1.0,
    "lcAssertive": 1.0,
}


def prepare_routes(source, target, parameters, action_step):
    """Change only the leading type definitions; copy the vehicle XML in batches."""
    parameters = dict(parameters)
    if float(parameters.get("tau", 1)) < action_step:
        raise ValueError("Microscopic tau must be at least the action-step length")
    opener = gzip.open if str(source).endswith(".gz") else open
    target = Path(target)
    pending = target.with_name(target.name + ".tmp")
    try:
        with opener(source, "rb") as incoming, gzip.open(pending, "wb", compresslevel=1) as outgoing:
            header = bytearray()
            # Regional exports put all types before their first routed vehicle.
            while True:
                block = incoming.read(65536)
                header.extend(block)
                boundary = re.search(rb"<(?:vehicle|trip|flow|person|route)\s|</routes>", header)
                if boundary:
                    break
                if not block or len(header) > 4 * 1024 * 1024:
                    raise ValueError("Expected regional routes with leading vehicle types")
            prefix = bytes(header[:boundary.start()])
            root = etree.fromstring(prefix + b"</routes>")
            definitions = []
            for kind in root:
                if kind.tag != "vType":
                    raise ValueError("Expected only vType definitions before regional vehicles")
                kind.attrib.update({key: str(value) for key, value in parameters.items()})
                # Routing query types suppress variation; restore it for actual cars.
                if kind.get("vClass", "passenger") == "passenger":
                    kind.set("speedDev", str(parameters.get("speedDev", 0.1)))
                definitions.append(dict(kind.attrib))
            if not definitions:
                raise ValueError("Regional routes must define their vehicle types")
            outgoing.write(etree.tostring(root, encoding="utf-8", xml_declaration=True)[:-len(b"</routes>")])
            outgoing.write(header[boundary.start():])
            shutil.copyfileobj(incoming, outgoing, length=4 * 1024 * 1024)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return definitions
