"""Expose the single physical network used by facilities and all routers."""
import hashlib
from pathlib import Path

from matsim.runtime import eqasim


def configure(context):
    context.stage("matsim.scenario.network.pt")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")


def execute(context):

    # Apply the runtime's link-length rules once, without adding boundary links.

    source = context.stage("matsim.scenario.network.pt")
    network = Path(context.path()) / "network.xml.gz"
    eqasim.run(context, str(Path(__file__).with_name("FinalizeNetwork.java")),
               [source["network"], str(network)])

    # Keep the matching detailed geometry, schedule and transit vehicles together.

    return dict(source, network=str(network), source_network=source["network"])


def validate(context):
    return hashlib.sha256(Path(__file__).with_name("FinalizeNetwork.java").read_bytes()).hexdigest()
