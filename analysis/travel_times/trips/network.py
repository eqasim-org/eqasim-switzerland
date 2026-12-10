"""Select a prepared network during scenario construction and calibration."""

from pathlib import Path
import hashlib


def configure_network(context):
    source = context.config("travel_times_network_source", "auto")
    if source not in {"auto", "prepared", "simulation"}:
        raise ValueError("travel_times_network_source must be auto, prepared or simulation")
    building = any(
        stage.__name__ in {"matsim.output", "matsim.simulation.run", "matsim.simulation.prepare"}
        or stage.__name__.startswith(("sumo.", "mode_choice.", "synthesis.prepared."))
        for stage in context.config_requested_stages
    )
    prepared = source == "prepared" or (source == "auto" and building)
    context.stage("analysis.counts.matching.network_from_prepare" if prepared
                  else "analysis.counts.matching.network", alias="network")


def source_token():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
