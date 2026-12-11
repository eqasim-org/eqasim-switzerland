"""Shared execution of microscopic and mesoscopic regional scenarios."""

import hashlib
import json
from pathlib import Path

from sumo.functions.config import microscopic, simulation, tools
from sumo.functions.runtime import sumo


def configure_regional(context, profile):
    from sumo.functions.scenario.modes import require_mode_choice

    require_mode_choice(context)
    context.stage("sumo.micro_scenario")
    if profile is microscopic:
        context.stage("sumo.micro_scenario.microscopic_demand")
    context.stage("sumo.runtime.sumo")
    simulation.configure(context, inputs=False)
    profile.configure_profile(context)


def run_regional(context, profile, model):
    """Generate local config/diagnostics and read the cached cut inputs unchanged."""
    scenario = context.stage("sumo.micro_scenario")
    cache = Path(context.path()).resolve()
    network = tools.existing_file(scenario["network"])
    routes = tools.existing_file(scenario["routes"])
    if model == "microscopic":
        routes = tools.existing_file(context.stage("sumo.micro_scenario.microscopic_demand")["routes"])
    config = profile.write(context, network=network, routes=[routes], additional=scenario.get("additional", []))
    sumo.run(context, ["--configuration-file", config])
    result = {
        "model": model,
        "config": config,
        "network": network,
        "input_routes": routes,
        "count": scenario["count"],
        "signals": scenario.get("signals", {"enabled": False}),
        "tripinfo": str(cache / "tripinfo.xml.gz"),
        "edge_data": str(cache / "edge_data.xml.gz"),
        "summary": str(cache / "summary.xml.gz"),
        "routes": str(cache / "routes.xml.gz"),
        "statistics": str(cache / "statistics.xml.gz"),
    }
    for name in ("tripinfo", "edge_data", "summary", "routes", "statistics"):
        if not Path(result[name]).is_file():
            raise RuntimeError(
                f"SUMO did not produce its configured {name} output: {result[name]}"
            )
    (cache / "simulation_report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate_regional(context, profile):
    fingerprint = hashlib.sha256()
    fingerprint.update(Path(__file__).read_bytes())
    for module in (profile, simulation, tools):
        fingerprint.update(Path(module.__file__).read_bytes())
    return {
        "external_inputs": tools.external_token(context, ("sumo_additional_files",)),
        "profile": fingerprint.hexdigest(),
    }
