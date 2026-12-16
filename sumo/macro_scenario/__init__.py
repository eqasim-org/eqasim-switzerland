"""Load selected demand with iterative simulation or native macroscopic assignment."""

import hashlib
import json
import logging
import shutil
from pathlib import Path

from sumo import default
from sumo.functions.config import tools
from sumo.functions.scenario.metrics import write_trip_metrics

logger = logging.getLogger("synpp")

from scripts.monitoring import monitored


def configure(context):
    context.stage("sumo.macro_scenario.routes")
    context.config("sumo_loading_method", default.sumo_loading_method)
    context.config("sumo_loading_require_convergence", default.sumo_loading_require_convergence)


@monitored
def execute(context):

    # Publish independently cached prepared, assigned and realized demand.

    cache = Path(context.path()).resolve()
    realized = context.stage("sumo.macro_scenario.routes")
    network, loading = realized["network"], realized["trips"]
    count, endpoint_mapping = realized["source_count"], realized["endpoint_mapping"]
    raw_routes, weights = realized["routes"], realized["weights"]
    method = realized["method"]
    convergence, timing = realized["convergence"], realized["timing"]

    # Preserve source IDs and check completion and turn connectivity before publishing routes.

    report = convergence.get("realization", {})
    if method != "dua" and report.get("published"):
        # Realization already checked completeness/permissions and wrote sorted routes + metrics.
        output, vehicle_count = Path(raw_routes), report["vehicles"]
        metrics = Path(report["metrics"])
        final_weights = Path(weights)
        logger.info(
            "SUMO scenario: reusing validated realization and metrics (%s)",
            realized.get("route_format", "xml"),
        )
    else:
        from sumo.functions.simulation.publication import publish

        output, vehicle_count = publish(context, loading, raw_routes, network, method)
        metrics = cache / "trip_metrics.arrow"
        write_trip_metrics(output, metrics, vehicle_count)
        final_weights = cache / "loaded.edges.xml.gz"
        shutil.copyfile(weights, final_weights)

    # Return the loaded full scenario and an explicit stability report for the cutter.

    result = {
        "network": str(network),
        "routes": str(output),
        "weights": str(final_weights),
        "metrics": str(metrics),
        "count": vehicle_count,
        "source_count": count,
        "timing": timing,
        "boundary_split": realized["boundary_split"],
        "convergence": convergence,
        "endpoint_mapping": endpoint_mapping,
        **{key: realized[key] for key in ("assignment_selection",) if key in realized},
    }
    result.update(
        {
            key: realized[key]
            for key in ("route_format", "edges", "types")
            if key in realized
        }
    )
    (cache / "loading_report.json").write_text(json.dumps(result, indent=2) + "\n")
    if convergence.get("stable") is False:
        message = "Loading reached its iteration limit before the requested travel-time stability threshold"
        if context.config("sumo_loading_require_convergence"):
            raise RuntimeError(message)
        logger.warning(message)
    return result


def validate(context):
    options = []
    fingerprint = hashlib.sha256()
    from sumo.functions.simulation import publication

    for path in (publication.__file__,):
        fingerprint.update(Path(path).read_bytes())
    return {
        "external_inputs": tools.external_token(context, options),
        "helpers": fingerprint.hexdigest(),
    }
