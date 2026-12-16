"""Stream national routes into bounded, independently processed regional Arrow parts."""

import hashlib
import json
import logging
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import polars as pl
from lxml import etree

from sumo import default
from sumo.functions.native import processing
from sumo.functions.scenario.network.tools import read_network
from sumo.functions.scenario.tools import iter_routes

SCHEMA = {"id": pl.String, "depart": pl.Float64, "xml": pl.Binary}

logger = logging.getLogger("synpp")

from sumo.functions.micro_scenario.routes import (
    _native_parts, _process, initialize_process, process_batch, process_inputs,
)
from sumo.functions.cutter.parallel import _worker_environment
from sumo.functions.config.tools import positive
from scripts.monitoring import monitored
from sumo.functions.source import source_digest


def configure(context):
    context.stage("sumo.macro_scenario")
    context.stage("sumo.micro_scenario.network")
    context.config("threads", volatile=True)
    context.config("sumo_native_routes", default.sumo_native_routes)
    if context.config("sumo_native_routes"):
        context.stage("sumo.native.routes")
        processing.configure_stage(context, "cut")


@monitored
def execute(context):

    # Read reusable network caches and immutable mapping once for all worker threads.

    started = time.monotonic()
    loaded = context.stage("sumo.macro_scenario")
    region = context.stage("sumo.micro_scenario.network")
    if context.config("sumo_native_routes") and loaded.get("route_format") == "arrow":
        return _native_parts(context, loaded, region)
    source = read_network(loaded["network"], context=context)
    cut = read_network(region["network"], context=context)
    mapping = {
        key: value
        for key, value in json.loads(Path(region["mapping"]).read_text()).items()
        if value
    }
    transitions = {(c["from"], c["to"]) for c in cut["connections"]}
    kernel = None
    if context.config("sumo_native_routes"):
        from sumo.functions.native.kernels import RouteKernel

        kernel = RouteKernel(
            context.stage("sumo.native.routes"), mapping, source, transitions
        )
    cache = Path(context.path()).resolve()
    workers = positive(context.config("threads"), "threads", integer=True)
    use_processes = kernel is None and workers > 1
    process_files = process_inputs(source, transitions, cache) if use_processes else None
    if use_processes:
        source, cut = None, None
    logger.info("SUMO regional route cut: %d %s", workers, "processes" if use_processes else "threads")
    types = {}
    pending = deque()
    parts = []
    report = {
        "source_count": 0,
        "count": 0,
        "outside_or_discarded": 0,
        "repeated_visits": 0,
        "interpolated_visits": 0,
    }

    # Keep only a bounded number of batches in flight, with deterministic collection order.

    def collect(future):
        rows, counts = future.result()
        path = cache / f"part_{len(parts):06d}.arrow"
        pl.DataFrame(rows, schema=SCHEMA).write_ipc(path)
        parts.append(str(path))
        for key, value in counts.items():
            report[key] += value

    selected_edges = set(mapping)
    with ExitStack() as resources:
        if use_processes:
            resources.enter_context(_worker_environment())
            pool = resources.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_process,
                initargs=(*process_files, region["mapping"]),
            ))
        else:
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=workers))

        def submit(batch):
            return (pool.submit(process_batch, batch) if use_processes else
                    pool.submit(_process, batch, mapping, source, cut, transitions, kernel))

        route_filter = None
        if kernel is not None:
            from sumo.functions.native.kernels import RouteFilter

            route_filter = resources.enter_context(
                RouteFilter(context.stage("sumo.native.routes"), selected_edges)
            )
        batch = []
        for tag, vehicle in iter_routes(
            loaded["routes"], selected_edges=selected_edges, route_filter=route_filter
        ):
            if tag == "vType":
                types[vehicle.get("id")] = vehicle
                continue
            report["source_count"] += 1
            if report["source_count"] % 100000 == 0:
                logger.info(
                    "SUMO regional cutting: scanned %d national routes; %d visits written; %.1fs",
                    report["source_count"],
                    report["count"],
                    time.monotonic() - started,
                )
            if tag == "outside":
                report["outside_or_discarded"] += 1
                continue
            batch.append(vehicle)
            if len(batch) >= 1024:
                pending.append(submit(batch))
                batch = []
                if len(pending) >= 2 * workers:
                    collect(pending.popleft())
        if batch:
            pending.append(submit(batch))
        while pending:
            collect(pending.popleft())

    # Publish cached parts; the export stage validates the complete regional result.

    definitions = cache / "types.xml"
    definitions.write_bytes(b"".join(etree.tostring(value) for value in types.values()))
    result = {
        "parts": parts,
        "types": str(definitions),
        "network": region["network"],
        **report,
    }
    (cache / "parts.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info(
        "SUMO regional cutting complete: %d source routes, %d visits; %.1fs",
        report["source_count"],
        report["count"],
        time.monotonic() - started,
    )
    return result


def validate(context):
    from sumo.functions.cutter import tools, parallel
    from sumo.functions.native import kernels
    from sumo.functions.scenario import route_io
    from sumo.functions.scenario import tools as scenario_tools

    return {
        "inputs": (
            [
                hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                for module in (tools, scenario_tools, kernels, route_io, parallel, processing)
            ]
        ),
        "helpers": source_digest("sumo.functions.micro_scenario.routes"),
    }
