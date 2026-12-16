"""Expand selected SUMO demand to the full sample after Swiss-border clipping."""

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from sumo import default
from sumo.functions.config import tools
from sumo.functions.scenario import scaling
from sumo.functions.tables import read_table, write_table

logger = logging.getLogger("synpp")

from scripts.monitoring import monitored


def configure(context):
    context.stage("sumo.macro_scenario.clipped")
    context.config("input_downsampling")
    context.config("threads", volatile=True)
    context.config("sumo_spatial_upsampling_window", default.sumo_spatial_upsampling_window)
    context.config("sumo_upsampling_time_bin", default.sumo_upsampling_time_bin)
    context.config("sumo_assignment_trip_files", default.sumo_assignment_trip_files)
    factor, spatial, _ = scaling.settings(
        context.config("input_downsampling"),
        context.config("sumo_spatial_upsampling_window"),
        context.config("sumo_upsampling_time_bin"),
    )
    tools.positive(context.config("sumo_upsampling_time_bin"), "sumo_upsampling_time_bin")
    if factor > 1:
        context.config("random_seed")
        if context.config("sumo_assignment_trip_files") is None:
            context.stage("sumo.macro_scenario.population")
        else:
            tools.configure_network(context)
        if spatial > 0:
            context.stage("synthesis.prepared.facilities")


@monitored
def execute(context):

    # Load only selected, Swiss-clipped trips and resolve the requested expansion.

    started = time.monotonic()
    source = context.stage("sumo.macro_scenario.clipped")
    factor, spatial, time_bin = scaling.settings(
        context.config("input_downsampling"),
        context.config("sumo_spatial_upsampling_window"),
        context.config("sumo_upsampling_time_bin"),
    )
    cache = Path(context.path()).resolve()
    report = {
        "factor": factor,
        "spatial_window_m": spatial,
        "time_bin_s": time_bin,
        "source_trips": source["count"],
        "source_units": 0,
        "expanded_units": 0,
    }
    if factor == 1 or not source["count"]:
        report.update({"trips": source["count"], "seconds": time.monotonic() - started})
        target = cache / "scaling_report.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        return {**source, "scaling_report": str(target), "scale": factor}
    frame = read_table(source["table"])
    schema = frame.to_arrow().schema

    # Identify activity anchors and choose one expansion count per complete person chain.

    activities, resolver = None, None
    if context.config("sumo_assignment_trip_files") is None:
        activities = read_table(
            context.stage("sumo.macro_scenario.population")["activities"]
        )
    else:
        from sumo.functions.cutter.demand_tools import EndpointResolver

        resolver = EndpointResolver(lambda: tools.network_path(context))
    from sumo.functions.scenario.selection import lock_trip_endpoints

    frame = lock_trip_endpoints(frame, source)
    frame, units, anchors = scaling.prepare(frame, activities, resolver)
    streams = [
        np.random.default_rng(seed)
        for seed in np.random.SeedSequence(context.config("random_seed")).spawn(3)
    ]
    counts = scaling.replication_counts(units.height, factor, streams[0])

    # Index actual homes and eligible destinations once; sample clone vectors in native code.

    from sumo.functions.scenario.prepared import location_pools

    pools = (
        location_pools(context.stage("synthesis.prepared.facilities"))
        if spatial > 0
        else {}
    )
    threads = tools.positive(context.config("threads"), "threads", integer=True)
    if source.get("border"):
        from sumo.functions.scenario.selection import domestic_pools

        pools = domestic_pools(pools, source["border"])
    departures = scaling.departure_times(frame, counts, time_bin, streams[1])
    report["fixed_endpoint_anchors"] = int(anchors["_fixed"].sum())
    coordinates, spatial_report = scaling.sample_anchors(
        anchors, counts, pools, spatial, streams[2], threads
    )
    report.update(spatial_report)
    report.update(
        {
            "source_units": units.height,
            "expanded_units": int(counts.sum()),
            "minimum_copies": int(counts.min()),
            "maximum_copies": int(counts.max()),
        }
    )

    # Stream expanded Arrow batches; final demand preparation performs the global time sort.

    result = scaling.write_expanded(
        scaling.expanded_batches(
            frame, counts, coordinates, None, schema, departures=departures
        ),
        cache / "demand.arrow",
        schema,
    )
    lineage = units.with_columns(
        pl.Series("copies", counts), pl.lit(time_bin).alias("time_bin_s")
    )
    write_table(lineage, cache / "replication.arrow")
    types = cache / "demand.types.xml"
    shutil.copyfile(source["types"], types)
    report.update({"trips": result["count"], "seconds": time.monotonic() - started})
    target = cache / "scaling_report.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("SUMO demand upsampling: %s", report)
    return {
        **result,
        "queries": None,
        "types": str(types),
        "scaling_report": str(target),
        "replication": str(cache / "replication.arrow"),
        "scale": factor,
        **{key: source[key] for key in ("border_clipping", "border", "assignment_selection") if key in source},
    }


def validate(context):
    from sumo.functions.scenario import prepared, selection

    return [
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (scaling, prepared, selection)
    ]
