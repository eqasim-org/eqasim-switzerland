"""Optionally clip original demand to the buffered assignment region."""

import json
import logging
from pathlib import Path

from scripts.monitoring import monitored
from sumo.functions.macro_scenario import assignment_area, assignment_native
from sumo.functions.native.processing import configure_stage, source_token

logger = logging.getLogger("synpp")


def configure(context):
    assignment_area.configure(context)
    context.stage("sumo.macro_scenario.selected")
    if context.config("sumo_assignment_regional"):
        configure_stage(context, "buffer")
        context.stage("sumo.macro_scenario.assignment_region")
        context.stage("sumo.macro_scenario.assignment_index")


@monitored
def execute(context):

    # Preserve the original scenario without inspecting itineraries when disabled.

    source = context.stage("sumo.macro_scenario.selected")
    if not context.config("sumo_assignment_regional"):
        return source

    # Clip saved itineraries, including outside-to-outside and repeated visits.

    cache = Path(context.path()).resolve()
    result, report = assignment_native.clip_demand(
        context, source, context.stage("sumo.macro_scenario.assignment_index"),
        context.stage("sumo.macro_scenario.assignment_region"),
    )
    path = cache / "assignment_selection.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("SUMO buffered assignment selection: %s", report)
    return {**result, "assignment_selection": str(path)}


def validate(context):
    from sumo.functions.source import source_digest

    return [source_digest(name) for name in (
        "sumo.functions.macro_scenario.assignment_area",
        "sumo.functions.macro_scenario.assignment_native",
    )] + [source_token("buffer")]
