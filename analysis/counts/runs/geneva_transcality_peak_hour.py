"""Transcality peak-period scatter plots and interactive network map."""

import hashlib
from pathlib import Path

from . import geneva_transcality
from ..cantons.geneva_transcality_peak_hour import configure_peak_hours, get_peak_hours
from ..paths import configure_simulation_path
from ..construction_sites import configure_filter


def configure(context):
    configure_filter(context, for_map=True)
    context.stage("analysis.counts.cantons.geneva_transcality_peak_hour")
    context.stage("analysis.counts.matching.compare_peak_hour")
    context.stage("analysis.counts.matching.network")
    context.stage("data.spatial.swiss_border")
    context.config("input_downsampling")
    context.config("only_weekday", default=True)
    configure_simulation_path(context)
    configure_peak_hours(context)


def execute(context):

    # Compare Geneva counts and simulation over the same peak-hour interval.

    start, end = get_peak_hours(context)
    return geneva_transcality.execute(
        context, counts_stage="analysis.counts.cantons.geneva_transcality_peak_hour",
        comparison_stage="analysis.counts.matching.compare_peak_hour",
        peak_hours=(start, end),
    )


def validate(context):
    return hashlib.sha256(Path(geneva_transcality.__file__).read_bytes()).hexdigest()
