"""Prepare Lausanne Transcality directional daily totals and hourly profiles."""

import hashlib
import logging

import pandas as pd
from pathlib import Path

from . import geneva_transcality


logger = logging.getLogger("synpp")
SOURCE_PREFERENCE = ("astra",)

SOURCE_FILES = {
    source: f"measurements_{source}.csv" for source in (
        "astra", "permanent_counters", "laure2021_cameras", "laure2021_tubes",
        "laure2021_ofrou", "swisstraffic2025_cameras", "swisstraffic2025_radars",
    )
}


def configure(context):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))


def execute(context):

    # Read Lausanne profiles without Geneva's manual corrections or exclusions.

    counts = prepare_lausanne_counts(Path(context.config("counts_path")) / "Lausanne_Transcality")

    # Export the same schema used by the Geneva comparison stage.

    output = Path(context.path()) / "processed_data.gpkg"
    counts.to_file(output, driver="GPKG")
    counts.drop(columns="geometry").to_csv(Path(context.path()) / "processed_daily_counts.csv", index=False)
    return str(output)


def prepare_lausanne_counts(input_path):
    return geneva_transcality.prepare_transcality_counts(
        input_path, correct_transcality_counts=False,
        measurements_directory="countsLausanneLucas", source_files=SOURCE_FILES,
    )


def validate(context):
    root = Path(context.config("counts_path")) / "Lausanne_Transcality"
    digest = hashlib.sha256(Path(geneva_transcality.__file__).read_bytes())
    paths = [root / "matched_points.csv", *[
        root / "countsLausanneLucas" / name for name in SOURCE_FILES.values()
    ]]
    for path in paths:
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def select_sources_per_link(observations):
    """Keep ASTRA when present; otherwise most detectors, then the newer survey.

    Selection happens after OSM/angle matching because merged MATSim links can
    combine detectors with different supplied OSM IDs. Opposite links stay separate.
    """
    if observations.source.isna().any():
        raise ValueError("Lausanne matched observations must identify their counting source")
    sources = observations.groupby(["simulation_link_id", "source"]).size().rename("detector_count").reset_index()
    priority = {source: index for index, source in enumerate(SOURCE_PREFERENCE)}
    sources["priority"] = sources.source.map(priority).fillna(len(priority))
    sources["survey_year"] = pd.to_numeric(
        sources.source.str.extract(r"((?:19|20)\d{2})", expand=False), errors="coerce").fillna(0)
    sources = sources.sort_values(["simulation_link_id", "priority", "detector_count", "survey_year", "source"],
                                  ascending=[True, True, False, False, True])
    selected = sources.drop_duplicates("simulation_link_id").set_index("simulation_link_id").source
    audit = observations[["id", "simulation_link_id", "source", "detector_ids", "flow"]].copy()
    audit["selected_source"] = audit.simulation_link_id.map(selected)
    audit["kept"] = audit.source.eq(audit.selected_source)
    mixed = sources.groupby("simulation_link_id").source.agg(list)
    mixed = mixed.loc[mixed.map(len).gt(1)]
    for link_id, available in mixed.items():
        if "astra" not in available:
            logger.warning("Lausanne link %s has overlapping non-ASTRA sources %s; retaining %s.",
                           link_id, ", ".join(available), selected.loc[link_id])
    logger.info("Lausanne source selection: %d mixed-source links; excluded %d detector observations.",
                len(mixed), (~audit.kept).sum())
    return observations.loc[audit.kept].copy(), audit
