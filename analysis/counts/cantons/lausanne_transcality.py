"""Prepare Lausanne Transcality directional daily totals and hourly profiles."""

import hashlib
from pathlib import Path

from . import geneva_transcality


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
