"""Small Parquet footer index for selecting only a canton's person batches."""
from dataclasses import dataclass
import json

import polars as pl

from mode_choice.defaults import TOUR_CANTON_METADATA, TOUR_PATTERNS_METADATA, CALIBRATION_CANTON_COLUMN


@dataclass
class BatchInfo:
    token: tuple
    cantons: tuple | None
    patterns: list | None


def file_token(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def read_info(path, token):
    metadata = pl.read_parquet_metadata(path)
    canton = metadata.get(TOUR_CANTON_METADATA)
    patterns = metadata.get(TOUR_PATTERNS_METADATA)
    return BatchInfo(token, (canton,) if canton is not None else None,
                     json.loads(patterns) if patterns is not None else None)


def residence_cantons(path):
    """Index older mixed-canton files once, retaining compatibility with exports."""
    frame = pl.read_parquet(path, columns=['person_id', CALIBRATION_CANTON_COLUMN])
    if frame[CALIBRATION_CANTON_COLUMN].null_count():
        raise ValueError("Canton calibration requires every person's residence canton")
    residents = frame.unique()
    if residents['person_id'].n_unique() != residents.height:
        raise ValueError("A person's trips have inconsistent residence cantons")
    return tuple(sorted(frame[CALIBRATION_CANTON_COLUMN].unique().to_list()))
