"""Compare Lausanne Transcality counts with MATSim and generate maps and plots."""

import hashlib
from pathlib import Path

from . import geneva_transcality
from ..cantons import lausanne_transcality


def configure(context):
    geneva_transcality.configure(
        context, counts_stage="analysis.counts.cantons.lausanne_transcality",
        construction_sites=False,
    )


def execute(context):

    # Reuse daily comparisons and HTML details with Lausanne-specific identities.

    return geneva_transcality.execute(
        context, counts_stage="analysis.counts.cantons.lausanne_transcality",
        city="lausanne_transcality", construction_sites=False,
    )


def validate(context):
    return hashlib.sha256(Path(geneva_transcality.__file__).read_bytes()
                          + Path(lausanne_transcality.__file__).read_bytes()).hexdigest()
