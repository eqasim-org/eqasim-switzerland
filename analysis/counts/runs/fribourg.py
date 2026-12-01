"""Standard road-count comparisons for the City of Fribourg."""
import hashlib
from pathlib import Path
from .. import authorities


def configure(context):
    authorities.configure_run(context, "fribourg")


def execute(context):

    # Compare complete observed weekday means with the corresponding simulated links.

    return authorities.execute_run(context, "fribourg")


def validate(context):
    return hashlib.sha256(Path(authorities.__file__).read_bytes()).hexdigest()
