"""Standard traffic-count comparisons for Thurgau."""
import hashlib
from pathlib import Path
from .. import authorities


def configure(context):
    authorities.configure_run(context, "thurgau")


def execute(context):

    # Match cantonal stations to the network and write comparisons and HTML.

    return authorities.execute_run(context, "thurgau")


def validate(context):
    return hashlib.sha256(Path(authorities.__file__).read_bytes()).hexdigest()
