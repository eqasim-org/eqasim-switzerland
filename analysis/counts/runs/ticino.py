"""Standard traffic-count comparisons for Ticino."""
import hashlib
from pathlib import Path
from .. import authorities


def configure(context):
    authorities.configure_run(context, "ticino")


def execute(context):

    # Match cantonal stations to the network and write comparisons and HTML.

    return authorities.execute_run(context, "ticino")


def validate(context):
    return hashlib.sha256(Path(authorities.__file__).read_bytes()).hexdigest()
