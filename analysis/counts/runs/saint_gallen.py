"""Compare St. Gallen city and cantonal weekday counts with simulated traffic."""
import hashlib
from pathlib import Path
from .. import authorities
from ..cantons.saint_gallen import MATCH_RADIUS_M


def configure(context):
    authorities.configure_run(context, "saint_gallen")


def execute(context):

    # Use the standard GEH scatter plots, HTML details and shared matching policy.

    return authorities.execute_run(context, "saint_gallen", id_column="objectid", search_radius=MATCH_RADIUS_M)


def validate(context):
    return hashlib.sha256(Path(authorities.__file__).read_bytes()).hexdigest()
