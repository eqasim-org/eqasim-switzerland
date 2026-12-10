"""Analyze completed population mode choice without running a simulator."""
from .run import configure, execute


def validate(context):
    from . import run, report
    from analysis.mode_shares import export
    return report.implementation_token(run.__file__, report.__file__, export.__file__)
