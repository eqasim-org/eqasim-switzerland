"""Produce reusable population mode-share figures from eqasim's chosen modes."""

from pathlib import Path


def configure(context):
    context.stage(
        "analysis.mode_shares.run",
        config={"analysis.mode_shares.from_eqasim": True},
        alias="eqasim_mode_shares",
    )
    context.config("output_path")
    context.config("output_id")


def execute(context):

    # Read the existing analysis result, computed from population mode choices.

    result = context.stage("eqasim_mode_shares")
    directory = Path(result["path"])
    figures = sorted(str(path) for path in directory.rglob("*.png"))

    # Keep the wrapper independent of the mode-share calculations and cohorts.

    return {
        "directory": str(directory),
        "report": str(result["report"]),
        "figures": figures,
        "source": "eqasim",
    }
