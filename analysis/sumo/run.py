"""Combine regional SUMO count comparisons and eqasim mode-share figures."""

from pathlib import Path

from analysis.sumo import report


def configure(context):
    context.stage("analysis.sumo.counts")
    context.stage("mode_choice.mode_shares")
    context.stage("analysis.sumo.performance")
    context.config("output_path")
    context.config("output_id")


def execute(context):

    # Collect both analyses without running either traffic simulator.

    counts = context.stage("analysis.sumo.counts")
    mode_shares = context.stage("mode_choice.mode_shares")
    performance = context.stage("analysis.sumo.performance")
    destination = (
        Path(context.config("output_path"))
        / str(context.config("output_id"))
        / "analysis/sumo"
    )

    # Publish one entry point with the existing figures and interactive reports.

    return report.generate(destination, counts, mode_shares, performance)


def validate(context):
    from hashlib import sha256
    from analysis.mode_shares import export
    from analysis.sumo import metrics

    return sha256(b"".join(Path(module.__file__).read_bytes()
                           for module in (report, export, metrics))).hexdigest()
