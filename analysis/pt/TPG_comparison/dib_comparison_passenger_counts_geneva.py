"""DIB four-panel Geneva PT diagnostic; original TPG stage remains unchanged."""
from analysis.pt.TPG_comparison import comparison_passenger_counts_geneva as original
from analysis.pt import dib_comparison


def configure(context):
    original.configure(context)
    context.config('analysis.pt.dib_simulation_path', default=None)
    context.stage('analysis.pt.TPG_comparison.dib_comparison_microcensus_geneva')


def execute(context):

    # Reuse the original matching and build the additional DIB diagnostic panels.

    return dib_comparison.execute_comparison(context, 'TPG')


def validate(context):
    return dib_comparison.fingerprint(context, 'TPG')
