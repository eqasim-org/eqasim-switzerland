"""DIB four-panel Lausanne PT diagnostic; original TL stage remains unchanged."""
from analysis.pt.TL_comparison import comparison_passenger_counts_lausanne as original
from analysis.pt import dib_comparison


def configure(context):
    original.configure(context)
    context.config('analysis.pt.dib_simulation_path', default=None)
    context.stage('analysis.pt.TL_comparison.dib_comparison_microcensus_lausanne')


def execute(context):

    # Reuse the original matching and build the additional DIB diagnostic panels.

    return dib_comparison.execute_comparison(context, 'TL')


def validate(context):
    return dib_comparison.fingerprint(context, 'TL')
