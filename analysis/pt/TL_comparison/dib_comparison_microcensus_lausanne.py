"""DIB comparison of simulated PT journeys ending around TL stops with MZ."""
from analysis.pt import dib_routing


def configure(context):
    dib_routing.configure_routing(context, 'TL')


def execute(context):

    # Compare observed and simulated journey structures within one destination area.

    return dib_routing.execute_routing(context, 'TL')


def validate(context):
    return dib_routing.routing_fingerprint(context, 'TL')
