"""Synpp stage: prepare reusable route contributions before any calibration."""
from pathlib import Path
import polars as pl

from mode_choice.routing import options
from mode_choice.calibration.network_calibration.settings import Settings
from scripts.monitoring import monitored


def configure(context):
    options.configure(context)
    Settings.configure(context, preparation=True)
    context.stage('mode_choice.tours.batches')
    context.stage('mode_choice.routing_variables.car')
    context.stage('analysis.counts.target')
    context.stage('matsim.scenario.network.final')
    context.config('input_downsampling')
    context.stage("mode_choice.routing.eqasim.background")
    if context.config('mode_choice_car_routing_backend') not in ('java', 'native'):
        raise ValueError('Network calibration requires Java or native car routing and its link itineraries')
    if context.config('route_population_once'):
        context.stage('mode_choice.routing.eqasim.preparation')


@monitored
def execute(context):

    # All routing modes are complete through tours.batches; release Java's memory.

    from mode_choice.routing.eqasim.client import RoutingServer
    RoutingServer.stop_server()

    # Read the exact network used by the multimodal router.

    from matsim.readers import read_network
    from mode_choice.calibration.network_calibration.preparation import NetworkPreprocessor, capacity_period

    network_path = (context.stage('mode_choice.routing.eqasim.preparation')['network']
                    if context.config('route_population_once') else context.stage('matsim.scenario.network.final')['network'])
    network = read_network(network_path, context=context)
    links = network.links[['link_id', 'permlanes', 'capacity']]

    # Decode routes and persist compact arrays in this stage's own cache.

    builder = NetworkPreprocessor(context.path(), Settings.from_context(context, preparation=True), context.config('input_downsampling'))
    return builder.prepare(
        context.stage('mode_choice.tours.batches'),
        Path(context.path('mode_choice.routing_variables.car')) / 'car_routes.csv',
        context.stage('analysis.counts.target'), links, capacity_period(network_path), vehicle_equivalents(context))


def vehicle_equivalents(context):
    """Use the same fixed road demand and fleet PCUs as the mixed road request."""
    return context.stage("mode_choice.routing.eqasim.background").filter(
        pl.col("mode").is_in(["car", "truck"])).select("identifier", "mode", "pcu")


def validate(context):
    """Watch optional external background data and all produced array artifacts."""
    import hashlib

    implementation = hashlib.sha256()
    for name in ('preprocessing.py', 'preparation.py', 'regions.py', 'routes.py'):
        implementation.update(name.encode())
        implementation.update(Path(__file__).with_name(name).read_bytes())
    root = Path(context.path())
    paths = sorted(root.glob('*.npz')) + sorted(root.glob('*.parquet')) + sorted(root.glob('*.json'))
    extra = context.config('mode_choice_network_background_flow_path')
    if extra:
        paths.append(Path(extra).expanduser().resolve())
    return [implementation.hexdigest(), [[str(path), path.stat().st_mtime_ns, path.stat().st_size] for path in paths]]
