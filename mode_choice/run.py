"""Read tour batches, select/calibrate modes, and merge choices into the population."""
import logging
from pathlib import Path
import polars as pl
from mode_choice.defaults import Defaults, RUN_DEFAULTS, CALIBRATION_DEFAULTS, ROUTING_DEFAULTS, SOURCE_TRIP_ID, SAMPLING_BACKENDS
from mode_choice.calibration import population as calibration
from mode_choice.calibration.evaluation import calibration_budget, calibration_tolerance, expected_shares
from dmc.parameters import Parameters
from mode_choice.selection.mode_choice import ModeChoice
from mode_choice.selection.sampler import TourSampler
from mode_choice.selection.cache import TopologyCache
from mode_choice.routing.eqasim.client import RoutingServer
from scripts.monitoring import monitored
from synthesis.prepared.trips import fixed_mode

logger = logging.getLogger(__name__)


def configure(context):
    from mode_choice.calibration.routing_calibration.settings import Settings as RoutingSettings
    from mode_choice.calibration.speed_calibration.settings import Settings as SpeedSettings
    from mode_choice.routing.outputs import configure as configure_outputs

    configure_outputs(context)
    context.stage("mode_choice.defaults")
    context.stage("synthesis.population.trips_with_departures")
    context.stage("mode_choice.tours.batches")
    context.stage("dmc.parameter_files")
    context.config("random_seed")
    context.config('mode_choice_routing_calibration_enabled', Defaults.mode_choice_routing_calibration_enabled)
    for name, default in {**RUN_DEFAULTS, **CALIBRATION_DEFAULTS}.items():
        context.config(name, default)
    if context.config('mode_choice_sampling_backend') not in SAMPLING_BACKENDS:
        raise ValueError(f'mode_choice_sampling_backend must be one of {SAMPLING_BACKENDS}')

    # The master switch and calibration level gate every fitting dependency.

    if context.config("mode_choice_calibrate_alphas"):
        if expected_shares(context):
            backend = context.config('mode_choice_calibration_expectation_backend')
            if backend not in ('numpy', 'cpp'):
                raise ValueError('mode_choice_calibration_expectation_backend must be numpy or cpp')
            if backend == 'cpp':
                context.stage('mode_choice.calibration.network_calibration.runtime')
                context.config('threads', volatile=True)
        level = calibration.calibration_level(context)
        if level in ('global', 'mixed', 'network'):
            calibration_budget(context, 'global')
            calibration_tolerance(context, 'global')
        if level in ('canton', 'mixed', 'network'):
            calibration_budget(context, 'canton')
            calibration_tolerance(context, 'canton')
        if level in ('mixed', 'network'):
            calibration_budget(context, 'global_refinement')
        context.stage("data.microcensus.shares")
        if level == 'network':
            from mode_choice.calibration.network_calibration.settings import Settings
            settings = Settings.configure(context)
            routing_settings = RoutingSettings.configure(context)
            if routing_settings.calibration_enabled:
                if (not settings.reroute or settings.reroute_storage != 'memory' or settings.method != 'expected'
                        or not expected_shares(context)):
                    raise ValueError('Routing calibration requires expected shares and expected network calibration '
                                     'with mode_choice_network_reroute=true and reroute_storage=memory')
                context.stage('mode_choice.calibration.routing_calibration.preprocessing')
                if SpeedSettings.configure(context).enabled:
                    context.stage('mode_choice.calibration.speed_calibration.preprocessing')
            if settings.reroute:
                context.config('mode_choice_car_routing_backend', Defaults.mode_choice_car_routing_backend)
                if context.config('mode_choice_car_routing_backend') != 'native':
                    raise ValueError('Periodic probability-based network rerouting requires the native car router')
                context.stage('mode_choice.calibration.network_calibration.rerouting.inputs')
                context.stage('mode_choice.routing.native.runtime')
                context.config('threads', volatile=True)
            context.stage('mode_choice.calibration.network_calibration.preprocessing')
            if settings.method == 'expected' and settings.expected_backend == 'cpp':
                context.stage('mode_choice.calibration.network_calibration.runtime')
                context.config('threads', volatile=True)


@monitored
def execute(context):

    # Routing dependencies are complete; release the Java scenario before selection.

    RoutingServer.stop_server()

    # Select modes and keep cleanup active if selection or calibration fails.

    try:
        return run_mode_choice(context)
    finally:
        RoutingServer.stop_server()


def apply_choices(original, choices):
    """Preserve every source trip and its original survey ID; replace modes by key."""
    native = isinstance(original, pl.DataFrame)
    indexed = original if native else pl.from_pandas(original[["trip_id", "mode"]])
    if choices["trip_id"].n_unique() != choices.height:
        raise ValueError("Duplicate mode-choice trip IDs")
    if choices.select("trip_id").join(indexed.select("trip_id"), on="trip_id", how="anti").height:
        raise ValueError("Choices contain unknown trip IDs")
    result = indexed.join(choices.rename({"mode": "chosen_mode"}), on="trip_id", how="left",
                           validate="1:1", maintain_order="left").with_columns(
        pl.when(fixed_mode()).then(pl.col("mode"))
        .otherwise(pl.coalesce("chosen_mode", "mode")).alias("mode")).drop("chosen_mode", "trip_id")
    if not native:
        updated = original.copy()
        updated["mode"] = result["mode"].to_numpy()
        updated = updated.drop(columns="trip_id")
        return updated.rename(columns={SOURCE_TRIP_ID: "trip_id"}) if SOURCE_TRIP_ID in updated.columns else updated
    if SOURCE_TRIP_ID in result.columns:
        result = result.rename({SOURCE_TRIP_ID: "trip_id"})
    return result

def run_mode_choice(context):

    # Read prepared batch paths; routing, costs and availability are already cached.

    paths = context.stage("mode_choice.tours.batches")
    if not paths and context.config("mode_choice_calibrate_alphas"):
        raise ValueError("Cannot calibrate alphas: no eligible population trips")

    # Stream batches, retaining lightweight metadata and bounded sampler caches.

    sampler = TourSampler(
        method=context.config("mode_choice_sampling_method"),
        group_size=context.config("mode_choice_sampling_group_size"),
        backend=context.config("mode_choice_sampling_backend"),
        random_cache_max_values=context.config("mode_choice_random_cache_max_values"),
        random_strategy=context.config("mode_choice_random_strategy"),
        max_trips=context.config("mode_choice_max_trips_per_tour"),
        cache=TopologyCache(context.config("mode_choice_cache_max_entries"), context.config("mode_choice_cache_max_edges")),
    )
    with ModeChoice(paths, context.config("random_seed"), sampler,
                    cache_prepared=(context.config("mode_choice_calibrate_alphas")
                                    and context.config("mode_choice_cache_prepared_batches"))) as model:
        if context.config('mode_choice_calibrate_alphas') and expected_shares(context):
            from mode_choice.selection.expectations import TourExpectations
            native = None
            if context.config('mode_choice_calibration_expectation_backend') == 'cpp':
                from mode_choice.calibration.network_calibration.native_kernel import NativeMoments
                native = NativeMoments(context.stage('mode_choice.calibration.network_calibration.runtime'),
                                       context.config('threads'))
            model.expectation_engine = TourExpectations(sampler, native)
        choices = (calibration.run(context, model, Parameters.from_context(context)) if context.config("mode_choice_calibrate_alphas")
                   else model.run())

    # Publish complete choices before the compatibility merge can encounter source metadata.

    choices.write_parquet(Path(context.path()) / "choices.parquet")

    # Publish complete road demand and reusable calibrated network parameters.

    from mode_choice.routing.outputs import publish
    publish(context)

    # Load source trips only for the final merge, after releasing selection arrays.

    from mode_choice.data.trips import index_source_trips

    original = index_source_trips(context.stage("synthesis.population.trips_with_departures"))
    keys = (original.select("trip_id") if isinstance(original, pl.DataFrame)
            else pl.from_pandas(original[["trip_id"]]))
    domestic = choices.join(keys, on="trip_id", how="semi")
    logger.info("Assigned modes to %d trips (%d domestic, %d external); retained %d domestic source modes. "
                "Topology cache: %s", choices.height, domestic.height, choices.height - domestic.height,
                len(original) - domestic.height, sampler.cache.info())
    return apply_choices(original, domestic)



def validate(context):
    """Invalidate calibrated choices when their counting or fitting helpers change."""
    import hashlib

    implementation = hashlib.sha256()
    root = Path(__file__).parent
    paths = [root / 'routing' / 'outputs.py']
    if context.config('mode_choice_calibrate_alphas'):
        paths += [*sorted((root / 'calibration').glob('*.py')),
                 root / 'selection' / 'mode_choice.py', root / 'tours' / 'prepared.py']
        if context.config('mode_choice_calibration_level') == 'network':
            paths.extend(sorted((root / 'calibration' / 'network_calibration').glob('*.py')))
            paths.extend(sorted((root / 'calibration' / 'network_calibration' / 'rerouting').glob('*.py')))
            paths.append(root / 'selection' / 'expectations.py')
            paths.append(root / 'routing' / 'native' / 'memory.py')
            paths.extend(sorted((root / 'calibration' / 'routing_calibration').glob('*.py')))
            paths.extend(sorted((root / 'calibration' / 'speed_calibration').glob('*.py')))
            paths.append(root / 'routing' / 'native' / 'route_choice.py')
    for path in paths:
        implementation.update(str(path.relative_to(root)).encode())
        implementation.update(path.read_bytes())
    return implementation.hexdigest()
