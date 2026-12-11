"""Stage options and the identifiable, rail-normalized routing coefficients."""
from dataclasses import dataclass, field, asdict
import math

PREFIX = "pt_routing_dib_"
INITIAL = dict(bus=1.10, tram=1., other=1.15, walk=1.35, wait=1.29,
               transfer_rail=.12, transfer_intermodal=.12, transfer_other=.12)
BOUNDS = dict(bus=(.3, 4.), tram=(.3, 4.), other=(.3, 4.), walk=(.5, 6.),
              wait=(1., 6.), transfer_rail=(0., 1.), transfer_intermodal=(0., 1.),
              transfer_other=(0., 1.))


@dataclass
class Settings:
    backend: str = "rust"
    rust_source_path: str = ""
    cargo_binary: str = "cargo"
    javac_binary: str = "javac"
    max_evaluations: int = 1000
    population_size: int = 0
    restarts: int = 1
    sigma: float = .15
    validation_fraction: float = .2
    max_trips: int = 0
    minimum_observations: int = 100
    weekdays: list = field(default_factory=lambda: [1, 2, 3, 4, 5])
    distance_bins_km: list = field(default_factory=lambda: [0, 2, 5, 10, 20, 50, 100])
    initial: dict = field(default_factory=lambda: INITIAL.copy())
    bounds: dict = field(default_factory=lambda: BOUNDS.copy())
    group_weights: dict = field(default_factory=lambda: dict(
        transfers=3., usage=2., distance=2., duration=1., access_egress=1., walk=1., wait=1.))
    bin_balance: float = .5
    prior_weight: float = .001
    startup_timeout: float = 1800.
    evaluation_timeout: float = 1800.
    resume: bool = True
    warm_start_paths: list = field(default_factory=list)
    bootstrap_replicates: int = 100
    objective_profile: str = "legacy"
    transfer_underestimate_multiplier: float = 3.
    rail_overuse_multiplier: float = 3.
    warm_start_seed: dict = field(default_factory=dict)
    warm_replay_limit: int = 16
    warm_covariance: bool = False

    @classmethod
    def from_context(cls, context):
        values = {name: context.config(PREFIX + name) for name in asdict(cls())}
        result = cls(**values)
        if not isinstance(result.warm_covariance, bool):
            raise ValueError('warm_covariance must be boolean')
        if result.warm_covariance and result.objective_profile != 'pt_priorities':
            raise ValueError('Archive covariance requires the PT priority objective')
        if result.objective_profile not in ('legacy', 'pt_priorities'):
            raise ValueError('Unknown objective_profile')
        if result.objective_profile == 'pt_priorities' and result.backend != 'rust':
            raise ValueError('pt_priorities requires Rust in-vehicle metrics')
        if result.warm_replay_limit < 1:
            raise ValueError('warm_replay_limit must be positive')
        for value in [result.transfer_underestimate_multiplier, result.rail_overuse_multiplier]:
            if not math.isfinite(value) or value < 1:
                raise ValueError('Asymmetry multipliers must be finite and >= 1')
        if result.warm_start_seed and (set(result.warm_start_seed) != set(INITIAL) or any(
                not math.isfinite(v) or not result.bounds[k][0] <= v <= result.bounds[k][1]
                for k,v in result.warm_start_seed.items())):
            raise ValueError('Invalid warm_start_seed')
        if result.backend not in ("java", "rust"):
            raise ValueError(PREFIX + "backend must be java or rust")
        for name in ("max_evaluations", "restarts", "minimum_observations", "bootstrap_replicates"):
            value = getattr(result, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(PREFIX + name + " must be a positive integer")
        for name in ("population_size", "max_trips"):
            value = getattr(result, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(PREFIX + name + " must be a nonnegative integer")
        if result.restarts != 1:
            raise ValueError('Automatic restarts are disabled; set pt_routing_dib_restarts: 1')
        if result.population_size == 1:
            raise ValueError("CMA population_size must be zero (automatic) or at least two")
        for name in ("sigma", "startup_timeout", "evaluation_timeout"):
            if not math.isfinite(getattr(result, name)) or getattr(result, name) <= 0:
                raise ValueError(PREFIX + name + " must be positive and finite")
        if not 0 < result.validation_fraction < .5 or not 0 <= result.bin_balance <= 1:
            raise ValueError("Invalid validation fraction or distance-bin balance")
        if not math.isfinite(result.prior_weight) or result.prior_weight < 0:
            raise ValueError("prior_weight must be finite and nonnegative")
        if not isinstance(result.resume, bool):
            raise ValueError("resume must be boolean")
        if not isinstance(result.warm_start_paths, list) or any(not isinstance(path, str) for path in result.warm_start_paths):
            raise ValueError("warm_start_paths must be a list of completed/partial calibration cache directories")
        if not result.weekdays or any(x not in range(1, 8) for x in result.weekdays):
            raise ValueError("weekdays must contain survey day codes 1..7")
        bins = result.distance_bins_km
        if len(bins) < 2 or bins[0] != 0 or any(not math.isfinite(x) for x in bins) or any(a >= b for a, b in zip(bins, bins[1:])):
            raise ValueError("distance_bins_km must increase strictly from zero; overflow is added automatically")
        if set(result.initial) != set(INITIAL) or set(result.bounds) != set(INITIAL):
            raise ValueError("initial and bounds must specify all eight named coefficients")
        for name, value in result.initial.items():
            lo, hi = result.bounds[name]
            if not all(math.isfinite(x) for x in (lo, hi, value)) or not 0 <= lo < hi or not lo <= value <= hi:
                raise ValueError("Invalid bounds/initial value for " + name)
            if not name.startswith("transfer") and lo <= 0:
                raise ValueError("Time disutilities must be strictly positive")
        expected_groups = {'transfers', 'usage', 'in_vehicle'} if result.objective_profile == 'pt_priorities' else set(cls().group_weights)
        if set(result.group_weights) != expected_groups or any(
                not math.isfinite(x) or x <= 0 for x in result.group_weights.values()):
            raise ValueError("group_weights must give positive finite weights to the profile's groups")
        if result.bounds['wait'][0] < 1.:
            raise ValueError("Waiting disutility must be at least 1 per hour, the rail reference cost")
        return result


def routing_parameters(parameters):
    """Return the existing config writer's schema, in utility units per hour."""
    return dict(travelTimeRail_u_h=-1., travelTimeBus_u_h=-parameters["bus"],
                travelTimeTram_u_h=-parameters["tram"], travelTimeSubway_u_h=-parameters["tram"],
                travelTimeOther_u_h=-parameters["other"], walkTime_u_h=-parameters["walk"],
                waitTime_u_h=-parameters["wait"], perTransfer_u=0.,
                **{"raptorPenalties:" + name: parameters[name] for name in parameters if name.startswith("transfer_")})
