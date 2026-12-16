"""Single source for population mode-choice defaults and policy constants.

Fitted coefficients/scales stay in the DMC parameter files; shared estimation
settings come from dmc.static_parameters. Override runtime defaults in your configuration (config.yml).
"""
from matsim.config.tools import PT_PRICING_FILES, PT_PRICING_MODULE
from scripts.monitoring import monitored
from synthesis.prepared.schema import PRIMARY_HOME_PURPOSE


class Defaults:
    """Configuration defaults only; stages declare them conditionally in configure.

    Attribute names are the exact YAML option names. Required pipeline inputs
    (threads, random_seed, data_path, etc.) deliberately have no invented defaults.
    Physical/model constants remain at module scope below this class.
    """

    # Population utilities and tour selection.

    # Average walking speed for Python routing, in metres/second.
    # Allowed: Finite number > 0.
    walk_speed_m_per_s = 1.3

    # Multiplier from straight-line to routed walking distance.
    # Allowed: Finite number > 0.
    walk_distance_factor = 1.3

    # Average cycling speed for Python routing, in metres/second.
    # Allowed: Finite number > 0.
    bike_speed_m_per_s = 4.0

    # Multiplier from straight-line to routed cycling distance.
    # Allowed: Finite number > 0.
    bike_distance_factor = 1.4

    # Include distance-dependent monetary-cost interactions in utilities.
    # Allowed: True or False.
    distance_cost_interaction = True

    # Include income-dependent monetary-cost interactions in utilities.
    # Allowed: True or False.
    income_cost_interaction = True

    # Use population income in the mode-choice utility specification.
    # Allowed: True or False.
    use_income_in_dmc = True

    # Maximum complete persons per prepared batch, not trips.
    # Allowed: Integer > 0.
    mode_choice_person_batch_size = 15000

    # Method for drawing feasible tour alternatives.
    # Allowed: 'gumbel' or 'probability'.
    mode_choice_sampling_method = 'gumbel'

    # Maximum trips per computational segment; continuity spans segments.
    # Allowed: Integer > 0.
    mode_choice_max_trips_per_tour = 8

    # Maximum retained tour-topology cache entries; zero disables retention.
    # Allowed: Integer >= 0.
    mode_choice_cache_max_entries = 1024

    # Maximum retained topology edges; zero disables retention.
    # Allowed: Integer >= 0.
    mode_choice_cache_max_edges = 200000

    # Maximum cached random values; circular sampling requires a positive size.
    # Allowed: Integer >= 0.
    mode_choice_random_cache_max_values = 4000000

    # Use independent tour draws or windows of a reusable circular random tape.
    # Allowed: 'circular' or 'independent'.
    mode_choice_random_strategy = 'circular'

    # Retain prepared utilities and tour grouping between calibration evaluations.
    # Allowed: True or False.
    mode_choice_cache_prepared_batches = True

    # Maximum equal-topology tours sampled together.
    # Allowed: Integer > 0.
    mode_choice_sampling_group_size = 512

    # Numerical backend used for final tour sampling.
    # Allowed: 'jax' or 'numpy'.
    mode_choice_sampling_backend = 'jax'

    # Tour-plan samples retained when exporting plan probabilities.
    # Allowed: Integer > 0.
    mode_choice_plan_draws = 6


    # Mode-share calibration.

    # Use exact tour expectations or sampled choices to fit mode shares.
    # Allowed: 'expected' or 'sampled'.
    mode_choice_calibration_share_method = 'expected'

    # Backend computing exact tour probabilities for share calibration.
    # Allowed: 'cpp' or 'numpy'.
    mode_choice_calibration_expectation_backend = 'cpp'

    # Enable population ASC calibration before final mode sampling.
    # Allowed: True or False.
    mode_choice_calibrate_alphas = True

    # Fit national, canton, mixed, or mixed-plus-network constants.
    # Allowed: 'global', 'canton', 'mixed', or 'network'.
    mode_choice_calibration_level = 'network'

    # Legacy shared ceiling applied to each mode-share calibration phase.
    # Allowed: Integer > 0.
    mode_choice_calibration_max_evaluations = 50

    # Maximum national share evaluations before canton calibration.
    # Allowed: Integer from 1 to CALIBRATION_GLOBAL_MAX_EVALUATIONS.
    mode_choice_calibration_global_max_evaluations = 20

    # Maximum canton share calibration rounds.
    # Allowed: Integer from 1 to CALIBRATION_CANTON_MAX_EVALUATIONS.
    mode_choice_calibration_canton_max_evaluations = 50

    # Maximum national refinement evaluations after canton calibration.
    # Allowed: Integer from 1 to CALIBRATION_GLOBAL_REFINEMENT_MAX_EVALUATIONS.
    mode_choice_calibration_global_refinement_max_evaluations = 5

    # Maximum absolute national mode-share error, as a fraction.
    # Allowed: Finite number in (0, 1).
    mode_choice_calibration_tolerance = 0.001

    # Maximum absolute canton mode-share error, as a fraction.
    # Allowed: Finite number in (0, 1).
    mode_choice_calibration_canton_tolerance = 0.002


    # Routing backends.

    # Maximum trip requests in one external routing batch.
    # Allowed: Integer > 0.
    mode_choice_routing_batch_size = 2048

    # Router used for car alternatives and their road itineraries.
    # Allowed: 'native', 'java', or 'pandana'; network calibration needs paths.
    mode_choice_car_routing_backend = 'native'

    # Optional MATSim linkstats file for time-dependent Pandana routing.
    # Allowed: String; '' uses the automatic/default source.
    mode_choice_car_linkstats_path = ''

    # Optional MATSim events file supplying congested Java travel times.
    # Allowed: String; '' uses the automatic/default source.
    mode_choice_car_events_path = ''

    # Walking variables from the shared prepared tables, or a separate router.
    # Allowed: 'precomputed', 'python', 'java', 'osrm', 'valhalla', or 'graphhopper'.
    mode_choice_walk_routing_backend = 'precomputed'

    # Cycling variables from the shared prepared tables, or a separate router.
    # Allowed: 'precomputed', 'python', 'java', 'osrm', 'valhalla', or 'graphhopper'.
    mode_choice_bike_routing_backend = 'precomputed'

    # Enable macroscopic assignment when routing road demand.
    # Allowed: True or False.
    use_marouter_in_mode_choice = True

    # Router used for public-transport alternatives.
    # Allowed: 'java', 'flash', or alias 'flash_tb'.
    mode_choice_pt_routing_backend = 'java'

    # PT fare provider; None selects Java with Java routing, otherwise Python.
    # Allowed: None, 'java', or 'python'.
    mode_choice_pt_price_backend = None


    # Java multimodal server.

    # Maximum wait for Java router readiness, in seconds.
    # Allowed: Finite number > 0.
    mode_choice_server_startup_timeout = 1800.0

    # Maximum wait for one Java CSV routing request, in seconds.
    # Allowed: Finite number > 0.
    mode_choice_server_request_timeout = 86400.0

    # Maximum wait for Java router shutdown, in seconds.
    # Allowed: Finite number > 0.
    mode_choice_server_shutdown_timeout = 30.0

    # Delay between router readiness checks, in seconds.
    # Allowed: Finite number > 0.
    mode_choice_server_poll_interval = 0.5

    # Bytes read per server-output chunk.
    # Allowed: Integer > 0.
    mode_choice_server_chunk_size = 65536

    # Assignment iterations requested from the Java MARouter.
    # Allowed: Integer > 0.
    mode_choice_marouter_iterations = 3

    # Use the optional Rust PT engine inside the Java routing server.
    # Allowed: True or False.
    mode_choice_use_rust_pt_router = False


    # Native road assignment.

    # Maximum initial hourly assignment iterations; zero keeps free-flow assignment.
    # Allowed: Integer >= 0.
    mode_choice_native_max_iterations = 20

    # Relative assignment-flow convergence threshold.
    # Allowed: Finite number > 0.
    mode_choice_native_gap_tolerance = 0.01

    # Relative network travel-time convergence threshold.
    # Allowed: Finite number > 0.
    mode_choice_native_time_tolerance = 0.01

    # EMA weight of the newly computed hourly BPR travel time.
    # Allowed: Finite number in (0, 1].
    mode_choice_native_smoothing = 0.5

    # Nonnegative BPR congestion coefficient.
    # Allowed: Finite number >= 0.
    mode_choice_native_bpr_alpha = 0.15

    # Positive BPR volume/capacity exponent.
    # Allowed: Finite number > 0.
    mode_choice_native_bpr_beta = 4.0

    # Congestion-speed floor in km/h; never accelerates slower baseline links.
    # Allowed: Finite number > 0.
    mode_choice_native_min_speed_kmh = 2.0

    # Fraction of trips monitored for assignment convergence.
    # Allowed: Finite number in (0, 1].
    mode_choice_native_monitor_fraction = 0.05

    # Truck speed cap in metres/second.
    # Allowed: Finite number > 0.
    mode_choice_native_truck_max_speed = 22.22222222222222

    # Optional local checkout of the pinned RoutingKit source.
    # Allowed: String; '' uses the automatic/default source.
    mode_choice_native_source_path = ''

    # C++ compiler used to build native road routing.
    # Allowed: Compiler executable name or path.
    mode_choice_native_cxx = 'g++'

    # Enforce immediate next-link turn restrictions in native routing.
    # Allowed: True or False.
    mode_choice_native_turn_restrictions = True


    # Network ASC calibration.

    # Share each additional car ASC across a person's day or one complete tour.
    # Allowed: 'agent' or 'tour'.
    mode_choice_network_asc_scope = 'agent'

    # Traffic-count discrepancy objective used by network calibration.
    # Allowed: 'mse' or 'geh'.
    mode_choice_network_count_loss = 'mse'

    # Refresh congestion and itineraries during expected network calibration.
    # Allowed: True or False.
    mode_choice_network_reroute = True

    # Keep intermediate route/state data in memory or private files.
    # Allowed: 'memory' or 'files'.
    mode_choice_network_reroute_storage = 'memory'

    # Initial optimizer evaluations before the first accepted-step rerouting boundary.
    # Allowed: Integer > 0.
    mode_choice_network_reroute_warmup_evaluations = 20

    # Accepted joint optimizer steps between network refreshes.
    # Allowed: Integer > 0.
    mode_choice_network_reroute_interval = 10

    # Calibrate using exact expected vehicle flows or repeated sampled populations.
    # Allowed: 'expected' or 'sampled'; rerouting requires 'expected'.
    mode_choice_network_method = 'expected'

    # Backend for exact tour moments and their derivatives.
    # Allowed: 'cpp' or 'numpy'.
    mode_choice_network_expected_backend = 'cpp'

    # L2 shrinkage strength for agent/tour car ASCs.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_prior = 0.01

    # L2 shrinkage strength for jointly optimized canton adjustments.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_canton_prior = 0.001

    # Absolute bound on additional canton constants, in utility units.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_canton_bound = 6.0

    # H3 spatial shrinkage strength; zero disables this prior.
    # Allowed: Finite number >= 0.
    mode_choice_network_expected_spatial_prior = 0.01

    # Maximum L-BFGS iterations per constrained subproblem.
    # Allowed: Integer > 0.
    mode_choice_network_expected_inner_iterations = 25

    # Maximum line-search trials per L-BFGS step.
    # Allowed: Integer > 0.
    mode_choice_network_expected_max_line_search = 40

    # Maximum optimization starts per fixed assignment.
    # Allowed: Integer > 0.
    mode_choice_network_expected_starts = 2

    # Seeded perturbation scale when restarting optimization.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_restart_scale = 0.25

    # Maximum augmented-constraint rounds per assignment.
    # Allowed: Integer > 0.
    mode_choice_network_expected_constraint_rounds = 8

    # Initial penalty weight for canton-share constraint violations.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_share_penalty = 100.0

    # Canton-share objective weight outside its tolerance band; zero disables it.
    # Allowed: Finite number >= 0.
    mode_choice_network_expected_canton_objective_weight = 1.0

    # Multiplier increasing the constraint penalty between rounds.
    # Allowed: Finite multiplier >= 1.
    mode_choice_network_expected_penalty_growth = 5.0

    # L-BFGS projected-gradient stopping threshold.
    # Allowed: Finite number > 0.
    mode_choice_network_expected_gradient_tolerance = 1e-05

    # Additional weight on count errors outside the GEH acceptance band.
    # Allowed: Finite number >= 0.
    mode_choice_network_expected_hinge_weight = 1.0

    # Maximum independent-trip relaxation iterations; zero skips refinement.
    # Allowed: Integer >= 0.
    mode_choice_network_relaxation_iterations = 20

    # Primal/dual tolerance of the optimistic fixed-route relaxation.
    # Allowed: Finite number > 0.
    mode_choice_network_relaxation_tolerance = 0.0001

    # Overall network evaluation budget, including final population sampling.
    # Allowed: Integer >= 2 for expected calibration; >= 1 for sampled calibration.
    mode_choice_network_max_evaluations = 200

    # Relative traffic-count error threshold for network convergence.
    # Allowed: Finite number > 0.
    mode_choice_network_tolerance = 0.05

    # Initial learning rate for sampled network ASC feedback.
    # Allowed: Finite number > 0.
    mode_choice_network_learning_rate = 4.0

    # Final sampled-feedback learning rate under the linear schedule.
    # Allowed: Finite number > 0.
    mode_choice_network_final_learning_rate = 0.5

    # Schedule used to reduce sampled-feedback learning rates.
    # Allowed: 'linear' or 'exponential'.
    mode_choice_network_learning_rate_schedule = 'linear'

    # Sampled network evaluations between canton correction passes.
    # Allowed: Integer > 0.
    mode_choice_network_canton_interval = 5

    # Maximum share evaluations in each sampled canton correction pass.
    # Allowed: Integer > 0.
    mode_choice_network_canton_max_evaluations = 50

    # Mode-share tolerance used by sampled canton correction passes.
    # Allowed: Finite number > 0.
    mode_choice_network_canton_tolerance = 0.002

    # Allowed absolute canton-share mismatch during network optimization.
    # Allowed: Finite number in (0, 1).
    mode_choice_network_canton_share_tolerance = 0.01

    # GEH threshold used to classify a counting point as fitted.
    # Allowed: Finite number > 0.
    mode_choice_network_geh_threshold = 5.0

    # Required fraction of counted links meeting the GEH threshold.
    # Allowed: Finite number in (0, 1].
    mode_choice_network_geh_target_fraction = 0.85

    # Per-update multiplier for the exponential sampled-feedback schedule.
    # Allowed: Finite number in (0, 1].
    mode_choice_network_learning_rate_decay = 0.97

    # Maximum absolute sampled-feedback ASC change per update.
    # Allowed: Finite number > 0.
    mode_choice_network_max_step = 0.3

    # Absolute car ASC bound, for the selected agent or tour scope.
    # Allowed: Finite number > 0.
    mode_choice_network_max_person_asc = 3.0

    # Clip bound on logarithmic count errors used by sampled feedback.
    # Allowed: Finite number > 0.
    mode_choice_network_max_log_error = 1.5

    # Positive flow stabilizer for logarithmic count comparisons.
    # Allowed: Finite number > 0.
    mode_choice_network_epsilon = 0.1

    # Increasing H3 resolutions used for spatial regularization and feedback.
    # Allowed: Nonempty, strictly increasing integer list/tuple in [0, 15].
    mode_choice_network_h3_resolutions = (6, 7, 8)

    # Network evaluation boundaries activating successive H3 resolutions.
    # Allowed: Increasing integers >= 2; one fewer boundary than H3 resolutions.
    mode_choice_network_h3_refinement_evaluations = (11, 51)

    # Evidence shrinkage for low-support OD groups; zero disables it.
    # Allowed: Finite number >= 0.
    mode_choice_network_od_shrinkage = 20.0

    # Use route-influence optimization or aggregate OD feedback for sampled updates.
    # Allowed: 'route' or 'od'.
    mode_choice_network_update_method = 'route'

    # Maximum sparse route-response solver iterations.
    # Allowed: Integer > 0.
    mode_choice_network_solver_max_iterations = 20

    # Positive ridge penalty for the sampled route-response solver.
    # Allowed: Finite number > 0.
    mode_choice_network_solver_ridge = 0.01

    # Sampled response-probability prior strength; zero disables it.
    # Allowed: Finite number >= 0.
    mode_choice_network_probability_prior = 20.0

    # Probability floor used when approximating sampled car responses.
    # Allowed: Finite number in (0, 0.5).
    mode_choice_network_min_car_probability = 0.01

    # Weight of direct route evidence versus shared OD feedback.
    # Allowed: Finite number in [0, 1].
    mode_choice_network_individual_route_weight = 0.5

    # Volume weighting exponent at coarse H3 scales.
    # Allowed: Finite number >= 0.
    mode_choice_network_coarse_volume_exponent = 0.5

    # Adapt the sampled-feedback step size using evaluated improvements.
    # Allowed: True or False.
    mode_choice_network_adaptive_step = False

    # Soft daily capacity-overload penalty; zero disables it.
    # Allowed: Finite number >= 0.
    mode_choice_network_capacity_penalty = 1.0

    # Allowed relative daily capacity overshoot.
    # Allowed: Finite number >= 0.
    mode_choice_network_capacity_tolerance = 0.05

    # Maximum numeric batch cache in MiB; zero streams batches without retention.
    # Allowed: Integer >= 0.
    mode_choice_network_cache_max_mb = 64

    # Backend accumulating realized network passages.
    # Allowed: 'numpy' or 'jax'.
    mode_choice_network_backend = 'numpy'

    # Optional CSV of fixed background flows; incompatible with periodic rerouting.
    # Allowed: String; '' uses the automatic/default source.
    mode_choice_network_background_flow_path = ''

    # C++ compiler used to build the tour-expectation calibration kernel.
    # Allowed: Compiler executable name or path.
    mode_choice_network_cxx = 'g++'


    # Route preference calibration.

    # Fit route utility coefficients before agent/tour ASC calibration.
    # Allowed: True or False.
    mode_choice_routing_calibration_enabled = True

    # Maximum alternating mixed-share, route and speed calibration passes.
    # Allowed: Integer > 0.
    mode_choice_routing_calibration_rounds = 15

    # Maximum route-preference objective evaluations per pass.
    # Allowed: Integer > 0.
    mode_choice_routing_calibration_max_evaluations = 40

    # Relative route-objective improvement threshold.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_tolerance = 0.001

    # Regularization strength for routing coefficients.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_prior = 0.01

    # Initial routing-coefficient trust-region radius.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_trust_radius = 0.5

    # Minimum radius before route-parameter search stops.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_min_trust_radius = 0.01

    # Maximum distinct route alternatives retained per road trip.
    # Allowed: Integer in [1, 16].
    mode_choice_routing_calibration_max_paths = 10

    # Randomized path probes per trip during alternative generation only.
    # Allowed: Integer in [0, 32].
    mode_choice_routing_calibration_random_probes = 10

    # Relative generalized-cost perturbation for generating alternatives only.
    # Allowed: Finite number in [0, 1].
    mode_choice_routing_calibration_cost_noise = 0.3

    # Maximum alternative/base generalized-cost ratio.
    # Allowed: Finite ratio >= 1.
    mode_choice_routing_calibration_max_detour = 1.5

    # Route-choice softmax temperature, in generalized-cost seconds.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_temperature = 120.0

    # Maximum cached assignment iterations per route-parameter trial.
    # Allowed: Integer > 0.
    mode_choice_routing_calibration_assignment_iterations = 24

    # Convergence tolerance of cached route-pool assignment.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_assignment_tolerance = 0.01

    # Maximum route-pool storage in GiB.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_max_pool_gib = 96.0

    # Optional explicit coefficient bounds in distance/motorway/primary/city order.
    # Allowed: None or four finite nonnegative (lower, upper) pairs with lower < upper.
    mode_choice_routing_calibration_bounds = None

    # Minimum distance coefficient as a fraction of its initial calibrated reference.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_distance_min_fraction = 0.1

    # Maximum distance coefficient as a fraction of its initial calibrated reference.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_distance_max_fraction = 1.0

    # Default upper bound on each hierarchy/city penalty coefficient.
    # Allowed: Finite number > 0.
    mode_choice_routing_calibration_penalty_max = 0.5


    # Free-speed calibration.

    # Fit road free-speed factors against historical travel-time observations.
    # Allowed: True or False.
    mode_choice_speed_enabled = True

    # Lower bound on all road-category/centre speed factors.
    # Allowed: Finite number in (0, 1], below maximum_factor.
    mode_choice_speed_minimum_factor = 0.5

    # Upper bound on all road-category/centre speed factors.
    # Allowed: Finite number >= 1, above minimum_factor.
    mode_choice_speed_maximum_factor = 1.5

    # EMA weight of newly fitted speed factors between calibration passes.
    # Allowed: Finite number in (0, 1].
    mode_choice_speed_damping = 0.5

    # Regularization strength toward unit speed factors.
    # Allowed: Finite number > 0.
    mode_choice_speed_prior = 0.01

    # Maximum speed-objective evaluations per calibration pass.
    # Allowed: Integer > 0.
    mode_choice_speed_max_evaluations = 50

    # Maximum probe route/observed distance ratio retained for speed fitting.
    # Allowed: Finite ratio >= 1.
    mode_choice_speed_max_distance_ratio = 1.5


    # FLASH public transport.

    # Optional local checkout of the pinned FLASH-TB source.
    # Allowed: String; '' uses the automatic/default source.
    flash_tb_source_path = ''

    # C++ compiler used to build the FLASH-TB adapter.
    # Allowed: Compiler executable name or path.
    flash_tb_cxx = 'g++'

    # Optional include directory containing NUMA headers.
    # Allowed: String; '' uses the automatic/default source.
    flash_tb_numa_include = ''

    # GTFS input subdirectory below data_path.
    # Allowed: String naming the input file or directory.
    gtfs_folder = 'gtfs'

    # Configured merged GTFS dataset name; empty uses upstream feed selection.
    # Allowed: String; '' uses the automatic/default source.
    gtfs_name = ''

    # Geneva GTFS archive filename used to identify timetable input sources.
    # Allowed: String naming the input file or directory.
    gtfs_tpg_file = 'gtfs_tpg_theorique_jour_ouvre.zip'

    # Shared GTFS service date or automatic day-selection policy.
    # Allowed: A service date or an automatic policy supported by data.gtfs.cleaned.
    gtfs_date = 'dayWithMostServices'

    # Explicit FLASH service date; empty inherits gtfs_date.
    # Allowed: '' to inherit, or a service date formatted YYYYMMDD or YYYY-MM-DD.
    flash_tb_date = ''

    # Worker threads for timetable preprocessing.
    # Allowed: Integer > 0.
    flash_tb_preprocessing_threads = 1

    # Number of timetable partition cells.
    # Allowed: Integer >= 2.
    flash_tb_partition_cells = 32

    # Maximum access/egress stops considered per PT endpoint.
    # Allowed: Integer > 0.
    flash_tb_access_stops = 4

    # Maximum PT queries submitted together.
    # Allowed: Integer > 0.
    flash_tb_query_batch_size = 10000

    # Save selected PT itineraries along with query variables.
    # Allowed: True or False.
    flash_tb_save_journeys = False

    # PT query threads; None inherits the pipeline threads setting.
    # Allowed: None to inherit threads, or an integer >= 1.
    flash_tb_query_threads = None

    # Maximum walking access/egress distance to PT stops, in metres.
    # Allowed: Finite number > 0.
    flash_tb_max_access_distance_m = 1500.0

    # Walking speed for PT access/egress, in metres/second.
    # Allowed: Finite number > 0.
    flash_tb_walk_speed_m_per_s = 1.3

    # Straight-line walking-distance multiplier for PT access/egress.
    # Allowed: Finite number > 0.
    flash_tb_walk_detour_factor = 1.3


    # OSM active routing.

    # Maximum sampled requests per mode in active-router benchmarks.
    # Allowed: Integer > 0.
    active_routing_benchmark_trips_per_mode = 500

    # Optional elevation observations CSV for building Valhalla terrain tiles.
    # Allowed: String; '' uses the automatic/default source.
    active_valhalla_elevation_csv = ''

    # Optional existing Valhalla Skadi elevation-tile directory.
    # Allowed: String; '' uses the automatic/default source.
    active_valhalla_skadi_dir = ''

    # Optional existing GraphHopper adapter JAR, bypassing its build.
    # Allowed: String; '' uses the automatic/default source.
    active_graphhopper_jar = ''

    # Include elevation when preparing the GraphHopper active-mode graph.
    # Allowed: True or False.
    active_graphhopper_elevation = False

    # Heap limit for GraphHopper preparation and routing.
    # Allowed: Positive JVM heap size string, e.g. '12G'.
    active_graphhopper_memory = '12G'

    # Use external OSM extracts for active routing rather than the domestic extract.
    # Allowed: True or False.
    active_osm_external = False

    # Active mode whose OSRM graph is prepared.
    # Allowed: 'walk' or 'bike'.
    active_osrm_mode = 'walk'

    # OSRM graph preprocessing and query algorithm.
    # Allowed: 'MLD' or 'CH'.
    active_osrm_algorithm = 'MLD'

    # Optional directory of OSRM executables; empty searches PATH.
    # Allowed: String; '' uses the automatic/default source.
    active_osrm_bin_dir = ''

    # Optional OSRM Lua profile directory; empty uses installed profiles.
    # Allowed: String; '' uses the automatic/default source.
    active_osrm_profiles_dir = ''


    # Shared scenario options used by mode choice.

    # Include eligible external French residents in population mode choice.
    # Allowed: True or False.
    include_external_population = True

    # Request road-route artifacts needed by downstream SUMO preparation.
    # Allowed: True or False.
    prepare_sumo = False

    # Java router heap limit using JVM memory notation.
    # Allowed: Positive JVM heap size string, e.g. '50G'.
    java_memory = '50G'

    # Optional newer OSM file used for current tags and restrictions.
    # Allowed: None or an OSM filename/path string.
    latest_osm_for_correction = None

    # Input OSM filename, or filenames, resolved below data_path/osm.
    # Allowed: OSM filename string or nonempty list of filenames.
    osm_file = 'switzerland-latest.osm.gz'


MODES = ("car", "pt", "bike", "walk", "car_passenger")
VEHICLE_MODES = {MODES.index("car"): 0, MODES.index("bike"): 1}
SAMPLING_METHODS = ("probability", "gumbel")

PERSON_BATCH_SIZE = Defaults.mode_choice_person_batch_size
ROUTING_BATCH_SIZE = Defaults.mode_choice_routing_batch_size
SAMPLING_METHOD = Defaults.mode_choice_sampling_method
SAMPLING_BACKEND = Defaults.mode_choice_sampling_backend
MAX_TRIPS_PER_SEGMENT = Defaults.mode_choice_max_trips_per_tour
CACHE_MAX_ENTRIES = Defaults.mode_choice_cache_max_entries
CACHE_MAX_EDGES = Defaults.mode_choice_cache_max_edges
RANDOM_CACHE_MAX_VALUES = Defaults.mode_choice_random_cache_max_values
RANDOM_STRATEGY = Defaults.mode_choice_random_strategy
SAMPLING_GROUP_SIZE = Defaults.mode_choice_sampling_group_size
SAMPLING_WORKSPACE_BYTES = 32 * 1024 * 1024
SAMPLING_BACKENDS = ('numpy', 'jax')
JAX_SAMPLING_MAX_KERNELS = 16
JAX_SAMPLING_MIN_TOURS = 256
JAX_SAMPLING_MAX_TRIPS = 8
CALIBRATION_GLOBAL_MAX_EVALUATIONS = Defaults.mode_choice_calibration_global_max_evaluations
CALIBRATION_CANTON_MAX_EVALUATIONS = Defaults.mode_choice_calibration_canton_max_evaluations
CALIBRATION_GLOBAL_REFINEMENT_MAX_EVALUATIONS = Defaults.mode_choice_calibration_global_refinement_max_evaluations
CALIBRATION_CANTON_CONVERGED_FRACTION = 0.85

RUN_DEFAULTS = {
    'walk_speed_m_per_s': Defaults.walk_speed_m_per_s,
    'walk_distance_factor': Defaults.walk_distance_factor,
    'bike_speed_m_per_s': Defaults.bike_speed_m_per_s,
    'bike_distance_factor': Defaults.bike_distance_factor,
    'distance_cost_interaction': Defaults.distance_cost_interaction,
    'income_cost_interaction': Defaults.income_cost_interaction,
    'use_income_in_dmc': Defaults.use_income_in_dmc,
    'mode_choice_person_batch_size': Defaults.mode_choice_person_batch_size,
    'mode_choice_sampling_method': Defaults.mode_choice_sampling_method,
    'mode_choice_max_trips_per_tour': Defaults.mode_choice_max_trips_per_tour,
    'mode_choice_cache_max_entries': Defaults.mode_choice_cache_max_entries,
    'mode_choice_cache_max_edges': Defaults.mode_choice_cache_max_edges,
    'mode_choice_random_cache_max_values': Defaults.mode_choice_random_cache_max_values,
    'mode_choice_random_strategy': Defaults.mode_choice_random_strategy,
    'mode_choice_cache_prepared_batches': Defaults.mode_choice_cache_prepared_batches,
    'mode_choice_sampling_group_size': Defaults.mode_choice_sampling_group_size,
    'mode_choice_sampling_backend': Defaults.mode_choice_sampling_backend,
}
# Population ASC calibration; independent of MATSim's own calibration.
CALIBRATION_DEFAULTS = {
    'mode_choice_calibration_share_method': Defaults.mode_choice_calibration_share_method,
    'mode_choice_calibration_expectation_backend': Defaults.mode_choice_calibration_expectation_backend,
    'mode_choice_calibrate_alphas': Defaults.mode_choice_calibrate_alphas,
    'mode_choice_calibration_level': Defaults.mode_choice_calibration_level,
    'mode_choice_calibration_max_evaluations': Defaults.mode_choice_calibration_max_evaluations,
    'mode_choice_calibration_global_max_evaluations': Defaults.mode_choice_calibration_global_max_evaluations,
    'mode_choice_calibration_canton_max_evaluations': Defaults.mode_choice_calibration_canton_max_evaluations,
    'mode_choice_calibration_global_refinement_max_evaluations': Defaults.mode_choice_calibration_global_refinement_max_evaluations,
    'mode_choice_calibration_tolerance': Defaults.mode_choice_calibration_tolerance,
    'mode_choice_calibration_canton_tolerance': Defaults.mode_choice_calibration_canton_tolerance,
}
CALIBRATION_LEVELS = ("global", "canton", "mixed", "network")
CALIBRATION_CANTON_COLUMN = "canton_name_en"
CANTON_ALPHA_KEYS = {mode: f"swissCanton.{'cp' if mode == 'car_passenger' else mode}" for mode in MODES}
CALIBRATION_REFERENCE_MODE = "pt"
CALIBRATION_REFERENCE_INDEX = MODES.index(CALIBRATION_REFERENCE_MODE)
CALIBRATION_SHARE_FLOOR = 1e-6
CALIBRATION_MAX_INERTIA = 0.5
CALIBRATION_MIN_DISTANCE_KM = 1e-3
ALPHA_KEYS = {mode: f"{'cp' if mode == 'car_passenger' else mode}.alpha_u" for mode in MODES}
CALIBRATION_COLUMNS = (
    "person_id", "trip_index", "tour_index", "preceding_purpose",
    "origin_x", "origin_y", "destination_x", "destination_y",
    "euclidean_distance_km", *(f"utility_{mode}" for mode in MODES),
)
CAR_ROUTING_BACKENDS = ("java", "pandana", "native")
ACTIVE_ROUTING_BACKENDS = ("precomputed", "java", "python", "osrm", "valhalla", "graphhopper")
ACTIVE_ROUTING_DEFAULTS = {
    'mode_choice_walk_routing_backend': Defaults.mode_choice_walk_routing_backend,
    'mode_choice_bike_routing_backend': Defaults.mode_choice_bike_routing_backend,
}
ROUTING_DEFAULTS = {
    'mode_choice_routing_batch_size': Defaults.mode_choice_routing_batch_size,
    'mode_choice_car_routing_backend': Defaults.mode_choice_car_routing_backend,
    'mode_choice_car_linkstats_path': Defaults.mode_choice_car_linkstats_path,
    'mode_choice_car_events_path': Defaults.mode_choice_car_events_path,
}
HOURS_PER_DAY = 24
SECONDS_PER_HOUR = 3600
LINKSTATS_MIN_SPEED_M_PER_S = 1 / 3.6
LINKSTATS_TIME_COLUMNS = tuple(f"TRAVELTIME{hour}-{hour + 1}avg" for hour in range(HOURS_PER_DAY))
SPATIAL_MAX_THREADS = 8
DISTANCE_COST_INTERACTION = RUN_DEFAULTS["distance_cost_interaction"]
INCOME_COST_INTERACTION = RUN_DEFAULTS["income_cost_interaction"]

HOME_PURPOSES = ("home", "home_secondary")
TOUR_HOME_PURPOSE = PRIMARY_HOME_PURPOSE
WORK_PURPOSES = ("work", "work_secondary")
DESTINATION_PURPOSES = {
    "home": HOME_PURPOSES, "work": WORK_PURPOSES,
    "education": ("education", "education_secondary"),
    "shopping": ("shop", "shopping"), "leisure": ("leisure",), "other": ("other",),
}
CITY_IDS = {"zurich": 261, "bern": 351, "luzern": 1061, "basel": 2701, "lausanne": 5586, "geneva": 6621}
PT_GA = (1,)
PT_HALBTAX = (3, 4)
PT_VERBUND = (2, 4)
# Match the subscriptions attribute written by matsim.scenario.population.
PT_SUBSCRIPTIONS = {0: "none", 1: "GA", 2: "VA", 3: "HT", 4: "VA+HT"}

DRIVING_AGE = 18
RETIRED_AGE = 65
JUNIOR_AGE = 16
ADULT_AGE_REFERENCE = 17
CP_DISTANCE_REFERENCE_KM = 50.0
POWER_FLOOR = 1e-300
OECD_ADDITIONAL_ADULT_WEIGHT = 0.5
OECD_CHILD_WEIGHT = 0.3

MIN_MOTORIZED_TOUR_TIME_MIN = 0.5
MAX_ROUTED_TIME_MIN = 300.0
# Finite sentinel for failed routes; availability also excludes these explicitly.
UNROUTABLE_TIME_MIN = 1e9
MIN_MOTORIZED_TOUR_DISTANCE_KM = 0.05
MAX_PT_TRANSFERS = 6
MAX_PT_TRANSFER_TIME_MIN = 60.0
MAX_BIKE_DISTANCE_KM = 12.0
PARKING_START_S = 8 * 3600
PARKING_END_S = 19 * 3600
PARKING_MAX_DURATION_MIN = (PARKING_END_S - PARKING_START_S) / 60
PARKING_FREE_HOURS = 1.0
PARKING_MAX_COST_CHF = 40.0


@monitored
def execute(context):
    """Synpp dependency: changing defaults invalidates mode-choice stages."""
    return {**RUN_DEFAULTS, **CALIBRATION_DEFAULTS}

ROUTER_SERVER_CLASS = "org.eqasim.switzerland.ch_cmdp.utils.routing.multimodalRouter.RunServer"
ROUTER_SERVER_MODES = ("car", "truck", "car_passenger", "pt", "walk", "bike")
SERVER_DEFAULTS = {
    'mode_choice_server_startup_timeout': Defaults.mode_choice_server_startup_timeout,
    'mode_choice_server_request_timeout': Defaults.mode_choice_server_request_timeout,
    'mode_choice_server_shutdown_timeout': Defaults.mode_choice_server_shutdown_timeout,
    'mode_choice_server_poll_interval': Defaults.mode_choice_server_poll_interval,
    'mode_choice_server_chunk_size': Defaults.mode_choice_server_chunk_size,
}
SERVER_HEALTH_TIMEOUT = 2.0

SERVER_LOG_FILENAME_FORMAT = "server_logs_starting_at_%Y-%m-%d_%H-%M-%S_%f_UTC.logs"
ROUTING_COST_FILENAME = "cost.parquet"
# Files read by MultiModeRouter, relative to the original MATSim config.
ROUTER_CONFIG_INPUTS = {
    "transit": ("transitScheduleFile", "vehiclesFile"),
    PT_PRICING_MODULE: tuple(PT_PRICING_FILES),
    "swissRustRouting": ("libraryPath", "installationDirectory", "sourceDirectory"),
}

# Stage output contracts.
SOURCE_TRIP_ID = "source_trip_id"
TOUR_BATCH_FILENAME = "tours_batch_num{i}.parquet"
TOUR_BATCH_DIRECTORY = "canton_{canton}"
TOUR_PATTERN_COLUMN = "tour_pattern_id"
TOUR_CANTON_METADATA = "mode_choice.canton"
TOUR_PATTERNS_METADATA = "mode_choice.tour_patterns"
ROUTING_VARIABLE_STAGES = tuple(f"mode_choice.routing_variables.{mode}" for mode in MODES)
COST_STAGES = ("mode_choice.costs.car", "mode_choice.costs.pt")
AVAILABILITY_COLUMNS = tuple(f"{mode}_availability" for mode in MODES)
PERSON_AVAILABILITY_COLUMNS = ("car_availability", "bike_availability")
PASSENGER_HISTORY_COLUMNS = ("passenger_history_beta", "passenger_any_history_beta")
TOUR_BATCH_COLUMNS = ("trip_id", *CALIBRATION_COLUMNS, CALIBRATION_CANTON_COLUMN, *PASSENGER_HISTORY_COLUMNS, TOUR_PATTERN_COLUMN)
SELECTION_BATCH_COLUMNS = tuple(column for column in TOUR_BATCH_COLUMNS if column not in (
    'origin_x', 'origin_y', 'destination_x', 'destination_y', 'preceding_purpose'))
PT_ROUTING_COLUMNS = (
    "pt_total_travel_time_min", "pt_total_distance_km", "pt_in_vehicle_time_min", "pt_in_vehicle_distance_km",
    "pt_access_egress_time_min", "pt_transfer_time_min", "pt_transfers",
)
