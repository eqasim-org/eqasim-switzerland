"""Public configuration reference, exposed as sumo.default."""

from pathlib import Path


class Default:
    """Synpp defaults by YAML key. Register only the options a stage consumes."""

    # Runtime and network inputs

    # Runtime version string. Class-aware marouter currently requires "1.28.0".
    sumo_version = "1.28.0"
    # Prepared SUMO network or OSM input path. None selects the fallback chain below.
    sumo_network_file = None
    # Legacy OSM path. None falls back to the pipeline's correction extract.
    sumo_osm_file = None
    # Shared OSM extract path. None selects switzerland-261004.osm.pbf.
    latest_osm_for_correction = None
    # Network coordinate system as a CRS string, or None to use network metadata.
    sumo_network_crs = None
    # Ordered netconvert arguments for OSM input. Supply a list of strings to replace them.
    sumo_netconvert_options = [
        "--geometry.remove",
        "--ramps.guess",
        "--junctions.join",
        "--tls.guess-signals",
        "--tls.discard-simple",
        "--tls.join",
        "--tls.default-type", "actuated",
        "--keep-edges.by-vclass", "passenger,taxi,delivery,bus,truck,motorcycle,moped",
        "--keep-edges.components", "1",
        "--remove-edges.isolated",
        "--osm.turn-lanes",
        "--osm.lane-access",
        "--proj", "EPSG:2056",
        "--ignore-errors",
    ]

    # Population and demand

    # Enable upstream mode choice (boolean). Prepared SUMO trips require True.
    enable_mode_choice = False
    # Select a nonempty list of car, truck (includes lcv), lcv, taxi, bike, walk,
    # pt, car_passenger, motorcycle or moped. None keeps all non-loop modes.
    sumo_modes = ["car", "truck"]
    # Exclude external population (boolean). The existing YAML key uses "exlude".
    exlude_external_population_in_sumo = True
    # Clip trips at the Swiss border using mode-choice routes (boolean).
    clip_trips_to_border_in_sumo = True
    # CRS of population coordinates, as an EPSG code or other CRS string.
    sumo_population_crs = "EPSG:2056"
    # CRS of MATSim link coordinates, as an EPSG code or other CRS string.
    sumo_matsim_crs = "EPSG:2056"
    # End of the population planning horizon in seconds after midnight, positive.
    sumo_population_end_time = 30 * 3600
    # Represent car passengers as a shared ride or taxi, using "ride" or "taxi".
    sumo_car_passenger_mode = "ride"
    # Gzip compression level for population XML, integer from 0 to 9.
    population_compresslevel = 1
    # Search radius for alternative interior activity locations in metres, zero disables.
    sumo_spatial_upsampling_window = 500
    # Width of each departure-time bin for replicated trips, in positive seconds.
    sumo_upsampling_time_bin = 1800
    # Maximum endpoint search distance in positive metres, or None for unlimited search.
    sumo_mapmatch_distance = None

    # Assignment area and regional cut

    # Polygon file path for regional simulation. None leaves the region unspecified.
    sumo_region_geometry = None
    # Named layer in the region file, or None for its default layer.
    sumo_region_layer = None
    # Region CRS string, or None to rely on the file's CRS.
    sumo_region_crs = None
    # Restrict assignment to the buffered region (True) or use national demand (False).
    sumo_assignment_regional = True
    # Outward distance around the simulation polygon in metres, zero or greater.
    sumo_assignment_buffer = 10000
    # Explicit assignment polygon path instead of buffering, or None to use the buffer.
    sumo_assignment_region_geometry = None
    # Layer name for the explicit assignment polygon, or None for its default layer.
    sumo_assignment_region_layer = None
    # Keep the full supplied network when selecting regional demand (boolean).
    sumo_assignment_keep_full_network = False
    # Handle disconnected components by keeping "largest", keeping "all" or raising "error".
    sumo_cutter_components = "largest"
    # Minimum length for cut edges, in positive metres.
    sumo_cutter_min_edge_length = 0.01

    # Assignment and network loading

    # Apply mode-choice speeds, routing penalties and road-class capacities (boolean).
    use_mode_choice_calibrated_routing_parameters = True
    # External assignment trip file paths as a list, or None for prepared trips.
    sumo_assignment_trip_files = None
    # Treat all assignment trips as car trips (boolean).
    sumo_assignment_all_as_car = False
    # Pipeline loading method, one of "incremental", "SUE" or "dua".
    sumo_loading_method = "incremental"
    # Standalone marouter method, either "incremental" or "SUE".
    sumo_assignment_method = "incremental"
    # Shortest-path algorithm name supported by marouter, e.g. CCH, astar or dijkstra.
    sumo_assignment_routing_algorithm = "CCH"
    # Number of loading increments or assignment iterations, a positive integer.
    sumo_assignment_iterations = 30
    # Time interval for aggregating assigned demand, in positive seconds.
    sumo_assignment_interval = 3600
    # Demand multiplier for loading, at least 1 and exactly 1 when fitting counts.
    sumo_assignment_scale = 1.0
    # Previous edge travel-time weights file path, or None for a fresh assignment.
    sumo_assignment_previous_weights = None
    # Weight retained from previous costs, a fraction in [0, 1).
    sumo_assignment_weight_adaption = 0.0
    # Marouter overrides by XML section and option, or None for the preset.
    sumo_assignment_options = None
    # Use mesoscopic (True) or microscopic (False) loading for dynamic assignment.
    sumo_loading_mesoscopic = True
    # Dynamic route choice rule, one of "msa", "gawron" or "logit".
    sumo_loading_route_choice = "msa"
    # Number of recent iterations in the convergence check, integer >= 2.
    sumo_loading_convergence_window = 5
    # Relative standard deviation threshold, positive or zero to disable early stopping.
    sumo_loading_convergence_tolerance = 0.01
    # Fail if loading ends without reaching convergence (boolean).
    sumo_loading_require_convergence = False

    # Traffic counts and probability fitting

    # Fit feasible tour choices to regional observations after assignment (boolean).
    sumo_calibrate_counts = False
    # Number of passes over candidate choices, a positive integer.
    sumo_count_fit_passes = 4
    # Penalty for moving away from mode-choice probabilities, zero or greater.
    sumo_count_fit_prior = 0.05
    # Observation IDs reserved for validation, a list of strings.
    sumo_counts_holdout = []
    # Built-in count datasets to read, a list drawn from ch, vaud and lausanne.
    sumo_counts_sources = ["ch", "vaud", "lausanne"]
    # Optional normalized spatial count file path, or None for built-in sources only.
    sumo_counts_file = None
    # Restrict observations to weekdays where supported (boolean).
    only_weekday = True
    # Maximum sensor-to-road matching distance in positive metres.
    sumo_counts_search_radius = 50.0
    # Maximum heading difference for matching, in degrees strictly between 0 and 90.
    sumo_counts_angle_tolerance = 45.0
    # Daily flow threshold for count comparisons, in nonnegative vehicles per day.
    sumo_counts_min_daily_flow = 240.0
    # Simulation directory for counts analysis, or None to use the pipeline result.
    sumo_counts_simulation_path = None
    # Start of the count aggregation window, in seconds after midnight.
    sumo_counts_begin = 0.0
    # End of the count aggregation window in seconds, later than sumo_counts_begin.
    sumo_counts_end = 86400.0

    # Count directory path. By default use the traffic_counts subdirectory of data_path.
    @staticmethod
    def counts_path(data_path):
        """Count input directory path, derived from the configured data root."""
        return str(Path(data_path) / "traffic_counts")

    # Traffic signals

    # Estimate new signal programs (True) or keep the network programs (False).
    sumo_estimate_signals = False
    # Coordinate estimated programs on major corridors (boolean).
    sumo_signal_coordinate = True
    # Program start times in seconds, a strictly increasing list beginning at zero.
    sumo_signal_periods = [0, 25200, 36000, 57600, 68400]
    # Minimum green duration in positive whole seconds, below the minimum cycle.
    sumo_signal_min_green = 10
    # Shortest cycle in positive whole seconds, at most the maximum cycle.
    sumo_signal_min_cycle = 40
    # Longest cycle in positive whole seconds, at least the minimum cycle.
    sumo_signal_max_cycle = 120
    # Saturation time between vehicles in positive seconds.
    sumo_signal_saturation_headway = 2.0
    # Time lost at the start of a phase in positive seconds.
    sumo_signal_startup_lost_time = 2.0
    # Minimum road priority for corridor coordination, an integer SUMO edge priority.
    sumo_signal_corridor_min_priority = 10
    # Fraction of road speed used to coordinate offsets, a positive multiplier.
    sumo_signal_coordination_speed_factor = 0.8

    # Regional simulation

    # Select the regional model, either "microscopic" or "mesoscopic".
    sumo_simulation_model = "microscopic"
    # Start time for assignment and simulation, in nonnegative seconds after midnight.
    sumo_begin = 0
    # End time in seconds after midnight, greater than sumo_begin or None for automatic selection.
    sumo_end = None
    # List of input route paths, or None for pipeline-generated routes.
    sumo_route_files = None
    # Extra SUMO input files, as a list of paths.
    sumo_additional_files = []
    # Edge statistics aggregation period in positive seconds.
    sumo_edge_output_period = 900
    # Fraction preserving their assigned route at departure, in [0, 1].
    sumo_initial_route_retention = 0.8
    # Probability of equipping a vehicle for rerouting, in [0, 1].
    sumo_rerouting_probability = 1.0
    # Time between rerouting opportunities in positive seconds.
    sumo_rerouting_period = 60
    # Waiting time before teleportation in seconds, or -1 to disable recovery.
    sumo_time_to_teleport = 600
    # Target mesoscopic segment length in positive metres.
    sumo_meso_segment_length = 98
    # Mesoscopic overrides by XML section and option, or None for the preset.
    sumo_meso_options = None
    # Microscopic integration step in seconds, in (0, 1].
    sumo_micro_step_length = 0.5
    # Vehicle decision interval in seconds, a positive multiple of the step up to tau.
    sumo_micro_action_step_length = 1.0
    # Microscopic overrides by XML section and option, or None for the preset.
    sumo_micro_options = None
    # Vehicle type attributes as a mapping. Partial overrides retain the other values.
    sumo_micro_vehicle_parameters = {
        # Car-following model name supported by SUMO.
        "carFollowModel": "Krauss",
        # Lane-changing model name supported by SUMO.
        "laneChangeModel": "LC2013",
        # Desired time headway in seconds, at least the vehicle decision interval.
        "tau": 1.0,
        # Driver imperfection for Krauss, a fraction in [0, 1].
        "sigma": 0.5,
        # Minimum standstill spacing in nonnegative metres.
        "minGap": 2.5,
        # Strategic lane-changing tendency, a nonnegative multiplier.
        "lcStrategic": 1.0,
        # Cooperation with other lane changes, a fraction in [0, 1].
        "lcCooperative": 1.0,
        # Speed incentive for lane changes, a nonnegative multiplier.
        "lcSpeedGain": 1.0,
        # Tendency to return to the right lane, a nonnegative multiplier.
        "lcKeepRight": 1.0,
        # Willingness to accept smaller gaps, a positive multiplier.
        "lcAssertive": 1.0,
    }

    # Native processing and resource limits

    # Write demand XML with the C++ writer (True) or Python fallback (False).
    sumo_native_xml = True
    # Use native route processing and Arrow intermediates (boolean).
    sumo_native_routes = True
    # Native build target, one of all, index, realize, cut, export or buffer.
    sumo_native_processing_command = "all"
    # Demand clipping workers, a positive integer or None for automatic selection.
    sumo_demand_workers = None
    # Route processing workers, a positive integer or None to use allocated threads.
    sumo_route_processing_threads = None
    # XML compression threads, a positive integer capped by allocated threads.
    sumo_xml_threads = 4
    # Route batch row limit, a positive integer.
    sumo_route_batch_size = 10000
    # Route batch byte limit, a positive integer.
    sumo_route_batch_bytes = 16 * 1024 * 1024
    # Assignment allocation cache budget in MiB, a positive integer.
    sumo_allocation_cache_mb = 1024
