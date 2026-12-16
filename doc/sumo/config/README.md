# Simulation configurations and loaded assignment

The presets target SUMO **1.28.0**. They are research starting points, not a
Zurich-calibrated model. Use observed counts, travel times, turning movements,
vehicle composition and actual signal plans to calibrate a city scenario.

## Stages

| Stage | Result | Executable |
| --- | --- | --- |
| `sumo.config.microscopic` | `microscopic.sumocfg` | `sumo` |
| `sumo.config.mesoscopic` | `mesoscopic.sumocfg` | `sumo` |
| `sumo.config.macroscopic` | `macroscopic.marocfg` | `marouter` |
| `sumo.config.loaded` | Dictionary containing assignment and loaded-routing configs | `marouter`, then `duarouter` |
| `sumo.config.config` | Dictionary collecting micro, meso, macro and loaded configs | Config generation only |
| `sumo.simulation.run` | Simulation output paths; selects micro/meso with `sumo_simulation_model` | Runs `sumo` |
| `sumo.router.assignment` | Loaded weights, assigned flows, query routes and `trip_metrics.arrow` | Runs both assignment and routing |
| `sumo.macro_scenario` | Full assigned routes with edge exit times, metrics and loading report | Native macro assignment by default; simulation-based DUA opt-in |
| `sumo.simulation.run_microscopic` | Microscopic execution using `sumo.micro_scenario` | Runs `sumo` |
| `sumo.simulation.run_mesoscopic` | Mesoscopic execution using `sumo.micro_scenario` | Runs `sumo --mesosim` |
| `sumo.run` | Selects one of the two regional run stages through `sumo_simulation_model` | Delegates to selected stage |

The first three config stages return an absolute config filename. The loaded
config stage returns `assignment_config`, `routing_config`, `weights`, `routes`
and expected query `count`. Config stages do not launch simulations or loaded
assignment. The macroscopic config consumes `sumo.macro_scenario.mapped`, whose
endpoint mapping uses the per-class connectivity index without `duarouter`.

The current `sumo.simulation.run` obtains its selected config from
`sumo.config.config`, which prepares all four products. For the distinction
between that runner and regional `sumo.run`, see the
[stage flowcharts](../WORKFLOW.md).

Execution stages copy their configs and generated additional files to their own
cache directories. Inputs are read-only and all execution outputs stay in the
execution stage; cached config producers and cached simulations are preserved.

## Optional buffered assignment

Assignment defaults to the simulation region plus a 10 km buffer and requires
`sumo_region_geometry`. These options may be omitted; to set them explicitly:

```yaml
sumo_assignment_regional: true
sumo_assignment_buffer: 10000  # Metres beyond sumo_region_geometry.
```

`sumo.macro_scenario.assignment_region` buffers the configured polygon in
EPSG:2056. `sumo.routing.assignment_paths` reuses saved mode-choice itineraries
and requires a valid saved itinerary for every selected original road trip.
It validates permanent facility links and never rematches or reroutes gaps.
`sumo.macro_scenario.assignment_area` clips original car/truck/LCV trips after
the original Swiss endpoint selection and before upsampling. When Swiss clipping
is enabled, the routed cut uses the intersection of Switzerland and the buffer
in one pass, avoiding a second route-completion step. It retains wholly inside trips and
outside-to-outside trips whose itineraries cross the buffer. Separate visits
become distinct segments with stable `__assignment_N` suffixes.

Boundary times distribute each routed trip's total travel time proportionally to
its links' free-flow costs. For this coarse assignment cut, a boundary link is
identified only by its nodes: outside→inside is an entry, inside→outside is an
exit. Boundary nodes count as inside. Boundary links are retained in full;
curved links with both nodes outside are ignored even if their geometry enters
the polygon. New anchors use the retained link endpoints and remain fixed during
spatial upsampling. These clocks and anchors are approximate. The final regional
cutter retains whole SUMO links whose geometry intersects the region, including
links crossing it with both endpoints outside. Newly cut trips begin at the
first retained link's origin and end at the last retained link's destination;
original in-link activity endpoints remain unchanged. The simulated network
therefore extends slightly beyond the requested polygon.

`sumo.macro_scenario.assignment_network` cuts a local copy of the SUMO network
to the buffer, retaining intersecting links whole. Per-class endpoint
reachability checks then run on that smaller network; no final-region boundary
splitting is performed before assignment. MAROUTER assigns this
buffered demand; the usual final-region cutter and micro/mesoscopic simulation
follow. The detailed simulation region is unchanged.

With `sumo_assignment_regional: false`, the selection stage returns the
original demand and adds no itinerary-completion or buffer dependencies. The
network stays national. `sumo_assignment_buffer` defaults to 10,000 metres and
may be zero. Buffered assignment requires `sumo_region_geometry`; omitting the
region does not silently switch to national assignment.

Selection is based on the saved reference routes: congestion-driven alternatives
that would attract initially unrelated trips are not reconstructed. Compare
different buffer sizes when assessing boundary sensitivity. The existing Swiss
policy still discards entirely foreign trips; this option does not change it.
`assignment_selection.json` records input, retained/outside trips, clipped
segments, repeated visits and itinerary reuse/completion counts.

`sumo.macro_scenario.assignment_index` decodes and validates saved itinerary JSON
in parallel C++, storing numeric link arrays in uncompressed Arrow IPC. It is
cached independently of the buffer: changing the region or radius reuses the
indexed itineraries. The cut classifies network nodes once with vectorized
Shapely predicates. C++ then scans numeric paths, identifies directed entry/exit
links, extracts separate visits and estimates their times in parallel batches.
It uses `threads`, optionally reduced by `sumo_route_processing_threads`. Polars
joins the results back to demand; only existing commercial XML payloads need
individual XML updates. Progress is logged after each native batch; deterministic
output is sorted by departure and ID. Upstream caches remain read-only.

The final regional cutter is shared by microscopic and mesoscopic scenarios.
Its default Arrow/C++ path uses `threads` for both route-membership scanning and
cutting retained routes, without the previous eight-worker default cap. The
optional `sumo_route_processing_threads` setting can still lower this limit.
Legacy XML with the native kernel uses threads; `sumo_native_routes: false` uses
spawned Python processes with compact shared length/turn tables. Ordered output
writing and dependent network-topology assembly remain serial. Independent
network-edge geometry predicates run in bounded thread batches,
using `threads`, for both assignment-buffer cutting and final-region cutting.
Fragment IDs and connections are then assembled in source order.

## Microscopic urban preset

The default uses Krauss car following, a **0.5 s** integration step, **1 s** action
interval, and ballistic integration. These are explicit modeling choices that
retain a conventional decision interval while using smoother position updates.
Vehicle-type settings can override the defaults. If you change the action
interval or a vehicle's `tau`, check their consistency; changing these parameters
changes behavior and capacity. [SUMO time and integration settings](https://sumo.dlr.de/docs/Simulation/Basic_Definition.html),
[car-following parameters](https://sumo.dlr.de/docs/Car-Following-Models.html).

The regional microscopic runner uses `sumo.micro_scenario.microscopic_demand`
to copy the existing routed demand with microscopic vehicle types. It preserves
all vehicle IDs, departures, routes and boundary positions. Only the small XML
type header is parsed; vehicle XML is copied in 4 MiB batches. Mesoscopic demand
and upstream caches remain unchanged. Defaults are Krauss/LC2013, `tau=1 s`,
`sigma=0.5`, `minGap=2.5 m`, and lane-change strategic, cooperative, speed-gain,
keep-right and assertiveness factors of 1. Class-specific acceleration and
braking remain SUMO defaults; passenger speed deviation is restored to 0.1
from the routing query type's zero variation. `sumo_micro_vehicle_parameters`
can override these attributes. The stage rejects `tau` shorter than the action
interval. These are baseline parameters, not a Lausanne-specific calibration.

It records junction collisions as warnings, enables gridlock teleportation after
600 seconds by default (`sumo_time_to_teleport`; use -1 to disable), and
retains unfinished and undeparted trips in tripinfo. By default,
`sumo_end: null` leaves the end time unset, so SUMO runs until all demand has
finished. A positive value sets an explicit simulation cutoff. An unfinished
trip is not a completed travel-time observation.
Tripinfo contains simulated travel time and route length; summary, vehicle-route,
aggregate simulation statistics and 15-minute edge statistics are also written.
[Tripinfo output](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html).

Both simulation presets equip all vehicles with GPS rerouting by default
(`sumo_rerouting_probability: 1`). Routes are reconsidered every 60 seconds
using observations updated every 10 seconds over six observations. Set
`sumo_rerouting_probability: 0` to retain assigned paths throughout simulation.
For pipeline-generated regional demand, `sumo_initial_route_retention: 0.8`
preserves approximately 80% of assigned routes before departure, while keeping
en-route rerouting enabled for equipped vehicles. See the
[departure-route policy and quality report](../monitoring.md).
Gridlock teleportation is a recovery mechanism and can distort travel-time
measurements; inspect teleport warnings when evaluating results. Online
adaptation does not establish user equilibrium.
[SUMO routing device](https://sumo.dlr.de/docs/Simulation/Routing.html).

For Zurich, supply a Zurich network and compatible demand. Guessed OSM traffic
lights are an initial network representation; load municipal signal programs
and transit infrastructure using `sumo_additional_files` when available. The
preset does not cut nationwide demand into a city or invent boundary traffic.

## Mesoscopic urban preset

The mesoscopic preset uses **meso-LTM**, explicit junction control, per-lane
queues, multiple turning queues, and the standard 98 m maximum segment length.
Signal travel-time and flow penalties are zero because the signal controller
itself is active; positive TLS penalties can replace that behavior.
LTM models upstream gap propagation and is suitable for urban queuing. Separate
lane queues retain lane/mode permissions.
The preset sets `processing.no-internal-links: true` to avoid a SUMO 1.28 native
crash with lane queues on internal junction links. Junction control still models
traffic lights and priority; explicit traversal of internal junction links is
omitted in mesoscopic simulation. Microscopic simulation retains those links.
Regional mesoscopic network cuts also omit internal junction links during native
network rebuilding. This produces junction response matrices compatible with the
preserved and optimized signal plans, avoiding mutual-conflict warnings caused
by internal-junction responses. Road edges, lane connections and signal phase
states remain unchanged; microscopic cuts retain internal links.
The native headway parameters remain
unchanged as an initial baseline. This model has less detail than microscopic
simulation, and passenger boarding durations and several lane-level outputs
are unavailable. [SUMO mesoscopic model and limitations](https://sumo.dlr.de/docs/Simulation/Meso.html).

## Macroscopic congestion and per-trip metrics

The default regional workflow (`sumo.run`) uses `sumo.macro_scenario`:
map endpoints, assign traffic with `marouter`, realize its assigned route
distributions, cut those paths using loaded entry-time estimates, and run the
regional micro/mesoscopic simulation. There is no route search after `marouter`
and no full-network mesoscopic simulation by default. See the
[loading and cutter guide](../cutter/README.md) for defaults, integer route-share
realization, time-slice estimates and native vehicle-class limitations.

The separate **loaded-skims** workflow (`sumo.router.assignment`, explicitly
selected with `sumo.config.loaded`) performs these steps:

1. Prepare individual road demand and queries for every source trip.
2. Map geographic endpoints to connected SUMO edges, failing on invalid routes.
3. Run `marouter` incremental assignment: load demand in 20 equal increments,
   updating costs from assigned flow in hourly intervals.
4. Write final edge travel times and volumes to `loaded.edges.xml.gz`.
5. Route every query using those costs with `duarouter`, without adding the
   queries to road flow a second time.
6. Export loaded time in seconds and full-edge route length in metres for every
   query, retaining identifiers and source travel-time references.

Assignment execution uses the cached [class-aware marouter build](../native/README.md#class-aware-macroscopic-assignment).
Cars, trucks and vans retain their access restrictions while contributing to
shared congestion costs. Native assignment routing uses CCH with `threads` workers by default
(`sumo_assignment_routing_algorithm: CCH`). Interval and iteration
progress is written to the job log and `assignment.log`. Override native
settings through `sumo_assignment_options` if needed.

`assigned.flows.xml.gz` describes the assignment's route distribution. Final
query routes are shortest-path skims on the resulting loaded network; their
distribution need not reproduce the assignment's mixed routes. They do not
constitute an additional loading iteration. Missing query outputs cause an
error instead of silently returning a partial metric table.

This uses SUMO's **native volume-delay functions**. Their costs increase with
volume/capacity and assignment revisits routes as flow changes. They are fixed
in the SUMO implementation, with capacity assumptions based on lane count,
speed and priority conventions. The preset enables `capacities.default` to
avoid treating imported OSM priorities as SUMO's legacy assignment road classes.
For the exact 1.28.0 branches, consult the pinned
[capacity and cost implementation](https://github.com/eclipse-sumo/sumo/blob/v1_28_0/src/marouter/ROMAAssignments.cpp).

This supplies congestion-dependent macroscopic skims, rather than microscopic
queues or signal delay calibration. The implementation does not expose
arbitrary per-link capacity or classical BPR alpha/beta parameters. Classical
BPR commonly uses `t = t0 * (1 + 0.15 * (v/c)^4)`; it would require a separate
configurable cost implementation to use that exact equation here.
[Native macroscopic assignment](https://sumo.dlr.de/docs/marouter.html),
[FHWA discussion of BPR and local calibration](https://www.fhwa.dot.gov/Environment/air_quality/conformity/research/sample_methodologies/emismeth07.cfm).

The default assignment method is `incremental`. `SUE` is available through
`sumo_assignment_method`. `UE` is rejected: SUMO 1.28.0 falls back to SUE for
that value, so it must not be described as deterministic equilibrium.
[Native method selection](https://github.com/eclipse-sumo/sumo/blob/v1_28_0/src/marouter/marouter_main.cpp).
Incremental loading is not an equilibrium-convergence guarantee. Investigate
sensitivity to interval size, iteration count and route choice assumptions.

### Which trips generate flow?

The shared default `sumo_modes: [car, truck]` selects private drivers and freight,
including LCV. With `sumo_modes: null`, car/taxi trips plus freight and commercial
vehicle trips generate road flow. Every person trip, including passenger, walk and PT trips,
receives a **car-network query** at its departure time. Those non-driving trips
do not create additional cars. Their returned times are hypothetical car-network
times, not estimates of walking, cycling or public-transport journey times.
Source modes remain in the metric table.

For iterative simulation loading and a polygon-based regional scenario, use
[the loading and cutter workflow](../cutter/README.md). It retains the inside
parts of crossing routes and their loaded boundary-entry clocks.

`sumo_assignment_all_as_car: true` instead loads every person trip as an extra
car. This is an explicit alternative-demand assumption. Supply actual bus and
service-vehicle trips if their contribution to congestion is needed; passenger
trip counts alone do not define a public-transport vehicle fleet.

For supplied `sumo_assignment_trip_files`, each native `<trip>` is a road vehicle
and contributes flow. Multiple files and vehicle-type definitions are supported;
persons, aggregate flows and scheduled-stop vehicle demand are rejected by this
individual-trip workflow. Duplicate trip IDs and conflicting type definitions
also raise errors.

### Existing travel times and sampled demand

Source per-trip travel times are retained as `reference_travel_time_s`. A total
trip time does not identify which edges incurred congestion and is not imposed
as a path cost. You can seed routing with previous **edge** costs through
`sumo_assignment_previous_weights`: a SUMO weight file containing interval
`begin`/`end` and `<edge id="..." traveltime="..."/>`. Use
`sumo_assignment_weight_adaption` in `[0, 1)` to retain some prior cost influence;
with zero, supplied weights seed route choice and new costs follow current flow.
Imported costs must use current network edge IDs.

`sumo_assignment_scale` expands demand counts before native assignment. Use 1
for complete demand and 10 for a representative 10% sample. Capacity stays at
the network scale. A shared factor assumes consistent sampling across resident,
foreign, freight and commercial inputs; verify this before interpreting levels
of congestion. In the standalone loaded-skims workflow the metric file contains
one row per original query. The regional loading workflow instead exports all
native scale clones and keeps their assigned paths through cutting and simulation.

Hourly slices are macroscopic approximations; queues and spillback are not
propagated between intervals. Routing does not extrapolate the last loaded
interval indefinitely. Unweighted times use native network travel times.
Loop endpoints do not define intermediate loop routes. Distances cover whole
mapped edges, rather than exact door-to-door distances.

## Running

The ignored local `config_sumo_loaded.yml` copies the data/scenario settings and
working cache from `config.yml`, selects `sumo.router.assignment`, and sets
the demand expansion to 10 for its current 10% sample:

```bash
uv run -m synpp config_sumo_loaded.yml
```

Creating that file did not start an assignment. Running it can execute uncached
upstream synthesis and mapping stages. To generate only a native assignment
config, use `--run sumo.config.macroscopic`; use `--run sumo.config.loaded` for
both native recipes without executing the loaded assignment.

Portable examples with explicit existing input files are
[microscopic.example.yml](microscopic.example.yml) and
[loaded.example.yml](loaded.example.yml). To generate or execute the mesoscopic
variant from the city example:

```bash
uv run -m synpp doc/sumo/config/microscopic.example.yml --run sumo.config.mesoscopic
uv run -m synpp doc/sumo/config/microscopic.example.yml --run sumo.simulation.run \
    --config sumo_simulation_model mesoscopic
```

Main input overrides are `sumo_network_file`, `sumo_route_files`, and
`sumo_additional_files` for simulation, and `sumo_assignment_trip_files` for
assignment. When absent, the existing network and population stages supply
inputs. `sumo_mapmatch_distance` defaults to `null`: matching expands from
500 m in 500 m steps without an arbitrary distance cutoff. A positive value
explicitly sets a maximum distance. The search retains class permissions,
direction and Swiss-side constraints, and never silently discards trips.

`sumo_network_file` accepts either prepared SUMO XML or an OSM XML/PBF source.
The shared road-network stage detects its header and converts OSM before any
consumer uses it; relative inputs also fall back to `data_path/osm`.

Advanced native model options are section/option dictionaries in
`sumo_micro_options`, `sumo_meso_options` or `sumo_assignment_options`, for example:

```yaml
sumo_micro_options:
  processing:
    default.carfollowmodel: IDM
```

File destinations remain managed by the pipeline so execution outputs remain
inside the consuming stage. All profiles use the configured `random_seed`.

## Submitting and resuming the full pipeline

From the repository root, use `sbatch run_sumo.sh`. The script defaults to
`config_dib_sumo.yml`, independent of the Slurm job name, with 48 CPUs, 8 GiB per
CPU and a three-day limit. An alternative configuration can be supplied as the
first argument: `sbatch run_sumo.sh /path/to/config.yml`. Reruns use the existing
Synpp working directory normally; the script does not clear caches or enable
debug mode.

Travel-time calibration probes use the pipeline's prepared final MATSim network
and matching detailed geometry during SUMO construction. They do not require a
previous MATSim export in the SUMO output directory. Standalone travel-time
analysis continues to use the simulation export by default. The shared
`travel_times_network_source` option accepts `auto` (default), `prepared`, or
`simulation` to make this choice explicit.

## Reusing mode-choice calibration

`use_mode_choice_calibrated_routing_parameters: true` is the default.
`sumo.macro_scenario.calibrated_network` consumes the raw
`sumo.macro_scenario.assignment_network`, writes an independently cached network,
and returns its path. The optional buffered network cut happens first, so only
the network used by MAROUTER is calibrated. With buffering disabled, that input
is the full network. Endpoint mapping and assignment use the calibrated path,
and final regional cutting preserves its metadata. With the option false, the
stage returns the assignment-network input path and
registers no calibration dependencies.

Enabled transfer requires `enable_mode_choice: true`,
`mode_choice_calibrate_alphas: true`, `mode_choice_calibration_level: network`,
`mode_choice_car_routing_backend: native`,
`mode_choice_routing_calibration_enabled: true`, and `mode_choice_speed_enabled: true`.
The stage also checks the completed export's `routing_calibrated` and
`speeds_calibrated` flags. It reads the small
`mode_choice.run/calibrated_network_parameters.json` export, without loading
population tables or per-link speed-factor files.

Capacity defaults come from the actual `wayDefaultParams/laneCapacity` entries
in MATSim's generated `convert_network.xml`, in vehicles/hour/lane. SUMO edge
`type="highway.*"` categories select the rules, multiplied by the number of motor
lanes (including bus-only lanes, excluding separate pedestrian/bicycle lanes).
Types absent from that table, such as service roads, use its `unclassified`
capacity and are listed in `calibration_report.json` and the log. Non-highway
links such as tram tracks (including those permitting buses) and ferries retain
their speeds and parameters; their types are counted separately in the report. This transfers
road-category rules, not later manual, geographic or sampling-dependent MATSim
capacity corrections.

The existing mode-choice geometry helper computes length-weighted city-centre
exposure in EPSG:2056, with the highest score in overlapping polygons. The six
fitted road-category/centre factors multiply motor-lane free speeds once. The
stage rejects already calibrated input and preserves edge IDs, shapes,
connections, OSM provenance, traffic lights and nonmotorized lane speeds. These
factors apply to SUMO's original speed baseline; differences from MATSim's
original speed baseline are not reconstructed by this transfer.

The network stores `eqasim.capacity`, `eqasim.capacityPerLane`,
`eqasim.speedFactor`, `eqasim.baseFreeTime`, `eqasim.cityScore`,
`eqasim.routingPenalty`, `eqasim.bprAlpha`, `eqasim.bprBeta` and `eqasim.minSpeed`
as edge params. Penalty units are seconds of generalized routing cost, using
exactly the fitted distance, hierarchy and centre formula on the SUMO geometry.
The unscaled baseline free time is used for preference features, as in mode
choice. Toll and border penalties are not inferred from these four coefficients.

The private native MAROUTER build reads those values once before worker threads
start. Capacity is independent of the adjusted speed. For annotated edges it uses
`t = t0 * (1 + alpha * (flow/capacity)**beta)`, bounded by the configured minimum
speed without accelerating slower roads. Alpha, beta and the speed floor use the
same `mode_choice_native_*` options as mode choice. Generalized route costs add
the fixed penalty; loaded-weight output retains physical travel times for route
realization, distances and boundary clocks. Unannotated networks retain SUMO's
original assignment behavior. Native assignment still uses its existing vehicle
flow accounting; this option does not align all demand weighting/PCU conventions.

This behavior supports MAROUTER incremental and SUE assignment, including CCH.
Simulation-based DUA requires disabling the option. Subsequent micro/mesoscopic
simulation uses the adjusted network speeds and its own traffic dynamics; its
GPS devices do not consume the MAROUTER preference params. The report records
applied groups, coefficients and capacity fallbacks. Network processing streams
XML in bounded batches with vectorized city exposure; upstream caches are read-only.

Native source downloads are checksum-verified, retried up to five times, and
retained in `<working_directory>/sumo_sources/`. A lock prevents concurrent
downloads of the same archive; failed partial files are removed. Rebuilding a
stage therefore reuses verified sources even when its own cache is replaced.

For an already bounded supplied network, `sumo_assignment_keep_full_network: true`
keeps the complete input network for MAROUTER while buffered itinerary selection
remains enabled. It defaults to false. Calibration still runs after this network
selection, and final micro/mesoscopic cutting still uses `sumo_region_geometry`.
This avoids assuming that eroding and re-expanding an outline reproduces its
original boundary exactly.

To select assignment demand on an exact supplied footprint, set
`sumo_assignment_region_geometry` and optionally `sumo_assignment_region_layer`.
This geometry replaces the buffered simulation polygon and is never expanded;
`sumo_assignment_buffer` is ignored for this explicit boundary. This can be paired
with `sumo_assignment_keep_full_network: true` for MAROUTER on the complete
supplied network, while the final simulation uses a smaller `sumo_region_geometry`.

Parallel network cutting gives each worker its own prepared GEOS polygon. Shared
prepared polygons can crash during concurrent spatial-index initialization with
complex boundaries. Worker-local copies retain parallel processing and leave the
caller's geometry unchanged.
