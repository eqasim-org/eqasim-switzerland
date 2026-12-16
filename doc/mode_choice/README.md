# Population mode choice

This package applies the existing `dmc.parameter_files` model to home-based tours. It does
not fit a second model. JAX and Biogeme exports use the same parameter schema.
Global mode constants **plus residence-canton offsets** enter the base utilities;
population calibration adjusts those constants further by default.

When mode choice is enabled, the default uses native C++ road routing and runs
mixed share calibration, up to 15 speed/route-choice/mixed passes, then daily personal
car-ASC calibration against counts. Set `mode_choice_calibrate_alphas: false` to
disable all calibration with one switch. Native and Java road itineraries remain
available in `car_routes.csv` in either case, including fixed background cars,
freight and LCVs. `routing.eqasim.exports.road_routes_path(context)` resolves the
final calibrated routes or the initial routes when calibration is disabled.

All configuration defaults owned or declared by this package are documented in
[`mode_choice.defaults.Defaults`](../../mode_choice/defaults.py). Each attribute
uses its exact YAML option name and has comments describing its purpose, units,
and allowed values. Stages declare these defaults in `configure(context)` only
when their dependency branch is needed; required global inputs such as `threads`,
`random_seed`, and `data_path` remain supplied by the pipeline configuration.
Calibration settings and the existing `RUN_DEFAULTS`, `CALIBRATION_DEFAULTS`,
routing and server dictionaries read the same class values. They retain their
public interfaces for existing callers. Algorithm constants and fitted DMC
parameters remain separate from runtime configuration defaults.

Override individual options in YAML, for example:

```yaml
config:
  mode_choice_network_asc_scope: tour  # agent (default) or tour
  mode_choice_person_batch_size: 15000
```

The Synpp stage `dmc.parameter_files` selects or produces the mode and cost YAML
files. `dmc.parameters` contains their shared `Parameters` container, the fitted
parameter writer and the MATSim naming conversion. Estimation stages are
`dmc.models.model_jax` and `dmc.models.model_biogeme`; their shared linear terms
live in `dmc.models.specification`.


PT quality uses the same OVGK coding in survey estimation and population choice:
`A=0`, `B=1`, `C=2`, `D=3`, and no service or missing classification `=4`.
The home feature is `homePtQuality`; the destination feature is `destinationPtQuality`.
PT utility includes
`beta_pt_home_quality * homePtQuality**gamma_pt_home_quality` plus
`beta_pt_destination_quality * destinationPtQuality**gamma_pt_destination_quality`.
Both coefficients and both exponents are estimated in JAX and Biogeme, including
when `use_exponents=False` for the existing travel-time terms. Both quality
coefficients start at `-0.05` and both exponents start at `1`. Quality exponents
are bounded to `[0.01, 2]`; powers and exponent gradients are safe at quality zero.

The writer exports `pt.betaHomePtQuality_u`, `pt.homePtQualityExponent`,
`pt.betaDestinationPtQuality_u`, and `pt.destinationPtQualityExponent`.
These replace all good/medium service coefficients. Previous fitted files need
re-estimation with this specification; there is no exact conversion from the
categorical terms. The bundled defaults use zero quality coefficients and unit
exponents until a new fit is supplied. The separate eqasim Java utility estimator
must support these new fields before the exported model can be used in MATSim;
its old good/medium implementation does not evaluate the new utility.

Renaming stages changes their Synpp cache identities. To reuse an existing fit
without estimating it again, set both `dmc_mode_parameters_path` and
`dmc_cost_parameters_path` to the existing exported files.

Use `config.yml` as the configuration source:

```sh
uv run -m synpp config.yml
```

Add `mode_choice.run` to its `run` list to generate population choices. Set
`enable_mode_choice: true` for MATSim and `synthesis.output` to consume those
choices. `dmc_mode_parameters_path` and `dmc_cost_parameters_path` can point to
existing fitted files; their contents are never modified.

The shared scenario comes from `synthesis.prepared.population_base` and
`synthesis.prepared.trips`, before mode-choice application. Eligibility is
explicit per trip and respects complete tour boundaries. Airports, border plans,
generated cross-border populations, freight and LCV retain their modes. Imported
external residents participate in mode choice with residence canton `fr`. They enter
road assignment and network counts as fixed demand; only eligible domestic and external resident
trips enter mode-share calibration. Eqasim mode-share analysis uses the same
shared trip helper and eligibility filter, including when external population is enabled. See the
[prepared scenario contracts](../synthesis/prepared/README.md).

## Follow the stages

Every stage below has its own `configure` and `execute`. Synpp caches its output
independently. The functions/classes under `model`, `selection` and the routing
client are implementation helpers, not additional data stages.

| Stage (prefix `mode_choice.`) | Output |
| --- | --- |
| `routing.eqasim.server` | Serializable launch settings; starts Java asynchronously |
| `choices` | Full selected trip IDs, person/trip keys and modes, including external residents |
| `data.trips` | Eligible trips from the complete prepared scenario; stable IDs, coordinates and corrected departures |
| `tours.build` | `trip_id`, `tour_index`, `mode_choice_eligible` |
| `data.prepare` | Eligible trips with person, location and spatial features |
| `routing.eqasim.requests` | Path to the shared Java request CSV |
| `routing.eqasim.freight` | Freight/LCV requests from the shared prepared trip view |
| `routing.eqasim.background` | All fixed-mode car/passenger/truck demand, provenance, assignment weights and fleet PCUs |
| `data.facilities` | Shared facility links and commercial endpoints; conditional on route reuse |
| `routing.eqasim.weights` | Trip weights and `canton_weights.parquet` diagnostics; MARouter only |
| `routing.eqasim.road_requests` | One mixed car/freight/LCV CSV for joint assignment |
| `routing_variables.car` | `trip_id`, car time and distance |
| `routing_variables.car_passenger` | Car variables renamed for passengers; no routing call |
| `routing_variables.pt` | `trip_id`, PT time/distance components and totals |
| `routing_variables.walk` | `trip_id`, walk time and distance |
| `routing_variables.bike` | `trip_id`, bike time and distance |
| `costs.parking` | `trip_id`, parking cost and parking search time |
| `costs.car` | `trip_id`, car operating cost, parking cost and search time |
| `costs.pt` | `trip_id`, subscription-aware PT fare |
| `data.availabilities` | `trip_id`, final mode availabilities using tour minimums and trip validity |
| `data.inputs` | Strict joins of features, routing, costs and availabilities |
| `tours.batches` | List of person-batch Parquet paths, partitioned by residence canton |
| `run` | Source population trips with selected modes, preserving pandas/Polars input type; diagnostic artifacts |

```mermaid
flowchart TD
    server[routing.eqasim.server] --> trips[data.trips]
    trips --> identify[tours.build]
    identify --> features[data.prepare]
    features --> requests[routing.eqasim.requests]
    requests --> routes[routing_variables: car / pt / walk / bike]
    routes --> passenger[routing_variables.car_passenger]
    routes --> parking[costs.parking]
    parking --> carcost[costs.car]
    routes --> fares[costs.pt]
    routes --> inputs[data.inputs]
    passenger --> inputs
    carcost --> inputs
    fares --> inputs
    features --> availability[data.availabilities]
    routes --> availability
    fares --> availability
    availability --> inputs
    inputs --> batches[tours.batches: Parquet files]
    batches --> run[run: ModeChoice / calibration]
    trips --> run
```

A generated `trip_id` is the string `person_id_trip_index`, without conversion
through floating point. The original survey `trip_id`, if present, is retained
as `source_trip_id` inside the module and restored on the final population table.
Routing/cost stage outputs contain only their trip key and produced variables.
Joins reject missing, duplicate, unknown or conflicting columns rather than
silently changing the population.

Tours are identified before routing. Only departures from `home` start a new tour;
`home_secondary` stays within the same tour. Any mode name containing `loop`
(case-insensitive), `remote_walk`, and border/airport chains retain their original
modes. The whole affected tour is excluded to preserve vehicle continuity; other
tours of that person remain eligible. Open chains remain eligible for mode choice.
Their rows and metadata remain in `data.trips`. The later batch stage writes the
eligible tours with utilities, geometry and stable person/tour identifiers.

## Tour files and the selection class

`data.prepare` attaches and validates residence cantons in person attributes.
`tours.batches` computes base utilities and visit patterns once, then writes compact
files into `context.path()/canton_<name>/`. Each file contains one residence canton
and at most `mode_choice_person_batch_size` people, with each person's complete day
kept together. Rows are trips, ordered by person and trip index, with `tour_index`
identifying their tour. Parquet footer metadata records the canton and distinct
visit patterns, including work anchors for long-tour splits. Global calibration
streams every file; a canton fit reads only that canton's files.

First-visit location IDs are assigned with batched Polars window operations.
This preserves each tour's visit order without a Python coordinate dictionary
per tour. Residence grouping, pattern metadata and Parquet operations remain in
Polars/NumPy; JAX handles repeated fixed-shape numerical sampling. A representative
10,000-person preparation benchmark reduced visit-pattern construction from
about 0.435 seconds to 0.073 seconds with identical pattern IDs and metadata.

Feasible sequences use vehicle/history state graphs rather than an exponentially
large alternatives table. When reading a batch, the sampler compiles one plan per
stored pattern, rather than inspecting every tour's geometry again. It groups
matching plans once and evaluates them together with NumPy. Per-person/tour random
streams, passenger history, car/bike continuity and the exact whole-tour logit
distribution are preserved. Temporary matrices are chunked by both group size
and an estimated 32 MiB workspace budget; an unusually large individual tour still
requires its own graph and arrays.

Inspect any batch directly:

```python
import polars as pl

batch = pl.read_parquet("/path/to/stage.cache/canton_geneva/tours_batch_num0.parquet")
print(batch.select("trip_id", "person_id", "tour_index", "utility_car", "utility_pt"))
```

The same class serves ordinary selection and every calibration evaluation:

```python
from mode_choice.selection.mode_choice import ModeChoice
from mode_choice.selection.sampler import TourSampler

with ModeChoice(batch_paths, seed=42, sampler=TourSampler(method="probability"),
                cache_prepared=False) as model:
    choices = model.run()  # Polars: trip_id, mode
    adjusted = model.run(delta=[0.2, 0.0, 0.0, 0.0, 0.0])
```

`delta` is an additive ASC adjustment in this order: car, PT, bike, walk, car
passenger. `canton="Zurich"` restricts an evaluation to that residence canton.
`draw_index=N` requests a reproducible new random draw; calibration uses zero
for stable comparisons. `last_counts` counts trips longer than 1 metre in the
same mode order, using retained numeric masks rather than repeated grouping.
Global, cantonal and expected-share calibration all exclude nonfinite distances
and trips of 1 metre or less, matching mode-share analysis. Short legs still take
part in tour choice. Fixed loop/`remote_walk` tours never enter share calculations.

By default, selection and calibration retain prepared arrays for the current
fit. Repeated evaluations reuse trip identifiers, utilities, group boundaries,
plans and cached random draws without rereading Parquet files. Person batches
contain at most 15,000 persons and preserve complete days and residence cantons.
This trades RAM for speed; a global fit can retain the whole eligible population.
The context manager and calibration cleanup release reservations on errors.

`mode_choice_random_strategy: circular` is the default. One seeded pool of four
million float64 draws is shared across batches, using about 32 MB plus a short
wraparound prefix. Stable unsigned person/tour mixing provides each tour's start
offset; offsets do not depend on Python hashes, batch boundaries or processing
order. Reusing pool positions intentionally correlates some agents' disturbances.
The same draws are reused across calibration phases and evaluations.

`mode_choice_random_cache_max_values` sets that pool size. With
`mode_choice_random_strategy: independent`, it instead limits retained independent
per-tour draws across the sampler; excess tours regenerate their seeded draws.
Independent streams remain available when cross-agent noise independence is
preferred. Prepared arrays, topology caches, JAX and workspaces consume additional
memory beyond either noise budget.

For lower memory use, set `mode_choice_cache_prepared_batches: false` to stream
one person batch at a time and release its utility arrays and random reservation
before reading the next batch. Reduce the person batch size and random budget
if needed. Output choices still scale with the population size.

File modification invalidates the corresponding metadata and prepared arrays.
Older mixed-canton files remain readable: their person/canton columns are indexed
once, then only files containing the requested canton are considered. Rebuilding
`tours.batches` provides the new partitions and persisted patterns. Existing
upstream caches are never rewritten by the selector. Routing, costs and static
utilities are never recomputed during selection or ASC calibration.

### JAX sampling

`mode_choice_sampling_backend: jax` is the default for pipeline and direct sampler
calls. It enables JIT sampling for common groups while leaving file handling and
one-time utility preparation in Polars. Set the backend to `numpy` to disable
JIT, for example for short runs. The JAX backend pads inputs
to a fixed group size, uses double precision locally and retains at most 16
compiled kernels. It compiles groups of at least 256 tours with at most eight
trips when the estimated workspace fits the sampler budget. Smaller groups,
longer tours and additional patterns use NumPy; kernels are not evicted and
recompiled repeatedly. Both backends consume the same seeded random tapes.

JAX compilation and dispatch have a cost. In a local CPU comparison using an
existing 10,000-person / 38,738-trip batch, alternating warmed runs after JAX
initialization took about 0.173 seconds with NumPy and 0.152 seconds with JAX.
The first JAX sampling pass took about 2.9 seconds to compile five kernels.
Individual common 512-tour groups improved more (about 3.7x for probability
sampling and 1.9x for Gumbel). Choices matched exactly in these checks; these
measurements do not establish full-national-pipeline speedups. See the
[JAX benchmarking guidance](https://docs.jax.dev/en/latest/201/profiling.html)
for compilation, asynchronous execution and warm-up considerations.

## Routing and costs

`mode_choice_car_routing_backend` selects:

- **`java`**: `multimodalRouter.RunServer` routes car and trucks.
  Server times/distances are converted from seconds/metres to minutes/km.
- **`pandana`**: Pandana routes car. Optional hourly linkstats
  supply car travel times by corrected departure hour.
- **`native` (default)**: parallel C++ CCH routes car and trucks, with hourly weighted
  assignment, BPR congestion and smoothed travel-time updates. See the
  [native routing guide](routing/native.md) for configuration and convergence.

PT uses Java. Both `mode_choice_walk_routing_backend` and
`mode_choice_bike_routing_backend` default to `precomputed`: mode choice reads
`synthesis.prepared.modes_variables` and uses its distances and travel times,
including its short-trip estimates and slow alternatives beyond routing cutoffs.
The producer's `save_mode_variables` helper writes `active_mode_variables.parquet`
in its cache, with both modes in kilometres/minutes and keys `person_id` and
zero-based `plan_trip_index`. The original metre/second CSV exports remain for
MATSim. No additional detour factor is applied.

`mode_choice.routing_variables.precomputed` projects the compact Parquet, aligns
both modes to the selectable trips in one validated left join, and saves an
aligned Parquet in its own cache. Walk and bike stages read just their own columns
from that file. Missing or invalid metrics are marked unavailable independently
per mode. The cache watches both the helper code and the generated Parquet;
consumers never modify the producer's files.

This default applies even when MATSim uses another active-mode strategy.
A `precomputed` MATSim strategy also continues to require the shared tables.
For other MATSim strategies, the mode-choice backend can explicitly select:

- `java`: reuse the server and the MATSim routing configuration.
- `python`: compute distance as Euclidean distance × detour factor, then time
  as distance ÷ average speed, using vectorized Polars expressions.
- `osrm`, `valhalla` and `graphhopper`: route separately on OpenStreetMap and return
  distance and time. See [active OSM routing](routing/README.md#active-osm-routing).

Python defaults match `origin/eqasim-mode-choice`: walking uses
`walk_distance_factor: 1.3` and `walk_speed_m_per_s: 1.3`; cycling uses
`bike_distance_factor: 1.4` and `bike_speed_m_per_s: 4.0`. All four can be
overridden in the pipeline config. For example, Java car with Python walk/bike:

```yaml
mode_choice_car_routing_backend: java
mode_choice_calibrate_alphas: false  # Use Java routing without native network calibration.
walk_routing: mobis
bike_routing: network
mode_choice_walk_routing_backend: python
mode_choice_bike_routing_backend: python
```

Walk/bike do not inherit the car backend.

### Macroscopic road assignment and route reuse

With the Java car backend, `use_marouter_in_mode_choice: true` enables the incremental BPR road
assignment in eqasim commit `ffcd5ade6a596c0f8a586cdd9de09e06fc2e3253`.
`routing.eqasim.road_requests` combines the eligible population's car alternatives and
all enabled `synthesis.freight.trips` / `synthesis.lcv.trips` in **one** request.
Every Java request starts with zero flows; splitting trucks into another request
would lose their congestion contribution. Freight IDs match the population writer
(`freight_<agent_id>` and `lcv_<trip_id>`, trip index zero). Cost and utility tables
retain only the passenger population's car rows.

The server receives the configured `random_seed` and `input_downsampling`, so
assignment is reproducible and capacity is scaled to the population sample once.
It uses the existing MATSim `eqasim:vdf` settings. Recorded events are used only
when MARouter is disabled. `routing.eqasim.weights` is a separate Synpp stage,
registered only for MARouter. For each residence canton it computes:

```text
target_car_trips = eligible_trips * target_car_driver_share
driver_weight = target_car_trips / car_available_trips
```

All eligible trips count in the numerator, including minors, people without a
licence and households without cars. Only available drivers receive this weight.
Non-drivers are sent as `car_passenger` probes with weight zero: they do not add
traffic flow, but their passenger alternatives still need travel times. Car
availability also requires at least one household car. Existing mode-share
calibration still counts non-drivers and uses the full eligible population.

Freight and LCV requests receive weight 1 because they already represent vehicle
trips. Java multiplies weight by the vehicle PCU (cars 1, trucks normally 2).
Weights never include `input_downsampling`; sample size scales capacity separately.
`routing.eqasim.weights/canton_weights.parquet` records the counts, shares and
weights. Missing targets or positive demand without any available drivers raise
an explicit error. Weights greater than one are allowed as vehicle-equivalent
assignment multipliers, with a warning that the target exceeds available trips.
Calibration reuses these weighted routes; it does not reassign roads for each ASC
iteration. This is a target-based congestion approximation before final choices.

Available native/Java itineraries are reused automatically during MATSim preparation:

```yaml
enable_mode_choice: true
use_marouter_in_mode_choice: true
mode_choice_car_routing_backend: native
```

`data.facilities` reads `synthesis.prepared.facilities` and the final network directly,
without Java preparation or an XML round trip. Shared facility assignments are completed
in `synthesis.prepared.facilities`; commercial endpoints are matched to truck-compatible
facilities and saved as compact Parquet tables. `routing.eqasim.requests` joins those facility endpoints and
uses the population writer's whole-second departure times. Requests carry
`person_id` and the original zero-based `trip_index`, including gaps left by trips
excluded from mode choice. The server then starts with `--export-routes true`.

In `matsim.simulation.prepare`, `routing.eqasim.exports.population_routes(context)` streams
the selected modes and truck routes into `mode_choice_routes.csv` and returns its
path for `RunPopulationRouting --routes-path`. Upstream CSVs remain untouched.
The combined file omits mode choice's globally unique `trip_id`: Java matches on
`person_id` plus `trip_index`. Selected car passengers reuse the car itinerary with
the appropriate passenger mode. Walk/bike routed in Python, excluded population
trips, and incompatible or missing itineraries use Java's normal routing fallback.
Java reports reuse and fallback counts. PT components come directly from the
server in all cases, independently of route reuse.
Endpoint links that forbid a requested network mode are omitted from that mode's
request, so Java does not abort a whole batch. Missing population-mode results
receive the normal unavailable-route times; missing truck exports fall back to
population routing.

Pandana requires both `use_marouter_in_mode_choice: false` and
the Java population router for final itineraries. Invalid combinations fail during graph setup.

Car passengers always reuse the car route. `costs.parking` uses complete person
chains, the existing charging window and destination-specific rates/search times.
`costs.car` reads the selected simple or Weiss operating cost and includes the
parking stage's columns. The fitted utility model determines how those costs
enter each alternative.

Missing routing rows and null, NaN, infinite or negative route values are treated
as unroutable trips. Routing stages retain every requested `trip_id`, set failed
travel times to `UNROUTABLE_TIME_MIN` (1e9 minutes), and log the failure count.
Other failed-route fields use finite zero placeholders. Availability excludes
these routes explicitly, giving them utility `-inf` for both sampling methods
and during calibration. Car passengers inherit failed car routes; PT requires
valid totals and components. If a tour has no
feasible mode sequence, selection reports an error identifying the person and
tour. Duplicate or unknown routing identifiers remain errors.

The server starts with `--compute-cost true` and the configured `car_cost_model`.
`routing.eqasim.config` creates a private copy of the PT routing config pointing to the
cost parameters from `dmc.parameter_files`, preserving relative transit/pricing input paths.
Java car and PT routing request prices together with routes, save only `trip_id` and
`car_cost_CHF` or `pt_cost_CHF` in their stage's `cost.parquet`, and return routing
variables without costs. `costs.car` and `costs.pt` read those artifacts; they do
not start Java or route again. Parking remains a separate calculation.
With Pandana, the car routing stage uses `dmc.cost.car` locally on the routed
distances and writes the same cost artifact. Simple pricing uses the fitted
`carCost_CHF_km`; Weiss pricing uses DMC's shared function. No Java pricing request
is made for Pandana car routes.
PT requests carry age, residence `home_x`/`home_y`, and the canonical
`subscriptions` strings used in population export: `none`, `GA`, `VA`, `HT`,
and `VA+HT`. Regional passes require valid residence coordinates even when the
trip starts elsewhere. Unknown subscription codes and invalid ages fail before
routing. Equivalent legacy boolean fields remain for compatibility with the
previous JAR; the updated Java server prioritizes `subscriptions`.
The current synthetic population supplies these five categories; junior and
Gleis7 passes are not separately imputed by its subscription stage.
The server's car cost excludes parking and toll charges; tolls affect routing.

The updated server automatically includes `pt_cost_data` when routing PT with
costs. This saved itinerary remains in `pt_routes.csv` and can be passed to
`RoutingServer.cost_csv(..., mode="pt")` for repricing without routing again.
The usual cost stages still read `cost.parquet`. No `savePtCostData` request or
`--save-pt-cost-data` launch option is needed with the updated API.

Java PT routing now makes one server request. The response contains total time
and distance, separate in-vehicle time/distance, access/egress walking, transfer
walking/waiting, initial waiting, transfers and optional fare/itinerary data.
`routing.eqasim.pt` reads the numerical components directly, using minutes and km.
Initial waiting remains separate from transfer waiting, as required by DMC.
Itinerary reuse does not affect component availability.
There is no supplemental `RunBatchPublicTransportRouter` call in Java mode-choice
routing. Java or Python pricing remains selectable independently. Missing or
invalid components invalidate the alternative using the normal high-time sentinel.

The baseline integration was checked against commit `64b8ce08`; the canonical
subscription and automatic itinerary interfaces follow the updated sources in
`java_router/`. Rebuild and install the JAR to enable those Java changes. The server
receives `--routingDistanceUtility` from
`calibration.car_routing_vot.optimal_value`, so its calibrated result (or that
stage's default when calibration is disabled) overrides the config value. This
is a distance-disutility coefficient, not the monetary toll value of time.
The newer `tolls-value-of-time` and `tolls-sigma` options are left unset so Java
inherits their values from the supplied MATSim config. Pandana's car impedance
remains departure-hour travel time; the Java distance coefficient does not change it.

`mode_choice_car_events_path` is forwarded to the Java server. Pandana uses
`mode_choice_car_linkstats_path` instead, retaining its hourly fallback/bounding
rules. Both are optional and their file changes invalidate affected stages.

Model inputs, utilities, choices and batch processing use Polars. Existing
GeoPandas spatial helpers and Pandana's network constructor require conversions
at their API boundaries. The domestic compatibility return preserves its source
table type: pandas metadata can contain mixed numeric/string donor identifiers
and Shapely border points that Arrow cannot represent. Only trip keys and modes
enter Polars for that merge; other source fields, row order and index are retained.

## Server lifecycle and logs

`routing.eqasim.server` launches Java without waiting for initialization. Loading can
overlap subsequent Python stages once the mapped network and routing config exist;
Synpp determines the dependency order. `data.trips`, feature preparation and Java
routing ensure a live process exists even when launch settings came from Synpp's
cache. The client waits for readiness only when routing is needed.

Java binds to loopback on an automatically assigned port. Every launch creates
`server_logs_starting_at_<UTC timestamp>.logs` under the server stage's
`context.path()`, passed to Java as `--initialization-log-file`. Network/schedule
loading, native preprocessing and startup output go there. After readiness,
server stdout/stderr is forwarded to the pipeline logger (including warnings
and errors). No `--log-file` override is supplied, so Java runtime logs stay on
its console. A background reader captures the port announcement without blocking
startup and is joined when the process stops. Synpp can remove older logs when
rebuilding the stage directory.

`run.execute` stops the owned server before selection starts, since all routing
dependencies have completed, and keeps a second cleanup in `finally`. Source
population trips are loaded only for the final choice merge. Client/preparation errors also
clean up, with `atexit` covering normal interpreter exit or standalone routing
runs. A forced process kill cannot run Python cleanup. Cached settings are never
treated as proof that a server is alive.

## Calibration and utility semantics

The default level `network` runs mixed and route-choice calibration first, then adds personal car
constants fitted to daily link counts and a soft daily-capacity penalty. The
default expected-flow method jointly fits stations and canton share bands using
exact tour covariances and a parallel C++ kernel. Each person's one ASC applies
to every car leg of their day. Route contributions and H3 groups are prepared
once; a convex relaxation reports an optimistic global lower bound.
Its additional evaluation
budget, sparse implementation and outputs are described in
[Network count calibration](network_calibration.md).

`mode_choice_calibrate_alphas` is true by default. The mixed share-calibration phase
first fits global ASCs against national microcensus mode shares with **all canton
ASCs set to zero**, including any canton effects in the fitted DMC parameters.
It then holds those calibrated global constants fixed and fits additive
residence-canton ASCs independently against canton targets, starting from zero.
A final national pass then holds the fitted canton additions fixed and adjusts
only the shared global ASCs. It permits up to five evaluations and uses the
cantonal tolerance (default `0.002`), stopping early when that tolerance is met.

National share comparisons count **Swiss-resident eligible trips only**. Imported
French residents still receive the same global ASCs and have their modes selected,
but their trips enter neither the numerator nor denominator of the national
calibration shares. Cantonal calibration includes them under `fr` and uses its
own survey targets. This applies to standalone global fits and the global phase
of mixed/network calibration. Batch preparation caches the Swiss counting indices;
single-canton Swiss batches reuse their ordinary counts.

Global calibration permits at most 20 population evaluations. The cantonal phase
permits at most 50 **shared rounds**. The final national pass permits five more
evaluations, for at most 75 evaluations in mixed mode.
By default, global and cantonal fits sum exact whole-tour probabilities through
`ModeChoice.count_expected`, streaming active cantons' batches and applying their
separate ASC vectors. They do not generate Gumbel noise or choose modes during
fitting. Every canton has its own share errors, alpha updates and best evaluated constants. Converged
cantons drop out of subsequent rounds. The cantonal phase stops once at least
85% of population cantons meet tolerance; each canton, including `fr`, has equal
weight. Unrepresented target cantons do not enter this fraction. Remaining
cantons keep their best evaluated constants. A single final seeded draw creates
the population; expected and realized shares are reported separately. Network
calibration defers that draw until its count-fitting stage has finished.

The phase limits can be reduced with
`mode_choice_calibration_global_max_evaluations` and
`mode_choice_calibration_canton_max_evaluations`. The final global pass uses
`mode_choice_calibration_global_refinement_max_evaluations` (default 5). Values
above the respective phase caps of 20, 50 and 5 are rejected. The older
`mode_choice_calibration_max_evaluations` remains a shared ceiling for compatibility: lowering it can reduce every phase budget.

Level `global` remains available to adjust only the global ASCs while retaining
the fitted canton effects. Level `canton` adjusts only the canton additions while
leaving global constants unchanged. Targets come from `data.microcensus.shares`.
PT is the fixed reference in every fit. For update index `i` starting at zero
and a phase budget of `N` evaluations:

```text
beta = 0.5 * min(1, i / max(N - 2, 1))
alpha_m += (1 - beta) * (log(target_m / simulated_m)
                        - log(target_pt / simulated_pt))
```

Each fit increases damping linearly from zero to 0.5 across its permitted
updates, reducing the applied log-ratio correction from 100% to 50%. The final
evaluation checks the last update, so `N` evaluations permit `N - 1` updates.
Fits that converge early stop before reaching the final damping; a budget of
two evaluations permits one full update, and one evaluation permits no update.

The logarithms floor shares at `1e-6`. Convergence requires the maximum absolute
share error to meet the phase's tolerance: `mode_choice_calibration_tolerance`
defaults to `0.001` for global fits (0.1 percentage points), and
`mode_choice_calibration_canton_tolerance` defaults to `0.002` for canton fits
(0.2 percentage points). The existing tolerance option now controls only the
global phase. These phase tolerances also apply to mixed calibration before
network fitting; the network phase retains its separate cantonal share band.
If a fit does not meet its tolerance, the best evaluated
constants and their matching choices are retained, with a warning and diagnostics.
The default `mode_choice_calibration_share_method: expected` uses the exact tour
distribution, including vehicle continuity and passenger history. The C++ kernel
is selected with `mode_choice_calibration_expectation_backend: cpp`; `numpy` is
also available. `mode_choice_calibration_share_method: sampled` retains the
previous seeded sampling method. The final population still uses the configured
Gumbel/probability sampler. Calibration does not own a separate tour-choice model.
Mixed calibration cancels the original canton effects and applies phase-specific
global offsets to prepared utilities in memory; it never rewrites batch files or
repeats routing. Topology caches remain reusable between phases. Its diagnostics
include the initial national fit under `global`, the canton-phase fits under
`cantons`, and the final national fit under `global_refinement`. `final_cantons`
records canton shares and errors in the retained final national evaluation.
The final global adjustment can move cantons outside tolerance; the overall
`converged` flag requires the final national tolerance and 85% of final canton
shares within tolerance. This diagnostic needs no additional evaluation.
`evaluations` counts population passes across all three phases, `cantonal_rounds`
counts shared rounds and `canton_evaluations` records the sum of per-canton
observations within those rounds. The latter can exceed 75 without additional
population passes. Final choices use the
calibrated global constants plus each person's calibrated canton additions.

Final artifacts in `run`'s cache directory are `choices.parquet` (`trip_id`, `mode`)
and, when calibrating, `calibrated_parameters.yml` and `calibration.json`.
The choices file is written before loading and merging the domestic compatibility
table, so a metadata-conversion failure does not discard completed choices.
The input parameter files are unchanged. MATSim's separate model/calibration
configuration is not silently replaced by population-calibrated parameters.

The sampler uses Gumbel sampling by default and also supports probability
sampling of the exact whole-tour distribution. Car and bike positions persist across subtours and
computational splits; both must return to the original home location. Long tours
split preferentially at work, otherwise near the middle. Splitting does not
reset vehicle availability or change the seeded result. Random streams use the
seed, person ID and original tour index, making choices invariant to batching.

Static utilities call the same current equations as DMC estimation, including
nonlinear age/income effects, short-distance preferences, PT origin/destination
quality and transfer penalties. Passenger history is evaluated on candidate mode
sequences: one coefficient applies when the immediately preceding trip was a
passenger trip, and another when any preceding trip was a passenger trip. Both
histories reset at the start of each primary-home tour and persist across
computational splits. They never use the population's previously observed modes.
Batch files retain these coefficients alongside the static utilities; repeated
calibration evaluations reuse the prepared state graphs and random buffers.

`data.availabilities` computes minimum motorized distance and minimum routed time
over each complete `(person_id, tour_index)` group, before computational splitting.
A short middle leg (including a zero-time snapped car route or a walking-only PT
connection) stays available in an otherwise eligible tour. Entirely short tours
and PT tours with no transit time remain unavailable for those modes. Missing,
non-finite, negative or excessively long routes are still rejected per trip;
ownership/licence constraints and the bike distance limit also remain in force.
The sampler enforces vehicle continuity, including parking a car or bike for a
subtour and collecting it at the same location afterwards.

`synthesis.population.trips_with_departures` resolves optional optimized departure
times before feature preparation and routing. Original `trips` and `activities`
stages remain unchanged. Missing corrections retain sampled departures. Arrivals
remain sampled; exporters align activity end times with the chosen trip departures.

## Main options

Model defaults and stage contracts are in `defaults.py`. The new routing flags
are declared and checked by `routing.options.configure(context)`:

```yaml
mode_choice_car_routing_backend: native
use_marouter_in_mode_choice: true
mode_choice_person_batch_size: 15000
mode_choice_sampling_method: gumbel  # Default; probability is also available.
mode_choice_sampling_backend: jax  # default; numpy disables JIT sampling
mode_choice_sampling_group_size: 512  # maximum tours per vectorized draw
mode_choice_max_trips_per_tour: 8
mode_choice_cache_prepared_batches: true  # false streams batches to reduce memory use
mode_choice_cache_max_entries: 1024
mode_choice_cache_max_edges: 200000
mode_choice_random_strategy: circular  # independent retains separate per-tour streams
mode_choice_random_cache_max_values: 4000000  # shared pool: about 32 MB
mode_choice_calibrate_alphas: true  # false skips all calibration, preserving road itineraries.
mode_choice_calibration_level: network  # global, canton and mixed are lighter alternatives.
mode_choice_network_reroute: true
mode_choice_routing_calibration_enabled: true
mode_choice_calibration_global_max_evaluations: 20
mode_choice_calibration_canton_max_evaluations: 50
mode_choice_calibration_global_refinement_max_evaluations: 5
mode_choice_calibration_max_evaluations: 50  # legacy shared ceiling
mode_choice_calibration_tolerance: 0.001  # global: 0.1 percentage points
mode_choice_calibration_canton_tolerance: 0.002  # canton: 0.2 percentage points
mode_choice_routing_batch_size: 2048
mode_choice_server_chunk_size: 65536
```

Calibration runs automatically when mode choice is enabled. Its share phase fits
national ASCs without canton effects and then canton additions against
`data.microcensus.shares`; route preferences and personal ASCs then fit counts.
Selecting `global`, `canton` or `mixed` skips the network/route-preference layers.
Set `mode_choice_routing_calibration_enabled: false` to skip route-preference
estimation while retaining personal ASC calibration. To keep fixed routes too,
also set `mode_choice_network_reroute: false`.

Graph caches are bounded by entries and edges. Prepared plans retain graph keys
rather than pinning evicted transition arrays. Random streams that exceed their
retention budget are regenerated in bulk with the same seed. Cache limits affect
speed and memory, not results. Java chunks/worker batches do not bound the loaded
scenario size.

## Checks

```sh
uv run python -m pytest tests/test_mode_choice_stages.py -q
```

Tests cover stage contracts, stable large IDs, preserved source trips, both routing
backends, independent PT pricing, car-passenger reuse, cost formula equivalence,
person-batch files, both sampling methods, cache reuse/invalidation, global and
canton calibration replay, empty populations and server shutdown. Java requests
are mocked in these stage tests; they do not execute the national pipeline.

Dependency audit with the current `config.yml`: 129 stages, 391 edges,
no cycles or conflicting configuration values. The installed Synpp 1.7.3
implementation revisits shared dependency paths during graph construction; this
graph causes about 28 million visits per pass. The standard dry run was interrupted
after several minutes. A temporary, in-process topological traversal completed the
read-only audit; the installed framework was not changed. This framework startup
bottleneck is separate from routing or mode-choice computation.


## Preparing road paths for SUMO

Set `prepare_sumo: true` with the Java car backend to save road itineraries during
normal mode-choice routing without altering mode choices. SUMO's `sumo.scenario.selected` supplies only
original trips with exactly one endpoint in Switzerland to `sumo.routing.paths`, which reuses matching paths and
routes missing/changed trips, including selected external/cross-border and
commercial trips. These additional routing-only trips never enter the choice
model. `sumo.routing.network` caches corresponding directed detailed
road geometries from the exact routing network. Both stages return Arrow paths.
See [SUMO route reuse and border clipping](../sumo/population/README.md#road-route-reuse-and-swiss-border-demand-clipping)
for matching keys, timing assumptions and runtime requirements.


## Routing request timeout

`mode_choice_server_request_timeout` controls how long the Python HTTP client
waits for one CSV routing or cost request to complete. Its default is **86400
seconds (24 hours)**, allowing full-population PT and road routing to take several
hours. Override it in the pipeline configuration when needed:

```yaml
mode_choice_server_request_timeout: 86400
```

This applies to PT, car/truck routing and SUMO's missing-route completion. It is
independent of the server startup timeout and of the Slurm job time allocation.
Restart the pipeline job to load a changed timeout; a running request keeps the
value with which it started.

## Routing implementations and PT pricing

Backend-specific code lives under `mode_choice.routing.eqasim`, `.python`, and `.flash`:

- `eqasim/`: the shared Java server and Rust PT integration, launch/config/client,
  per-mode requests, freight, canton weights, prices and itinerary exports.
- `python/`: Pandana road routing, active-mode approximations and PT pricing.
- `flash/`: the optional experimental PT backend and its native implementation.

The existing `java` backend option selects the eqasim server; it does not mean PT
must use RAPTOR. PT uses Rust inside this server by default.
The `routing_variables` stages select implementations and return the existing trip-keyed outputs.
Common option validation and failed-route handling remain in `routing.options` and `routing.results`.

| PT routing | Default PT pricing | Optional override |
| --- | --- | --- |
| `mode_choice_pt_routing_backend: java` | Java server, together with routing | `mode_choice_pt_price_backend: python` |
| `mode_choice_pt_routing_backend: flash` | Python `dmc.cost.pt.estimate_simple_cost` | `mode_choice_pt_price_backend: java` |

The pricing option can be omitted to use the matching default. All four combinations are supported.
Python pricing uses the selected router's in-vehicle distance and the existing DMC subscription,
age and regional-pass inputs. Java routing disables per-request cost computation when Python
pricing is selected. With exported Java itineraries, PT components can still be extracted without
fare data, using boarding times embedded in the transit-route descriptions.

For FLASH with Java pricing, the shared server's `/cost` endpoint prices raw PT requests.
Java must route these internally; the resulting Java itinerary and fare can differ from FLASH.
This is a hybrid, with no promise of pure-FLASH speed or itinerary-equivalent Swiss prices.
Missing/nonfinite prices invalidate the PT alternative through the normal failed-route policy.
`costs.pt` continues reading the single `cost.parquet` owned by `routing_variables.pt`.

See [FLASH setup, limitations and benchmarks](routing/flash/README.md).

Renamed Synpp stages use new cache directories; routing/downstream stages can be rebuilt.
The fitted DMC parameter stages were not renamed by this reorganization.


### Iterative MARouter and PT server

The pinned runtime is `0c32bdb3230cffeae0ddef0909ac9366619cf95a`; its entry point is
`org.eqasim.switzerland.ch_cmdp.utils.routing.multimodalRouter.RunServer`.
The default car/truck and PT backends share this process. Configuration options:

```yaml
mode_choice_marouter_iterations: 3
mode_choice_use_rust_pt_router: false  # default: Java RAPTOR; true opts into Rust PT
```

Each road pass is incremental; later passes average replacement flows using
1/iteration. Trip weights and population capacity sampling remain independent.
When Rust is explicitly enabled, the server uses `swissRustRouting` from the MATSim config for native-library and
installation settings. Relative library/source/installation paths are resolved
before copying the config. Native initialization failures are reported; Python
does not silently switch to a different PT backend.

Backend stages were renamed from `mode_choice.routing.java.*` to
`mode_choice.routing.eqasim.*`, which creates new Synpp cache identities. A supplied
`eqasim_path` overrides the pinned build: use an updated JAR containing RunServer,
or set it to an empty string to build the pin. Old server JARs are rejected before
loading network data. `config.yml` now selects the pinned build.


### Performance monitoring

Mode-choice stages use `@monitored` from `scripts.monitoring`. Runtime, process-tree
memory and restart checkpoints are stored separately from SUMO in
`<working_directory>/mode_choice_monitoring/` (`performance.json` and `state.json`).
Its figure is written directly to `<output_path>/<output_id>/monitoring/mode_choice.png`. See [shared stage monitoring](../scripts/monitoring.md).


### Imported French residents

When `include_external_population` is enabled, ordinary trips from
`external_population_folder` participate in mode choice. This is distinct from
generated `crossborder` agents, which retain their modes. Eligibility still
excludes airport/border and loop/remote-walk tours. The prepared scenario supplies
normalized licence, availability, sex, subscription and home attributes; imported
household ages supply household size and child counts. Household ownership and
income-class coding use the same DMC feature equations as domestic residents.

External residents use canton ID -1, name `fr`, and neutral Swiss MS-region
indicators. Their utility includes the global mode ASC plus the corresponding
`swissCanton.<mode>[fr]` ASC. Existing `fr` coefficients are reused, and cantonal
and periodic network-phase share calibration consume the existing `fr` survey
target row. No separate model is estimated. French destinations outside
Switzerland retain their imported spatial attributes instead of being assigned
the nearest Swiss city. Global ASC calibration compares Swiss-resident trips only
with the unchanged Swiss national target; French residents share the resulting
global ASCs and participate in the subsequent `fr` canton fit.

`mode_choice.choices` reads the full chosen-mode artifact and resolves its keys
against the eligible prepared trip inventory. Final population preparation and
route reuse consume that full result, so external selected modes reach MATSim.
The older domestic trip-table return from `mode_choice.run` remains available to
`synthesis.output` and existing domestic consumers. Eqasim share analysis uses
the common eligibility helper and includes French residents under its existing
external-population analysis controls.
