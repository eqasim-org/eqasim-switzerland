# Network count calibration

Population mode choice uses native routing and network calibration by default.
It runs mixed shares and route-preference fitting before personal car constants
against daily traffic counts. The main defaults are:

```yaml
mode_choice_calibrate_alphas: true
mode_choice_calibration_level: network
mode_choice_car_routing_backend: native
mode_choice_network_method: expected
mode_choice_network_max_evaluations: 200
```

`mode_choice_calibrate_alphas: false` skips every calibration layer while road
itineraries remain available. Java supports fixed-route network calibration when
both `mode_choice_routing_calibration_enabled` and `mode_choice_network_reroute`
are false. Selecting only `global`, `canton` or `mixed` also skips the network layer.

Mixed calibration includes the initial global fit, the 85%-coverage canton fit
and up to five final global evaluations at cantonal tolerance. Its initial
global and canton phases still allow at most 20 and 50 evaluations. When network calibration is selected,
the default `expected` method jointly fits exact expected station flows with one
ASC per person, shared across every car leg of their day. All cantonal share
bands are enforced together, without repeated cantonal sampling loops. The
200-evaluation budget includes final seeded sampling. A parallel C++ kernel
computes exact tour probabilities and covariances; NumPy is also available.
See [expected network calibration](network_calibration_expected.md) for the
objective, constraints, lower-bound certificate and configuration.

Set `mode_choice_network_method: sampled` to retain the previous algorithm
described below. It samples each evaluation and, after every five network steps,
permits up to 50 additional cantonal rounds, reported separately.

The stopping target is GEH < 5 for at least 85% of positive-weight counted links,
using mean-hour total vehicles across all lanes, consistent with the count
analysis. Cantonal maximum share error must also be at most 0.01, and the
existing soft capacity allowance must hold. Expected and realized fits are
reported separately; only the realized population determines final convergence.
For the legacy sampled method, best-state selection first prefers
states satisfying that share tolerance, then maximizes GEH coverage, with the
original count/capacity loss breaking ties. Choices, flows, personal ASCs and
cantonal adjustments are exported from that same evaluated state. The target is
not a guarantee: fixed background, route coverage and demand bounds can prevent it.

No calibration evaluation re-estimates DMC coefficients, rebuilds tours, or routes
trips. Periodic share fits reuse prepared utility arrays and the circular random
pool; they collect canton counts directly and skip network-flow accumulation.

## Complete scenario and fixed traffic

The complete population is assembled once by `synthesis.prepared.population_base`.
`synthesis.prepared.trips.get_all_trips` provides the shared, classified trip view.
Network background now includes fixed regular cars from border or otherwise ineligible plans,
airport cars and background crossings, as well as freight and LCV. Eligibility
is decided after airport residents' ordinary plans have been replaced.

`mode_choice.routing.eqasim.background` selects actual fixed network modes,
assigns unit car PCUs and resolves truck/LCV PCUs through exported vehicle IDs.
Its identifiers feed the mixed road request and the preprocessor's expected
background table. Passenger probes have assignment weight zero and do not add
vehicles. The same sample expansion and directed link-entry convention apply to
background and selected drivers. Fixed background never enters eligible-tour batches
or mode-share denominators. Imported external residents are selectable, use
residence canton `fr`, and contribute selected driver flows rather than fixed
background. Their mode shares enter the `fr` calibration target. Non-network loop/teleported modes retain their
original modes rather than being silently converted into car traffic.

The native road demand contains car/truck plan legs, including the fixed parts
of otherwise selectable residents' tours. Scheduled public-transport vehicle
runs are not derived from the transit schedule and added as background here.
When comparing against MATSim with network-simulated buses, account for that
difference separately; passenger PT trips must not each be counted as a bus.
French residents are excluded from Swiss-global shares, but remain in the `fr`
canton target and in network flows.

Router rows missing entirely, as well as invalid returned rows, are recorded in
`unrouted_background.parquet` and the manifest. Unknown fixed road identifiers
are errors. This prevents an omitted result from silently disappearing from
routing diagnostics. Missing routes cannot contribute fabricated link passages.

When route reuse is enabled, fixed passenger endpoints use the same prepared
facilities; commercial endpoints are matched directly to truck-compatible facilities.
The simulation restores these stored endpoints after generic Java preparation.
Road exports retain fixed plans' original modes and matching person/trip keys.
This change requires fresh road routing/background preparation before a new
count calibration; the earlier eligible-only route cache cannot supply the
missing fixed-demand itineraries. No calibration job was launched with this
refactor.

## Preparation and classes

The optional Synpp stage
`mode_choice.calibration.network_calibration.preprocessing` depends on completed
tour batches, Java or native CCH car routes, `analysis.counts.target`, and the routing network.
This target stage uses the pre-simulation network and does not require simulation
results. Network calibration enables route export independently of
`route_population_once` and `prepare_sumo`; Pandana car routing is rejected.
Freight/LCV are included in the mixed road request even without MARouter.

The package separates the following responsibilities:

| Module/class | Responsibility |
| --- | --- |
| `settings.Settings` | Defaults, declarations and validation |
| `preprocessing` | Synpp dependency and cache contract |
| `preparation.NetworkPreprocessor` | Streaming route partitioning, spatial groups and static arrays |
| `routes.route_links` | Decode versioned Java link sequences once |
| `regions.H3Regions` | Transform LV95 coordinates, assign H3 cells and prepare their logical parents |
| `expected.ExpectedCalibration` | Joint constrained expected-flow optimization, daily ASCs and final sampling |
| `population.ExpectedPopulation` | Streaming exact probabilities and all-station daily-person gradients |
| `objective.CountObjective`, `ShareConstraints` | Weighted MSE (default), optional legacy GEH loss, PCU penalty and joint canton/mode share bands |
| `relaxation.FlowRelaxation` | Convex optimistic flow relaxation and certified lower bounds |
| `runtime`, `native_kernel`, `cpp/expectations.cpp` | Monitored build stage and parallel expectation-semiring kernel |
| `updates.RouteUpdate` | Sparse response solve, corridor weights and normalized personal route corrections |
| `arrays.BatchStore` | Bounded cache of per-batch numeric arrays |
| `arrays.NetworkFlows` | Native NumPy or optional JAX flow accumulation |
| `shares.CantonCorrection` | Periodic coordinated canton fits with personal constants held fixed |
| `calibration.NetworkCalibration` | Residuals, personal ASC updates and diagnostics |

Preparation joins the route CSV to the tour-batch index in Polars and partitions
it once. Each person remains wholly within one batch. It preserves directed link
IDs and repeated link entries. ReusableRoute version 1 already includes both
endpoints; its first link is excluded to match Java's `LinkEnterEvent` counter,
which handles link entry separately from departure. A same-link trip contributes
no link-entry event. Missing routes for available car alternatives and unknown
network link IDs fail explicitly instead of silently undercounting.

Static outputs include trip/link passage multiplicities, person/trip indices,
per-person OD weights, sparse OD/link evidence and route-response matrices at
each H3 resolution, lane factors, observed
counts, fixed truck flows, and full-day capacities. Network vectors retain all
positive-weight counters and capacity links that could overload if every
car-eligible candidate drove. Other links cannot affect either objective and
are discarded before calibration. No person-by-network dense matrix is built.

Only H3 resolutions and the optional background file are preprocessing
options. Changing learning rates, tolerances, evaluation budgets, cache limits,
backends, refinement timing or capacity-penalty strength reuses the prepared contributions.

## Daily flow and utility

For selected driver indicators `x_t`, repeated link entries `a_lt`, population
fraction `s`, and fixed background daily vehicles `B_l`:

```text
daily_vehicles_l = B_l + sum_t(a_lt * x_t / s)
flow_l          = daily_vehicles_l / (24 * lanes_l)
error_l         = clip(log((target_l + epsilon) / (flow_l + epsilon)), -limit, limit)
```

Both observations and predictions are **vehicles/hour/lane averaged over a
24-hour day**. Each selected car driver contributes a vehicle; car passengers
do not. MARouter's provisional mode-share assignment weights are not reused as
count-expansion weights. Every eligible trip, including those currently using
PT, supplies its potential car route to the spatial evidence. Consequently,
positive observations with zero current simulated flow can attract drivers.

The car utility receives `carASC_person` in addition to the fitted/mixed global
and residence-canton ASCs. This addition enters each car leg before the existing
tour-level sampler enforces vehicle continuity and passenger-history effects.
Base utility arrays, topology and seeded random draws remain unchanged.

## Sampled method: H3 refinement

The remaining algorithm and tuning sections describe `method: sampled`.
Expected calibration uses H3 groups as a differentiable prior and can refine
earlier when a constrained subproblem becomes stationary.

Origins and destinations are transformed from EPSG:2056 to longitude/latitude
before H3 indexing. Ordered origin/destination H3 cell pairs define the OD
groups. Cells are computed at the finest resolution once, then mapped to their
logical parents. This gives consistent nesting across refinement phases; H3's
geographic cell boundaries are only approximately nested. See the
[H3 hierarchy documentation](https://h3geo.org/docs/highlights/indexing/).

The default schedule is:

| Network evaluations | H3 resolution | Average hexagon area |
| --- | --- | --- |
| 1–20 | 5 | 252.9 km² |
| 21–70 | 6 | 36.1 km² |
| 71–100 | 7 | 5.16 km² |
| 101 onwards | 8 | 0.737 km² |

Areas are global averages, not exact Swiss cell areas; see
[H3 cell statistics](https://h3geo.org/docs/core-library/restable/). Configure this with:

```yaml
mode_choice_network_h3_resolutions: [5, 6, 7, 8]
mode_choice_network_h3_refinement_evaluations: [21, 71, 101]
```

There is one refinement evaluation per level after the first. A single-resolution
run uses, for example, `[8]` and `[]`. The total network budget stays unchanged.
Converged runs can stop before refinement. Otherwise, resolutions 5, 6, 7 and 8
apply to evaluations 1–20, 21–70, 71–100 and 101–200, respectively. Constants
carry across resolutions; refinement never resets them or the linear learning
schedule. The learning rate decreases from 4 to 0.5 across actual updates.
Adaptive step multipliers are disabled by default, so the requested schedule is
preserved. Per-step and per-person bounds remain active.

Coarse OD groups alone do not identify motorways. Early updates additionally
weight counters by the square root of their **total observed daily vehicles**,
including lanes. That emphasis decreases to reliability-only weights at the
finest level. It prioritizes major corridors, often motorways, before local
corrections without pretending H3 resolution identifies road class.

## Route-response updates

The default `update_method: route` uses cached itineraries to estimate how much
each count can change when personal ASCs change. Let `P_ig` be the fraction of
person i's eligible daily trips in OD group g, and `B_li` their potential route
passages at link l, normalized to veh/h/lane and multiplied by the eligible car
leg count of each trip's tour. The tour factor approximates the effect of adding
the personal ASC once to each car leg. Preparation stores:

```text
K = B @ P
```

At an evaluation, regional driver fractions estimate `q_g = p_g*(1-p_g)`.
A global-share prior stabilizes sparse groups and a probability floor allows
updates when no current traveller drives. The approximate log-flow response is:

```text
J = diag(1 / (flow + epsilon)) @ K @ diag(q)
```

The solver minimizes the weighted squared residual `J*d - error`, plus a ridge
prior on d. The prior strengthens for groups with little route evidence:
`confidence = support / (support + od_shrinkage)`. Support counts expanded
eligible trips of people whose daily itinerary has a counted passage, including
ODs whose own leg is uncounted. SciPy LSMR uses a column preconditioner and sparse
products with an augmented ridge system. It constructs no dense normal matrix.
Its inner iterations do **not** run mode choice and do not consume evaluations.

At finer levels, the personal correction also uses that person's actual counted
routes. For the same response approximation, let `u = K @ q`:

```text
gradient_l  = weight_l * error_l / (flow_l + epsilon)
curvature_l = weight_l * u_l / (flow_l + epsilon)^2
direct_i    = (B.T @ gradient)_i / (B.T @ curvature)_i
```

A zero denominator gives zero correction. This row-sum Hessian majorizer shares
the missing flow among all responsive people using that counter; it avoids
giving every person the full missing demand. With the defaults, direct route
corrections increase linearly from weight 0 at the coarsest level to 0.5 at the finest level. They are
blended with the regional solution and shrunk by daily OD confidence. Agents
with identical OD regions but different routes can therefore receive different
constants. A person with no available car trips retains a zero offset.

This is a response approximation, not an exact derivative of the tour sampler
or the fixed discrete random draws. Actual evaluations decide whether the
objective improves. Adaptive damping halves the step multiplier after a worse
result, rolls back to the best evaluated constants, and permits gradual growth
after improvements. No extra model evaluation is needed for backtracking.
Unchanged objectives can retain the latest parameter step so small moves can
accumulate until a sampled choice changes.

`update_method: od` retains the previous normalized log-error averaging as a
comparison option, now using the same H3 hierarchy. It can stall when opposite
link errors cancel inside an OD group; the direct route correction addresses
that case.

## Capacity and result selection

Capacity is a separate **PCU/day** quantity:

```text
capacity_daily_l = network_capacity_l * 86400 / network_capacity_period_seconds
pcu_daily_l      = selected_car_daily_l + fixed_background_pcu_l
overload_l       = max(0, log(pcu_daily_l / capacity_daily_l))
```

The trip penalty is its largest link overload, preventing a single bottleneck
from disappearing into the average over many uncongested links. The personal
penalty averages those trip bottlenecks. Updates use a decaying learning rate,
bounded steps, and bounded personal ASCs:

```text
change_i = clip(rate * (blended_count_correction_i - capacity_penalty * daily_bottleneck_i), -max_step, max_step)
asc_i    = clip(asc_i + change_i, -max_person_asc, max_person_asc)
```

This is a soft daily-average capacity constraint. It does not guarantee hourly
feasibility, model queues, or update congestion-dependent itineraries. Route
assignment and MATSim/SUMO validation remain necessary. Counts and capacity can
also be incompatible, or fixed background traffic alone can exceed capacity.

The selected result minimizes the reliability-weighted mean squared log count
error plus `capacity_penalty` times the squared largest log overload. Convergence
requires weighted relative absolute flow error within tolerance and, when the
capacity penalty is enabled, capacity ratios within their tolerance. The best
evaluated parameters, choices and flows are retained together, including the
initial mixed-calibrated baseline; no final replay consumes an extra evaluation.
This selection objective remains the same at every resolution, even while
early update directions prioritize high-volume corridors. Histories record H3
resolution, solver iterations, effective learning rate, direct-route blend,
evaluation time and update time; total time also includes initialization and
final exports.

## Memory, backends and background traffic

Prepared tour files continue to stream under the existing mode-choice option.
The additional numeric batch cache defaults to 64 MiB and can be disabled with
`mode_choice_network_cache_max_mb: 0`. Personal offsets remain compact in-memory
vectors. Sparse SciPy matrix/vector products and NumPy reductions run in compiled
code; no new compiled extension is required.

`mode_choice_network_backend: numpy` is the default for CPU flow accumulation.
`jax` keeps the network state on a JAX device and uses fixed padded edge blocks
to bound compilation shapes. This option is independent of tour sampling, whose
JAX default remains unchanged. JAX double precision is enabled locally.

Exported freight and LCV routes supply fixed vehicle contributions, expanded by
the same population fraction, and PCU contributions read from their actual
MATSim vehicle types. Freight and LCV can have different equivalents. These demands are not adjusted
by personal ASCs. Additional traffic outside those exports, such as background
crossings, airport trips or buses, is **not inferred**. Supply its full-population
daily contribution through an optional CSV:

```yaml
mode_choice_network_background_flow_path: /path/to/background.csv
```

Columns are `linkId,daily_flow` and optional `daily_pcu` (defaults to `daily_flow`).
Do not include fixed car, airport, border, freight or LCV demand already present in the exported routes. Missing
background demand can otherwise be absorbed incorrectly by resident car ASCs.

## Outputs and options

The `mode_choice.run` cache contains:

- `network_person_ascs.parquet`: `person_id` and additive `carASC`, matching the best evaluation.
- `network_flows.parquet`: targets, reliability, lanes, background, route-demand
  envelope, initial/final daily-average flow, final daily vehicles/PCU and capacity ratios.
- `calibration.json`: separate mixed/network histories, budgets, convergence,
  best evaluation and preparation coverage. Targets outside the fixed-route
  demand envelope are counted explicitly; these cannot all be fitted by ASCs.
- The existing `calibrated_parameters.yml`: global/canton constants from mixed
  calibration. Personal constants remain in their separate person-keyed table.

Personal constants are applied during population mode choice and exported; this
feature does not automatically initialize subsequent Java online calibration.

All network options are prefixed `mode_choice_network_`; defaults are centralized
in `settings.Settings`:

| Suffix | Default | Meaning |
| --- | --- | --- |
| `max_evaluations` | 200 | Network iterations, excluding periodic canton fits |
| `tolerance` | 0.05 | Legacy relative-error setting; GEH now controls stopping |
| `learning_rate` / `final_learning_rate` | 4 / 0.5 | Linear schedule endpoints |
| `learning_rate_schedule` | linear | exponential retains the earlier decay option |
| `learning_rate_decay` | 0.97 | Used only by the exponential schedule |
| `canton_interval` / `canton_max_evaluations` | 5 / 50 | Network interval and maximum shared canton rounds |
| `canton_tolerance` / `canton_share_tolerance` | 0.002 / 0.01 | Legacy sampled-method cantonal fit tolerance and joint-state acceptance tolerance |
| `geh_threshold` / `geh_target_fraction` | 5 / 0.85 | Mean-hour total-flow GEH stopping target |
| `max_step` / `max_person_asc` | 0.3 / 3.0 | Step and absolute personal ASC bounds |
| `max_log_error` / `epsilon` | 1.5 / 0.1 | Count correction clipping and smoothing, epsilon in veh/h/lane |
| `h3_resolutions` | [5, 6, 7, 8] | H3 levels from coarse to fine |
| `h3_refinement_evaluations` | [21, 71, 101] | First evaluation at each finer level |
| `od_shrinkage` | 20 | Full-population candidate-trip prior support |
| `update_method` | route | Sparse route-response solve; od retains log-error averaging |
| `solver_max_iterations` / `solver_ridge` | 20 / 0.01 | Inner linear iterations and ridge precision |
| `probability_prior` / `min_car_probability` | 20 / 0.01 | Driver-share prior strength and floor |
| `individual_route_weight` | 0.5 | Direct-route blend at the finest resolution |
| `coarse_volume_exponent` | 0.5 | Initial daily-volume weighting exponent, decreasing to zero |
| `adaptive_step` | false | Reduce overshoots and retain the best state |
| `capacity_penalty` / `capacity_tolerance` | 1.0 / 0.05 | Soft capacity feedback and convergence allowance |
| `cache_max_mb` | 64 | Additional static-array cache limit, MiB |
| `backend` | numpy | Flow accumulation backend |
| `background_flow_path` | empty | Optional full-population fixed daily flows |
