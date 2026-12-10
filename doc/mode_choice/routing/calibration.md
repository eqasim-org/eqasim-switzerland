# Shared route-preference calibration

This calibration is enabled by default and runs after initial mixed mode-share calibration and
before personal daily car-ASC calibration. Its sequence is
**mixed → (speeds → routing → mixed), up to 15 times → personal ASCs**. The shared
passes retain the latest routing coefficients and global/canton ASCs. The fitted
routing coefficients then remain fixed during personal ASC calibration; its
periodic congestion refreshes continue using the same native engine and paths.

Speed factors start at one and are fitted against loaded-network historical travel
times. See [speed calibration and final network exports](speed_calibration.md) for
the conditional analytical fit, validation, configuration and artifact schema.

## Defaults and activation

These are the defaults when population mode choice is enabled:

```yaml
mode_choice_car_routing_backend: native
mode_choice_calibrate_alphas: true
mode_choice_calibration_level: network
mode_choice_calibration_share_method: expected
mode_choice_network_method: expected
mode_choice_network_reroute: true
mode_choice_network_reroute_storage: memory
mode_choice_routing_calibration_enabled: true
```

`mode_choice_calibrate_alphas: false` disables the entire calibration sequence.
The route-preference switch applies within network calibration; global, canton
and mixed levels skip this layer. Configuration validation rejects
incompatible backends and calibration settings. Threads come from `threads`.
Defaults and parameter bounds are declared together in
`mode_choice/calibration/routing_calibration/settings.py`.

## Link cost and static features

For directed link `a`, the generalized cost, in seconds, is

```text
congested_time[a]
  + distance_parameter * length[a] / 10
  + freeflow_time[a] * (
      motorway_parameter * motorway[a]
    + intermediate_parameter * intermediate[a]
    + city_parameter * city_score[a])
  + existing_toll_seconds[a] + existing_border_penalty[a]
```

Other local roads are the reference hierarchy, with zero hierarchy penalty.
Motorways and trunks (including ramps) share the motorway penalty. Primary and
secondary roads (including ramps) share the intermediate penalty.
The coefficient order is `distance`, `motorway_roads`, `intermediate_roads`,
`city_centers`; the preprocessing arrays use that same order after distance.
Changing the reference requires rebuilding the static features and refitting the
coefficients; coefficients fitted under the previous reference are not interchangeable.
The city score is the length-weighted exposure to the precomputed centre
polygons, scored 1–3; overlapping polygons contribute their maximum score.
Detailed directed link geometries are used when available and checked against
their endpoint nodes. The features use free-flow time so preferences do not
multiply congestion penalties. Reported travel times remain physical times.

The distance coefficient starts at `routingDistanceUtility` from native routing
inputs; hierarchy and city coefficients start at zero. Default distance bounds
are 10%–100% of that original reference value: `[0.042,0.42]` for the current
0.42 reference. The floor stays anchored to that original value across passes.
Other coefficients have default bounds `[0,0.5]`. A zero reference freezes the
distance coefficient at zero; the optimizer handles fixed coordinates explicitly.
The distance fractions, penalty cap and optional absolute bounds are configured
in `routing_calibration.settings`; absolute bounds still respect the distance floor.
Negative preferences and per-driver route parameters are not part of this
native backend. Immediate next-link restrictions use the precomputed native
turn topology; longer prohibited sequences remain unsupported.

Two Synpp stages perform all spatial preparation and count alignment:

- `mode_choice.routing.native.features`: exact native arc order, road hierarchy,
  geometry exposure, and three numeric feature columns.
- `mode_choice.calibration.routing_calibration.preprocessing`: station-to-arc
  projection, targets, weights, lanes and static loss scales.

These stages do not depend on fitted DMC parameters. Re-estimating mode utilities
does not require recomputing their spatial overlays.

## Optimization and assignment

1. Compute exact whole-tour car probabilities after mixed calibration. Keep
   freight, LCV and other fixed-background weights. Passengers add no traffic.
2. Build a deterministic alternative pool using CCH queries under the initial
   cost and several preference probes. Deduplicate link sequences and retain
   at most ten paths per trip by current generalized cost. Each construction or
   refresh within route-choice calibration also queries ten seeded perturbations of the current link costs in
   C++. The multiplicative factor is `exp(noise * (2*u - 1))`, with noise 0.3
   by default (approximately 0.74–1.35). Stateless draws depend on the configured
   seed, physical arc, probe and refresh generation, independently of thread
   scheduling. A generation uses the same perturbation across departure hours.
   Toll/border penalties stay fixed; physical times, fitted route features and
   coefficient estimation always use unperturbed values. Routes costing more
   than 1.5 times the cheapest candidate at current unperturbed costs are dropped.
   Duplicate paths are removed before the cap is applied. Ten is a maximum;
   short or constrained trips can have fewer distinct reasonable paths.
3. Compute route probabilities using a stable softmax, a fixed 120-second
   scale, and a length-based path-size overlap correction. C++ stores paths,
   four route features and counter passages in packed CSR arrays.
4. Optimize the four coefficients with bounded trust-region least squares.
   The residual keeps each station's error separately, using weighted MSE
   divided by the fixed weighted RMS-target scale, plus a small prior toward the
   initial parameters. Analytical route-probability derivatives provide the
   Jacobian. An objective/Jacobian pair reuses one native evaluation.
5. Validate a proposed coefficient vector with congestion assignment on the
   cached paths. C++ uses probability-weighted PCU flows, flow averaging and
   the existing travel-time EMA/BPR settings. Retain a proposal only when its
   validated objective improves and agrees sufficiently with the prediction.
   Rejected proposals restore the previous in-memory state and shrink the
   parameter trust radius.
6. Refresh car/passenger times and distances, warm-start mixed calibration from
   the latest ASCs, update car probabilities and assign again. Initial driving
   and parking costs stay fixed. The immutable original DMC parameters remain
   the baseline for utility offsets, preventing cumulative double application.
7. Enrich the route pool at current costs between shared passes. Allow up to
   15 passes by default. Lock the fitted unperturbed link costs, release the
   alternative pool and run deterministic CCH routing before transferring the
   resulting state to personal ASC calibration. Personal ASCs are not fitted during these passes.
   Small parameter improvement alone does not mark the coupled state converged:
   the assignment residual and mode-share checks must also pass. Stop early when
   successive coupled objectives differ by at most `calibration_tolerance`
   relative to the previous value, mode shares converge and assignment settles.
   The report records actual `passes` separately from the configured `max_passes`.

Conditional least-squares evaluations do not query CCH, update BPR, perform
spatial operations or parse route strings. They traverse cached counter
passages and accumulate only station flows and a four-column Jacobian.
Congestion steps use a precomputed link-to-route transpose: workers gather
each link's weighted path flow independently, with a fixed summation order.
There are no flow-scatter atomics or full network arrays per worker.
The expensive candidate validations and outer rounds update congestion and
mode demand. Their sensitivities are therefore local to frozen hourly times;
this procedure does **not** certify a global coupled optimum or promise a GEH
threshold that the demand and route alternatives cannot achieve.

## Units, sampling and reproducibility

Count residuals use **vehicles/hour/lane**:

```text
expected_daily_passages / (input_downsampling * 24 * lanes)
```

Input demand is sampled once. PCUs affect BPR congestion, while observed vehicle
counts use vehicles. BPR capacity is scaled by `input_downsampling`; it is not
expanded again. GEH diagnostics compare daily-average hourly vehicles across
all lanes: `expanded_daily_passages/24` against `target*lanes`.

Mode-share calibration uses exact tour marginals, retaining continuity and
passenger-history effects. Existing Swiss-global, French-canton and minimum
distance share filters remain in force. Shared routing calibration uses expected
alternative-path flows and seeded path draws within that calibration phase.
After fitting, each trip uses one minimum generalized-cost CCH path over the
full legal network, not just the cached alternatives. Personal ASC rerouting
does not generate alternatives, perturb link costs or sample routes. Its two
deterministic routing passes update congestion and then query paths on the new
hourly state using the fixed fitted coefficients. Mode-choice sampling still
uses its configured seed independently of route selection. The route pool is
released at handoff; only static fitted penalties and the native network state remain.

Unroutable trips have no path flow and retain unavailable routing variables.
Invalid count targets, unknown count links, nonpositive lanes, feature
misalignment and nonfinite weights fail before optimization.

## Budgets and artifacts

| Option suffix after `mode_choice_routing_` | Default | Meaning |
|---|---:|---|
| `calibration_rounds` | 15 | Maximum shared routing/mixed passes before personal ASCs |
| `calibration_max_evaluations` | 40 | Least-squares function budget per trial; at most three trials per round |
| `calibration_max_paths` | 10 | Retained paths per trip, maximum 16 |
| `calibration_random_probes` | 10 | Additional randomized CCH metrics per pool build/refresh; 0 disables |
| `calibration_cost_noise` | 0.3 | Bounded log-cost perturbation strength, from 0 to 1 |
| `calibration_max_detour` | 1.5 | Maximum unperturbed candidate cost relative to the best retained candidate |
| `calibration_temperature` | 120 | Fixed route-logit scale in seconds |
| `calibration_assignment_iterations` | 24 | Maximum cached-path congestion steps per hour and assignment |
| `calibration_assignment_tolerance` | 0.01 | Flow and travel-time relative residual thresholds |
| `calibration_prior` | 0.01 | Bound-scaled quadratic prior weight |
| `calibration_distance_min_fraction` | 0.1 | Distance floor as a fraction of the original calibrated reference |
| `calibration_distance_max_fraction` | 1.0 | Default distance cap as a fraction of the original calibrated reference |
| `calibration_penalty_max` | 0.5 | Default cap on each hierarchy/city coefficient; zero remains allowed |
| `calibration_max_pool_gib` | 96 | Retained route-pool ceiling, allocated as needed; excludes the base graph and transient construction buffers |

All other options and validation rules are in `settings.py`. Assignment logs
show hourly iteration counts, flow change, travel-time residual and elapsed
time. Reaching an iteration budget is not an equilibrium certificate.

`mode_choice.run` writes `routing_calibration/calibration.json`, containing
accepted/rejected proposals, count metrics, mixed-share diagnostics, final
coefficients, cache size and timing. Its main `calibration.json` includes this
report. The final `network_routing.json` records the fitted coefficient vector
alongside the retained routes, batch files and hourly network state. Intermediate
route pools, proposal snapshots and network states stay in RAM; final exports
use the existing network-calibration checkpoint workflow.
