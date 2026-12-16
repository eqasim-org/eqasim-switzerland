# Network calibration with congestion feedback

Native road routing and probability-based rerouting are enabled by default during
population network calibration. The corresponding settings are:

```yaml
mode_choice_car_routing_backend: native
mode_choice_calibrate_alphas: true
mode_choice_calibration_level: network
mode_choice_network_method: expected
mode_choice_network_reroute: true
mode_choice_network_reroute_storage: memory
mode_choice_network_reroute_warmup_evaluations: 20
mode_choice_network_reroute_interval: 10
mode_choice_network_canton_share_tolerance: 0.01
mode_choice_network_max_evaluations: 200
mode_choice_network_h3_resolutions: [6, 7, 8]
mode_choice_network_h3_refinement_evaluations: [11, 51]
mode_choice_network_expected_canton_objective_weight: 1.0
```

Set `mode_choice_calibrate_alphas: false` to skip all calibration, or disable
route-preference calibration and set `mode_choice_network_reroute: false` for
fixed-route personal ASC fitting. Java routing and the sampled
network-calibration method require those native feedback layers to be disabled; feedback
requires native routing and exact expected-choice calibration.

The default storage is `memory`: one persistent C++ engine owns the CCH topology,
metric, hourly float64 travel times and packed routes. Routes use uint32 arc
indices with uint64 CSR offsets; there are no retained per-trip Python objects or
link-ID strings. Python passes contiguous NumPy probabilities directly through a
C ABI. Static Polars feature columns and sparse counting-link contributions also
stay in memory. Use `mode_choice_network_reroute_storage: files` for the previous
streaming implementation when memory is limited.

## Sequence

When shared route-choice calibration finishes, its fitted unperturbed link
penalties are fixed and the alternative pool is released. Every personal-ASC
reroute uses one deterministic minimum-cost CCH itinerary per request on the
full legal network. No fresh random alternatives or route draws occur here.
Turn restrictions and class-specific permissions remain enforced. Congestion
times can change the minimizing path; the seed cannot change it for fixed costs.

Mixed calibration runs first: Swiss-only global shares, canton additions with
85% canton coverage, and the short final global pass. Network calibration then
uses expected shares for its global and canton fits, without drawing choices.
Network calibration warms up on the existing assignment until a step is accepted
after at least 20 objective evaluations. After warmup, it alternates ten accepted
joint optimizer updates with one congestion refresh. Line-search trials are not
accepted updates and do not trigger rerouting. After each refresh, one expected-share pass makes exactly
one PT-relative log-ratio canton-ASC update; it does not run a canton fit to
convergence. Cantons already within the one-percentage-point band are unchanged.
Agent ASCs are held fixed for that single update, then both agent and canton ASCs
continue to be optimized jointly. A segment can finish earlier at a stationary
point or tolerance. The 200-evaluation network budget includes these single
canton passes and one final seeded population draw; routing
passes are reported separately. The maximum number of refreshes follows the
configured warmup, accepted-step interval and overall evaluation budget. No new
refresh starts without enough budget for a canton pass and a new joint baseline.
The next joint evaluation measures the result of the
single canton update; it is not reported as already converged.

H3 refinement becomes due after expected evaluations 10 and 50. Resolution changes
from 6 to 7 to 8 wait for the next accepted step, before restarting curvature
and evaluating the new objective. A line search may cross the scheduled boundary
while retaining its original objective. Single canton passes count toward these boundaries.
The report and logs record accepted steps separately.

For each refresh, exact tour-graph marginal probabilities determine the car
weight of each selectable trip. These probabilities include the configured agent or tour
car ASC, canton constants, vehicle continuity and passenger-history terms.
Fixed background car/truck demand keeps its original weight and fleet PCU.
Passengers and unavailable drivers contribute zero additional vehicles; their
road alternatives remain available as zero-flow routing probes where needed.
No independent trip-level probability approximation or random demand draw is used.

The native C++ adapter performs two parallel path passes per departure hour:

1. Assign probability-weighted cars and fixed background traffic using the latest
   hourly travel-time state. The first refresh starts from the initial native
   assignment's saved congestion state.
2. Accumulate PCU passages in deterministic input order. Calculate hourly BPR
   times using `sample_size * hourly_capacity`, and smooth them against the
   preceding state with `mode_choice_native_smoothing` (normally 0.5).
   `mode_choice_native_min_speed_kmh` defaults to **2 km/h**: congestion times are
   capped at `max(free_flow_time, length / minimum_speed)`. Smoothing, loaded
   warm starts and speed recalibration retain this same bound. Links whose
   configured free-flow speed is already below the floor are never accelerated.
   The cap applies in the shared C++ VDF, including initial assignment and
   persistent probability-based feedback; source caches remain read-only.
3. Route every alternative on that updated, frozen state. This second pass does
   not add vehicles to its flow vector. Keep its packed paths and dense hourly
   state in the persistent engine for the next refresh. Reduce repeated station
   passages directly from numeric arc indices, without CSV/JSON parsing.

Thus, the two path passes use successive travel-time states. One refresh is a
lagged congestion-feedback step, not a complete traffic-equilibrium solution.
The next refresh reconciles demand and paths again. Gap checks from the ordinary
native assignment are not repeated during this one-step update. Early completion
requires expected calibration convergence, a small BPR state residual, and small
mean changes in car probabilities, followed by a final evaluated/sample segment.

New native runs persist `travel_times.bin` for every arc and all 24 hours.
Older cached runs can initialize from `link_states.csv`: recorded positive-flow
arc times are retained and unrecorded arcs start at free flow. All subsequent
states retain every arc, including residual congestion on zero-flow arcs. In
memory mode they are written only with the final result.
Truck access and speed limits, distance penalties and toll coefficients use the
same native inputs as the initial assignment. PT, bike and walk stay on their
prepared variables.

## Optimizer and cache consistency

The assignment is fixed throughout each L-BFGS segment, including its line
searches and gradients. After a refresh, the optimizer starts a new segment and
retains the latest accepted daily-person and canton coordinates. An interrupted
line-search trial is never used as the next initial point. Canton constraint
directional penalty weights and the current penalty carry forward; only curvature and
route-dependent best-state rankings are discarded because the objective and
routes changed. Routing weights use that same accepted state, so the network
refresh and the next ASC warm start stay aligned.
The per-routing interval and warmup thresholds are checked only in the optimizer's
accepted-step callback. Each segment receives the remaining overall budget,
rather than a ten-trial limit. Only the final overall cap may interrupt an
unfinished line search. `expected_max_line_search` defaults to 40 trials per step.

Every objective evaluation includes a smooth canton mode-share target loss,
in addition to adaptive quadratic penalties for tolerance-band violations. The target
loss is one half of `expected_canton_objective_weight` times the mean squared
excess beyond the tolerance band divided by `canton_share_tolerance` squared.
Both canton share loss terms and their gradients are zero inside the band,
including when weights from previous violations are retained. Cantons have equal
weight regardless of population size. Setting its weight to zero disables
the smooth term while retaining the constraints. Final-output selection keeps
its separate best feasible (or least-violating) checkpoint; it does not roll
back the working optimizer after every routing refresh.

`rerouting.inputs` prepares compact road-utility feature files once. H3 cells,
whole-person batches and trip indices are reused. Each refresh updates car and
passenger travel time/distance and the corresponding DMC utility terms. Driving
cost, parking duration/cost and parking search time retain their initial prepared
values; they are not repriced or recalculated after rerouting. Other mode utilities stay fixed. In-memory prepared batches
retain their tour graphs, grouping and random tapes when utilities change.
Prepared-batch caching can still be disabled. Memory routing retains compact raw
utility overrides so uncached batches receive the updated road utilities.

Route contributions, fixed background passages and capacity envelopes are rebuilt
numerically for each assignment. Only positive-weight stations and potentially
overloaded links remain in the optimizer's sparse matrices. Static H3 metadata
and complete-person ordering are reused and checked. The memory store owns its
numeric arrays, so refreshing native route buffers cannot invalidate an active
optimizer's data. One final checkpoint writes updated utility batches, person
indices, sparse arrays and `network.parquet`; its manifest is marked
`expected_only` because sampled-method influence matrices are not produced.

Upstream Synpp artifacts remain read-only. In memory mode, intermediate routing
updates write neither route CSVs, probability binaries nor hourly-state files.
The final route CSV/JSON and dense state are exported once for MATSim/SUMO route
reuse and saved-result replay. In `files` mode, superseded assignment data are
removed after the next complete assignment; per-epoch logs and metrics remain.

The last assignment's convex lower bound describes only that fixed-assignment
objective. The coupled calibration/routing procedure does not claim a global
congestion optimum or report a global optimality certificate.

## Outputs and execution

`network_routing.json` points to the final route CSV, hourly state, contribution
manifest and utility batches. SUMO route reuse and MATSim population routing read
these final itineraries. Expected and sampled final count diagnostics use the
same assignment. Count plots retain the initial expected mixed-calibrated flows
on the matched counting links. `routing_epochs` in the calibration report records
evaluation counts, routing timings and network/probability residuals.
It also records accepted-step counts, continuation diagnostics and the active
constraint penalty for each routing epoch.
`canton_corrections` records the single update after each refresh, its expected
share error before the update, updated canton names and resulting ASC offsets.
Expected evaluation totals include those passes; `network_iterations` counts
joint objective evaluations separately.

A normal pipeline run uses the options above. For existing completed inputs,
`scripts.run_cached_mode_choice` can replay the production stage without modifying
Synpp metadata or rebuilding the population. It requires an explicit manifest of
fulfilled stage-pickle paths, their file versions, and the pinned RoutingKit
library directory:

```sh
uv run --no-sync -m scripts.run_cached_mode_choice \
  --config /path/to/private/run/config.yml --inputs /path/to/private/run/inputs.json --check
uv run --no-sync -m scripts.run_cached_mode_choice \
  --config /path/to/private/run/config.yml --inputs /path/to/private/run/inputs.json
```

The replay verifies its inputs, compiles the current C++ adapters into its own
working directory, prepares rerouting attributes once, and executes
`mode_choice.run`. It writes `summary.json` and a saved-analysis manifest on
success. Use a fresh working directory for a new completed run. Scenario/input
changes require the normal Synpp dependency graph instead of a saved-input replay.

## National benchmark

On 8,719,063 trips and 1,563,164 road arcs with 48 threads, two persistent-engine
refreshes took 16.93 and 16.01 seconds. Numeric station/capacity reduction took
2.66 and 2.54 seconds. About 730 million path arcs occupied roughly 4.03 GiB of
retained route/state/contribution buffer capacity; measured process peak RSS was
about 7.4 GiB (before loading utility/model caches).

The previous file-based national refresh took about 258 seconds including the
second routing pass and text export. These are routing/contribution measurements,
not complete calibration timings: utility updates and optimization are additional,
and final interoperability export still occurs once. Local parity tests compare
successive hourly states, paths, fixed PCUs, sparse passages, whole-day gradients
and saved-choice replay with the file implementation.

## Agent or tour car constants

`mode_choice_network_asc_scope` selects the network-calibration unit: `agent`
(default) shares a car ASC across all of a person's daily car legs; `tour` shares
one ASC across the legs with the same `(person_id, tour_index)`. The adjustment
is added **per car leg**, preserving the utility interpretation of agent mode.
It is estimated as an alternative scope, rather than an additional agent-plus-tour
layer. Existing magnitude bounds (`mode_choice_network_max_person_asc`), shrinkage,
H3 priors and cantonal share constraints apply to the selected unit.

Tour grouping is prepared once per assignment from the existing tour batches.
Routes, station passages and physical person batches stay unchanged; the new
option is declared only by calibration, so it does not invalidate synthesis or
initial routing. All stations crossed by a tour contribute jointly to its
objective and exact derivative. Tour alternatives and the handling of long tours
continue to enforce vehicle continuity. Rerouting carries the latest tour and
canton coordinates forward in their original order.

Agent mode exports `network_person_ascs.parquet`. Tour mode exports
`network_tour_ascs.parquet` with `person_id`, `tour_index`, and `carASC`; it does not
invent a daily-person value by averaging tours. Calibration JSON records
`asc_scope`, `personal_asc_scope`, and the matching `personal_asc_file`. The
existing ASC analysis stage reads either export and labels the observation unit.

To select tour mode in an existing configuration:

```yaml
config:
  mode_choice_network_asc_scope: tour
```
