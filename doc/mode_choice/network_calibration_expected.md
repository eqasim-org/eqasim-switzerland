# Expected-flow calibration of daily personal car ASCs

Enable mixed calibration followed by network calibration:

```yaml
mode_choice_calibrate_alphas: true
mode_choice_calibration_level: network
mode_choice_car_routing_backend: native
mode_choice_network_method: expected
mode_choice_network_expected_backend: cpp
mode_choice_network_max_evaluations: 200
```

The expected method and C++ backend are defaults for the network phase. Java
road routing is also supported. `threads` sets the native worker budget. No
JAX GPU or additional Python package is required; compilation needs C++17 and
OpenMP. `expected_backend: numpy` supplies a vectorized reference/fallback.
`method: sampled` preserves the earlier iterative sampled-choice implementation.

## One daily coordinate and every station

The unknown `theta_i` is a single additive car ASC for person i. It enters
**every car leg of that person's day**. It is not a separate trip, tour or
counting-station parameter. Each person's complete trips must remain in one
batch; preparation indices are checked and split/duplicate people are rejected.

All feasible tour sequences retain the existing car/bike location constraints
and car-passenger history terms. Computational tour splits preserve graph states.
The model's fitted/mixed mode and residence-canton constants remain in the base
utilities, including external residents' `fr` effects.
Small canton/mode ASC corrections are optimized jointly, with PT fixed as the
reference. They restore noncar mode shares even when car is unavailable. These
corrections remain separate from personal car ASCs and are folded into the
exported calibrated canton parameters.

For tour sequence a of person i, its utility receives
`theta_i * number_of_car_legs(a)`. Let `A_lt` count repeated directed link entries
on trip t, including sample expansion, and `B_l` denote fixed background:

```text
expected_daily_flow_l = B_l + sum_t A_lt * P_t(car | theta)
```

One trip can affect several stations and can cross a station more than once.
Every passage contributes to the joint objective. Contradictory station signals
are combined in the same daily-person derivative; they are not independently
applied to each trip or averaged into an assumed independent-trip response.

## Exact derivatives and native execution

The existing feasible-state graph defines `log Z`, the log partition function
over complete tour sequences. Forward/backward messages give exact per-trip mode
marginals. A second expectation-semiring pass computes `H(log Z) @ reward`:

```text
d E[station passages] / d theta_i
    = Cov(station passages, number of car legs)
```

The reward at each trip/mode includes all affected station-loss derivatives and
cantonal constraint derivatives. Summing car entries over every trip of person i
gives their daily-ASC gradient. This includes cross-trip covariance. Finite
differences validate the implementation; they are not used by the optimizer.

The C++ kernel evaluates tours in parallel and reuses one workspace per worker.
Small pattern groups remain serial to avoid parallel-region overhead. Graph
descriptors are cached in a bounded in-memory cache; utility-dependent weights
are recalculated. It performs no random draws during optimization. The same
mathematics has a vectorized NumPy implementation for comparison.

Each objective/gradient evaluation streams the person batches twice. The first
pass accumulates flows, expected canton counts and H3-prior statistics. The
second accumulates exact person derivatives and the prior gradient. No dense
station-by-person Jacobian, full alternative enumeration or full choice
DataFrame is needed. Turning off the existing prepared-batch cache and setting
`mode_choice_network_cache_max_mb: 0` enables streaming on low-memory machines.

## Joint objective and cantonal constraints

GEH is computed on total vehicles per mean hour across all lanes, preserving the
existing analysis convention. Target inputs remain veh/hour/lane and are
converted once using the network's lanes. This is a daily-average fit, not an
hourly observed-count calibration. Vehicle counts and PCUs remain distinct.

The default `mode_choice_network_count_loss: mse` minimizes reliability-weighted
MSE in **vehicles/hour/lane**. Both routing and personal-ASC calibration use the
same loss implementation in `mode_choice.calibration.count_loss`. The optimizer
divides raw weighted MSE by one fixed scalar: the reliability-weighted mean
squared target, floored at 1. This preserves the MSE minimizer and the relative
source weights; normalization never depends on simulated traffic. Reports retain
raw `weighted_mse_vphpl`, the normalization scale and GEH coverage separately.

The optional `mode_choice_network_count_loss: geh` retains the earlier
reliability-weighted mean of:

```text
z_l = GEH_l^2 / geh_threshold^2
count_loss = z_l + expected_hinge_weight * max(z_l - 1, 0)^2
```

This is a smooth convex function of nonnegative flows. Large failures above
the threshold receive extra weight. Added terms penalize daily PCU overload,
squared personal ASC deviations from the post-mixed model, and within-H3
variation among people with similar daily OD compositions. H3 regularization
uses every person's full daily OD mixture, not a single selected destination.

Every evaluation also includes a smooth canton-share target objective:

```text
excess = max(abs(simulated_share - target_share) - canton_share_tolerance, 0)
canton_objective = 0.5 * expected_canton_objective_weight
                  * mean((excess / canton_share_tolerance)^2)
```

The mean runs over canton/mode pairs, giving cantons equal weight. The weight
defaults to 1; zero disables this term. Its exact normalized-share derivatives
feed both the daily-person and canton ASC gradients in the existing pass.
The default network tolerance is 0.01: an error of up to one percentage point
has zero share loss and gradient. Initial mixed calibration keeps its separate,
tighter tolerances.

Every canton/mode expected share must lie within
`target +/- canton_share_tolerance`. Adaptive directional quadratic penalties fit
all these bands together. Retained directional weights increase pressure outside
the band while keeping both loss and gradient zero inside it. Bounded L-BFGS-B subproblems use analytic gradients,
line search and limited-memory curvature. There are no periodic 50-evaluation
cantonal fitting loops in this method. A weak squared prior regularizes the
additional canton constants and identifies their overlap with personal car
constants. Canton coordinates are scaled separately for national-size conditioning.
Personal ASCs retain the configured
absolute bound. The H3 prior starts at resolution 6; refinements to 7 and 8
become due after evaluations 10 and 50 and take effect at the next accepted step.
Spatial changes restart L-BFGS at its latest accepted point without interrupting
a line search or changing its objective.
Up to two seeded perturbation starts
explore additional stationary points; all starts share one evaluation budget.

Station observations remain in the same joint objective throughout optimization.
The best evaluated feasible state is retained. When shares are infeasible, the
least-violating evaluated state is retained and reported as such. No failed
constraint is silently treated as satisfied.
This output checkpoint is separate from the latest accepted optimizer state.
Periodic rerouting continues from the accepted agent/canton ASCs and retains
the canton directional weights and penalty, including when a segment ends
during a line search. Logs identify accepted steps separately from trial evaluations.
After each routing refresh, one expected-share pass applies a single log-ratio
canton-ASC update with person ASCs fixed, skipping cantons inside tolerance.
It is followed by joint optimization, not a separate convergence loop. This
expected-share pass consumes one evaluation from the existing network budget.

## Global lower bound and its limits

Expected flows are nonlinear in personal ASCs. Congestion-dependent routing
introduces another nonlinear mapping. L-BFGS-B and multistart alone cannot
certify a global minimum for this problem.

An additional convex problem permits independent car probabilities in [0,1]
for each trip, while retaining fixed background and fixed route contributions.
It drops tour continuity, canton constraints and nonnegative regularization.
Consequently its optimum is an optimistic lower bound for the actual model's
objective. The relaxed probabilities are never used to choose actual modes.

Frank-Wolfe uses sparse route products, scalar line search and a supporting-plane
duality gap. Each iteration supplies a valid global lower bound. Independent
per-link minimum/maximum envelopes supply another bound and an optimistic GEH
coverage ceiling. The certificate reports:

- feasible model objective and convex lower bound;
- remaining absolute optimality gap;
- whether the relaxation itself reached its duality-gap tolerance;
- whether the feasible expected ASC model closes the gap to tolerance.

`global_optimality_certified` refers only to the expected-flow objective on the
fixed itineraries and active H3 prior, within numerical tolerances. It does not
certify the sampled population, an endogenous-routing equilibrium, or perfect
fit to inconsistent observations. A loose lower bound does not prove that a
better feasible ASC fit exists.

## Evaluation budget and final choices

The default network budget is 200 model evaluations, including one final seeded
sampling pass. It allows at most 199 expected passes in total, including joint
objective/gradient evaluations and single post-routing canton passes;
line-search evaluations and restarts count toward that ceiling. Convex-bound
iterations do not call the mode-choice model and are reported separately.
Mixed calibration permits up to 20 initial global evaluations, 50 shared
cantonal rounds (stopping at 85% coverage), and five final global evaluations
at cantonal tolerance before network fitting.

After fitting, the original sampler generates one population with the retained
daily-person ASCs and configured seed. Realized station flows and canton shares
are measured again. The final `converged` flag requires realized GEH coverage,
cantonal shares and the configured capacity allowance to pass. An expected fit
can succeed while finite sampled counts fail; both results are retained.

The current assignment is fixed throughout this calibration. Updating congestion
requires rerouting and rebuilding the affected utilities and route contributions.
No inner ASC evaluation reroutes trips or modifies upstream caches.

## Options and outputs

All option suffixes below have prefix `mode_choice_network_`. Defaults and
validation live in `settings.Settings`.

| Suffix | Default | Purpose |
|---|---:|---|
| `method` | expected | Expected or legacy sampled calibration |
| `expected_backend` | cpp | C++ or NumPy graph moments |
| `max_evaluations` | 200 | Includes final sampled population; minimum 2 |
| `expected_prior` | 0.01 | Squared daily-person ASC prior |
| `expected_canton_prior` | 0.001 | Squared additional canton ASC prior |
| `expected_canton_bound` | 6 | Absolute additional canton ASC bound |
| `expected_spatial_prior` | 0.01 | Weighted within-H3 daily-OD variance prior |
| `expected_inner_iterations` | 25 | Maximum L-BFGS-B iterations per subproblem |
| `expected_max_line_search` | 40 | Maximum trial evaluations within one line search |
| `expected_constraint_rounds` | 8 | Maximum adaptive-penalty subproblems |
| `expected_share_penalty` | 100 | Initial share constraint penalty |
| `expected_canton_objective_weight` | 1 | Equal-canton squared excess outside the share band; zero disables it |
| `expected_penalty_growth` | 5 | Penalty growth when feasibility stalls |
| `expected_gradient_tolerance` | 1e-5 | Gradient tolerance after person-count scaling |
| `expected_hinge_weight` | 1 | Extra penalty above GEH threshold |
| `expected_starts` | 2 | Maximum deterministic starts |
| `expected_restart_scale` | 0.25 | Restart perturbation in utility units |
| `relaxation_iterations` | 20 | Convex bounding steps; zero uses link-envelope bound |
| `relaxation_tolerance` | 1e-4 | Absolute bound/certificate tolerance |

Existing `geh_threshold`, `geh_target_fraction`, `max_person_asc`, H3,
`canton_share_tolerance`, `capacity_penalty`, `capacity_tolerance` and cache options
remain active. Legacy learning rates, OD-response weights and periodic-canton
settings apply only to `method: sampled`. `mode_choice_network_cxx` defaults to
`g++` in the monitored runtime build stage.

Existing analysis/replay artifacts retain their contracts:

- `network_person_ascs.parquet`: one `person_id, carASC` row per person.
- `network_flows.parquet`: `initial_flow` is expected post-mixed flow;
  `final_flow` and daily vehicle/PCU columns describe the sampled population.
  `expected_flow` and `expected_daily_vehicles` describe the retained expected fit.
- `network_expected_calibration.json`: expected and realized diagnostics,
  gradient history, constraint rounds, lower bounds and certificate scope.
- `calibration.json`: the same network report nested after the mixed report.

The generated choices are reproducible by adding exported personal ASCs and
reported canton corrections to the same post-mixed base utilities and rerunning
the sampler with the same seed. The final calibrated parameter file already
includes those additional canton corrections.

## Validation and performance

Local tests independently enumerate small feasible tours, compare covariance
products to exact enumeration and finite differences, and cover split tours,
passenger history, whole-day multi-station effects, repeated link passages,
cantonal redistribution, budget enforcement, low-memory streaming and seeded
replay. A small restricted problem is compared with a dense scalar grid; its
infeasible relaxed solution is explicitly not called a certified ASC optimum.

On a cached national batch of 15,000 people, 59,361 trips and 23,956 tours on
six allocated CPUs, warmed native marginals took about 0.04 s and marginals plus
the covariance product about 0.08 s. NumPy took about 0.15 s and 0.26 s. These
measurements cover graph computation, not whole-population sparse assembly,
disk reads, optimization or end-to-end convergence. The local reproducible
benchmark is `tests/benchmarks/benchmark_expected_calibration.py`.

## Optional congestion feedback

The native router can refresh congestion and itineraries between optimization
segments. See [network rerouting](network_rerouting.md) for the warmup, exact car
probability weights, BPR smoothing, budgets and saved-input replay workflow.
