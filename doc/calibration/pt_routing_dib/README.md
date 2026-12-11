# Distribution-based PT routing calibration

`calibration.pt_routing_dib.calibrate` fits the production timetable router's relative
travel, walking, waiting and transfer costs. It uses `matsim.runtime.eqasim`, never
the legacy `calibration.pt_routing.eqasim` build. No full synthetic population or
MATSim simulation is needed for the calibration itself, although uncached upstream
network/schedule preparation can be substantial.

## Run and apply

The pipeline's fixed routing defaults use the 2026-12-11 covariance-warmed calibration
search point at evaluation 1593, rounded to the shared XML writer's three decimals.
Positive hourly costs are rail 1, bus 2.020, tram/subway 1.435, other PT 0.300,
walking 2.941 and waiting 1.867. Per-transfer costs are rail–rail 0.329,
intermodal 0.240 and other 0.114; the common transfer base is zero.
The selected search point had training objective 0.422571 and validation loss 0.831564.
Selection uses the training objective; the finite search does not certify a global optimum.
Calibration stages retain their explicit initial coefficients and prior anchor for
reproducibility. Configurations enabling parameter calibration still use their selected
calibration result instead of these fixed defaults.

Copy your working scenario configuration, retaining its network, GTFS date, runtime,
data paths and resource settings. To estimate without changing pipeline parameters,
replace its `run` list with:

```yaml
run:
  - calibration.pt_routing_dib.calibrate
```

Run the copy from the repository root with `uv run -m synpp YOUR_CONFIG.yml`.
To have subsequent routing and simulation consume this estimator, set:

```yaml
config:
  calibrate_pt_routing_params: true
  pt_routing_calibration_method: dib
  pt_routing_dib_backend: rust
  pt_routing_dib_max_evaluations: 1000
  pt_routing_dib_population_size: 0  # Automatic from the number of fitted parameters.
  pt_routing_dib_restarts: 1
```

These are additions to the existing `config` mapping, not a complete runnable
scenario configuration. Fixed parameters and the legacy estimator remain available;
existing configurations are unchanged. The calibration's own routing configuration
explicitly uses fixed initial parameters to break the dependency cycle.

The Rust backend requires the RustRouter source used by production and Cargo/Rust
1.90 or newer. The current `run.sh` loads Rust 1.85; the worker automatically reuses
a suitable existing toolchain under `~/.local/share/eqasim/toolchains` when needed.
It discovers the existing versioned source installation under
`~/.eqasim/rust-router/v0.3.0/<platform>/source` or accepts:

```yaml
config:
  pt_routing_dib_rust_source_path: /path/to/RustRouter
  pt_routing_dib_cargo_binary: cargo
  pt_routing_dib_javac_binary: javac
```

Use the explicit source option for custom installations or other versions. External
source contents enter cache validation. Compilation writes only inside this stage's
cache and uses Cargo's offline dependency cache. If dependencies are missing, prepare
them with the cluster's usual Cargo/proxy setup before running. No Rust checkout,
installed package or upstream cache is patched. Load the JDK used by the selected
runtime; `javac` falls back to the sibling of the configured Java executable.

`pt_routing_dib_backend: java` selects the persistent SwissRailRaptor implementation
from the same JAR and requires no Rust toolchain. Both adapters use additive mode-pair
penalties and support candidate-specific hourly utilities. They reject unsupported
range/intermodal/capacity routing and a pre-existing time-dependent transfer penalty.

## Estimator and observability

Rail disutility is fixed to 1 per hour to identify relative scale. Eight coefficients
are fitted when supported by training observations: bus, tram/subway, other PT,
walking, waiting, and rail–rail, rail–other and other–other transfer costs. All costs
are nonnegative; time rates have strictly positive lower bounds. Transfer costs are
utility units, not seconds. The common per-transfer base remains zero, avoiding
redundancy with the three category penalties. Distance-dependent coefficients are
not introduced: the returned schema is directly usable by production.

Waiting disutility is constrained to **at least 1/hour**, the fixed rail reference.
Its default bounds are `[1, 6]`; explicit bounds below 1 are rejected. The corresponding
exported waiting utility is at most `-1/hour`. This does not change the legacy estimator.

Raw 2015 trip and stage identifiers are joined before diary cleaning can split loops
or renumber trips. The reference contains domestic weekday chains with PT and
walking stages only. Mixed car/bike access, air and ambiguous modes are excluded.
Identical-endpoint circular PT journeys cannot be fitted by a least-cost OD router;
their exclusion count is retained in the data audit.
Respondents, rather than individual trips, are randomly separated into training and
20% validation sets using the configured seed. Validation does not select parameters.

Targets include:

- Total transfers and each transfer category's distribution, including overflow.
- Probabilities of using bus, rail, tram/subway and other PT, and their joint
  16-category mode-combination distribution.
- Complete route-distance and route/OD detour distributions.
- Journey-duration distributions.
- Separate access and egress distance distributions.
- Walking-time and inferred waiting-time distributions.

Every target is conditioned on OD straight-line distance bins, by default
0–2, 2–5, 5–10, 10–20, 20–50, 50–100 and 100+ km. OD distance itself is a fixed input,
not something the router can fit. Its weighted distribution is saved explicitly.
Bus, rail, tram and other-PT usage probabilities by distance are also saved. A trip
can use multiple PT modes, so these probabilities need not sum to one.

Stage distances are summed without converting missing distances to zero. Access and
egress are the walking stages before/after the first/last PT ride; a missing walking
stage means observed zero access/egress. Waiting is the sum of gaps between stage
arrival and next departure clocks. Negative, missing or inconsistent clocks yield a
missing waiting target. This is a rounded survey proxy, not precise observed platform
waiting. Do not infer waiting from the full journey residual when explicit stage gaps
are available. Metrics with fewer than `pt_routing_dib_minimum_observations` (100)
training observations are disabled and documented. Walking/waiting coefficients remain
fixed when their direct time targets are unavailable; absent rare submodes are also
held fixed. Presence of data alone does not guarantee statistical identification.

The local data audit found 16,720 pure PT trips before removing 143 identical-endpoint
loops, with usable stage-based walk/wait observations. These counts are dataset-specific,
not constants.

## Objective

The objective is a composite minimum-distance criterion. Survey-weighted empirical
CDF distances compare ordered distributions; squared Hellinger distances compare
nominal usage distributions. Every histogram has an overflow category and explicit
routing-failure mass. No-path and walking-only results cannot silently remove hard
observations. Targets with missing survey observations use the same observation mask
in reference and prediction.

Within each metric, OD-bin weights mix population weight and equal-bin coverage
(`pt_routing_dib_bin_balance`, default 0.5). Reliability is shrunk by
`n_eff / (n_eff + minimum_observations)`, using Kish effective sample size, before
renormalization. This gives long-distance and sparse bins a visible role without
letting a handful of observations dominate. Metrics are averaged within groups, then
group weights combine transfers (3), usage (2), distance (2), duration (1), access/egress
(1), walking (1), waiting (1). A weak squared prior (0.001) on movement within coefficient
bounds stabilizes weakly identified directions. These are explicit modeling weights,
not a claim of statistically efficient inverse-covariance GMM or a likelihood.

Unlike losses on raw totals, this objective is invariant to multiplying every survey
weight by a constant. Joint mode combinations and distance conditioning prevent some
of the cancellation possible when fitting only national marginal totals.

## Search, efficiency and limits

CMA-ES uses one continuous search in normalized bounded coefficients. Automatic
restarts are disabled (`pt_routing_dib_restarts` must be 1). The population is
`max(16, 2*(4 + floor(3*log(d))))`, where `d` is the number of active coefficients:
20 for all eight coefficients. It retains the mean, covariance and RNG state until
CMA reports a stopping criterion or the full evaluation budget is exhausted. No
budget is reserved for a second search, and the population does not double.
The report distinguishes convergence criteria, budget exhaustion and other stopping
reasons. Generation records include sigma and per-coordinate search standard deviations.
Checkpoints from the old restart implementation are preserved but rejected for direct
resume; use a new working directory and warm-start from saved evaluated points.
The total candidate budget includes the
initial evaluation. Identical candidates are memoized. Final validation and two local
sensitivity probes per active coefficient are additional diagnostic routing calls.

The default uses **all eligible survey trips**, independently of synthetic-population
`input_downsampling`. `pt_routing_dib_max_trips: 0` means no subsampling. A positive cap
uses reproducible sampling without replacement within split/distance strata and
inverse-inclusion weight corrections. Prefer the full sample for final estimation.

The Java worker loads network, schedule and router data once, then creates lightweight
candidate-specific worker routers against shared data. The Rust backend first exports
the actual production `RustTimetableSnapshot` through a small helper compiled against
the configured JAR. It then starts a standalone Rust worker built directly against
RustRouter. The worker keeps the timetable, coordinate index and thread pool alive;
it compiles lightweight candidate costs against shared indexes built at the configured
lower coefficient bounds. The Rust API rejects any candidate below those bounds.
The relaxed reverse graph and regional potentials remain admissible; actual route
costs and dominance use the candidate's coefficients. Thread-local routing workspaces
retain their allocations across queries and evaluations. Older Rust checkouts without
this API retain a compatible rebuild-per-candidate fallback.
There is no timetable reload or server restart per evaluation. This avoids changing
the existing Java/native API, which binds costs to a router handle at initialization.

Rust searches use a zero work budget (no heuristic truncation). They retain production
candidate expansion policy and transfer graph semantics. As in production, the
search is over configured candidate stops, schedule and boarding/duration limits;
this does not mean searching every possible access stop in Switzerland. Backend speed
depends on the scenario; no national speedup has been claimed from fixture tests.

The optimum is the best training candidate found within the specified bounds/budget,
not a certified global optimum. Coefficients near bounds and nearly flat sensitivity
probes deserve inspection. Respondent-bootstrap loss intervals describe uncertainty
in the fitted distributions, not coefficient confidence intervals. Network/service
changes between the 2015 survey and the configured service date can bias preferences.

## Cache artifacts

Everything below is written under the calibration stage's `context.path()`:

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Settings, runtime JAR identity, source hash, tools, active/fixed coefficients, startup time |
| `reference.parquet`, `data_audit.json` | Sample, splits, weights, missingness, exclusions and limitations |
| `targets.json` | Training/validation target probabilities, thresholds, weighted/effective sample sizes |
| `survey_distance_distribution.csv` | Survey and train/validation OD-distance distributions |
| `survey_pt_usage_by_distance.csv` | Weighted bus, rail, tram and other-PT usage probabilities |
| `evaluations/NNNNNN.json` | Every candidate's parameters, loss components, predicted distributions, timings and UTC timestamp |
| `history.jsonl`, `evolution.csv`, `evolution.png` | Optimization evolution in machine-readable and plotted form |
| `generations.jsonl` | Restart/generation, population, mean, sigma and generation loss summaries |
| `optimizer.pickle` | Local CMA/RNG checkpoint; never load an untrusted external pickle |
| `best.json`, `initial_routes.parquet`, `best_routes.parquet` | Best search candidate and per-trip route diagnostics |
| `parameters.json`, `report.json` | Deployable parameter schema, rounded-parameter validation, sensitivity, bootstrap fit intervals and stopping reasons |
| `worker.log`, `routing_config.xml` | Build/startup/routing logs and local configuration copy |
| `timetable.bin`, `metadata.json`, `rust_worker/`, `classes/` | Production snapshot, geometry metadata and stage-local compiled helpers |

The shared config writer rounds coefficients to three decimals. Final diagnostics
reroute those exact exported values. Search coefficients remain available in
`best.json` and the optimization section of `report.json`.

Worker startup diagnostics report shared-index preparation time, index size and actual
pool size. Each evaluation's `worker_diagnostics` records coefficient compilation time,
routing elapsed time and query counts per worker. Counts measure worker participation,
not CPU utilization.

Rust worker diagnostics also record current/peak resident memory and each worker's
retained frontier, reconstruction and auxiliary allocations. Oversized reusable frontier
rows are released above 4 KiB each, and reconstruction arenas above 8 MiB are released
after a search finishes. These are retention limits, not limits on a running search;
no labels, paths or candidate stops are discarded to enforce them. The number of input
trips is not the main memory bound: every active trip query can explore a large scheduled
network and build many nondominated time/cost labels. Unbounded historical capacities
multiplied by 48 thread-local workspaces can retain much more memory than the input table.
The standalone Rust process also defaults `MALLOC_ARENA_MAX=2` and
`MALLOC_TRIM_THRESHOLD_=131072` to reduce libc's retention of freed allocations;
explicit environment overrides are honored.

A six-evaluation production replay (4,096 fixed trips, eight workers, AMD EPYC
9654, release builds, identical allocator settings) preserved every reported routing
metric exactly. Peak RSS decreased from 12.51 to 5.75 GiB; final RSS decreased from
12.51 to 4.27 GiB. Summed evaluation times were 136.05 and 135.19 seconds, respectively.
This verifies the retention fix on this sample; active searches can still need more
memory. `scripts/check_pt_routing_memory.py` reproduces the comparison and saves
per-evaluation measurements and exact-metric comparison status.

## Warm start after changing coefficient bounds

Use a new working directory and supply archives of earlier completed evaluations:

```yaml
config:
  pt_routing_dib_warm_start_paths:
    - /path/to/previous/calibration.pt_routing_dib.calibrate__HASH.cache
  pt_routing_dib_sigma: 0.03
```

Only points feasible under **all current bounds** are imported. The estimator checks
reference rows/weights/splits, target distributions/settings, production JAR, routing
configuration, timetable snapshot and geometry metadata. It recomputes the regularization
term using the new bounds. Target floating-point statistics allow only reduction-rounding
differences across CPU types; reference rows are compared exactly. A fresh CMA-ES state
starts at the best feasible training
point; the previous covariance is not loaded under a changed coordinate system.
The default coefficients remain the regularization anchor. Imported points are memoized,
and old points below the waiting floor are excluded rather than clipped and assigned
an incorrect cached loss. Validation does not select the seed.

Before optimization, the selected imported point is rerouted once; any training-loss
discrepancy rejects archive reuse. `warm_start.json` records imported/rejected/duplicate
counts and provenance; `warm_start_check.json` records the independent rerouting check.
The search budget applies to new CMA candidate evaluations; imported observations are
reported separately and incur no routing calls.

## Isolated Slurm execution

### Full-archive covariance warm startup

Set `pt_routing_dib_warm_covariance: true` for the priority objective to use **all**
unique feasible evaluations in `warm_start_paths`, rather than the bounded replay
shortlist. Full stored route-distribution statistics are rescored using current
training targets, group weights, asymmetry multipliers, fixed normalizers and prior.
No archived scalar loss or validation ranking is used. Missing current metrics cause
an error: old archives without in-vehicle distributions need rerouting before use.
Reference rows, production runtime, timetable and geometry must still match exactly.

The search mean is the best rescored point, including any useful prior sensitivity
probe. Every unique point contributes to the initial full covariance: deterministic
rank weights decrease smoothly by a factor of 1000 from best to worst, remaining
positive. In normalized CMA sampling coordinates (including inversion of the bounds
transform), displacement lengths are clipped at `4*sigma*sqrt(d)` before computing
the weighted second moment around the best point. Twenty percent identity shrinkage
and bounded eigenvalues prevent singularity or unstable historical directions.
The initial sigma is the archive RMS spread, limited to 10–100% of the configured
sigma. This is a regularized archive-informed initializer, not reconstructed CMA
evolution paths or a statistical coefficient covariance estimator.

Past restarts and differing populations do not form a single legitimate CMA path.
Evolution paths therefore initialize fresh. The full Gaussian covariance is installed
through CMA's sampler API; later mean, covariance, step-size, evolution paths and RNG
state are checkpointed together, before the first routing evaluation and after every
generation. No automatic restarts occur. `covariance_warm_start.json` saves every
training rank/weight, covariance matrix, eigenvalues, condition number, mean and sigma;
`warm_start.json` records reuse counts, provenance and import time.

For an existing prepared scenario, set `pt_routing_dib_config_path` to its MATSim
routing config and `eqasim_path` to the production Switzerland JAR. This bypasses
network/population reconstruction while retaining the `matsim.runtime.eqasim` runtime
contract. External network/schedule identities enter cache validation. Use a separate
`working_directory` so active simulations' caches are never invalidated.

Submit from the repository root:

```bash
mkdir -p logs
sbatch scripts/run_pt_routing_dib.sh "$PWD" /path/to/config_pt_routing_dib.yml
```

The launcher requests one task, 48 cores, 4 GB per core (192 GB total) and 24 hours. It pins the task to
allocated cores, sets the routing pool size from `SLURM_CPUS_PER_TASK`, limits BLAS/OpenMP
to one thread, and gives Java the same processor count. Java only exports the production
snapshot once; all repeated routing runs directly in the persistent Rust process.
The job records allocation/affinity in `launch_JOBID.json` and copies the completed
parameter artifact to the working directory's `calibrated_pt_parameters.json`.
Set `pt_routing_dib_rust_source_path` to the separate Rust checkout containing
`CostModel::with_costs_using_lower_bounds` to enable shared-index calibration.

`pt_routing_dib_resume` defaults to true. **Synpp deletes incomplete stage directories
before rerunning them**, so do not restart the ordinary pipeline to resume a partial
optimization. Instead, while its cache and dependencies still exist, run:

```bash
uv run -m calibration.pt_routing_dib.resume /path/to/calibration.pt_routing_dib.calibrate__HASH.cache
```

This invokes the saved stage context directly, recovering completed evaluation files
and optimizer/RNG state. Source/data/settings/runtime identities must match;
incompatible history is rejected before replacing existing statistics. It does not
register completion in Synpp's metadata; use the completed `parameters.json` and report
as standalone artifacts, or allow a later ordinary pipeline run to execute its own
calibration. To use the saved result directly without recalibrating, add
`pt_routing_dib_parameters_path: /path/to/parameters.json` alongside
`calibrate_pt_routing_params: true` and `pt_routing_calibration_method: dib`.
The import stage validates the schema and hashes the file contents for cache invalidation.
Synpp may also invalidate and rebuild a stage when code/inputs change,
so copy reports out before experiments if they must be retained across such changes.
No checkpoint or simulation cache is rewritten outside the consuming stage.

## PT priority objective

Set `pt_routing_dib_objective_profile: pt_priorities` with
`pt_routing_dib_group_weights: {transfers: 0.5, usage: 0.3, in_vehicle: 0.2}`.
The legacy distribution objective remains available with `objective_profile: legacy`.
The priority profile removes distance, total journey duration, access/egress, walking
and waiting distributions from the loss. Walk/wait coefficients remain bounded routing
parameters; waiting cost remains at least 1/hour and rail stays fixed at 1/hour.
Tram and subway remain combined. All distributions retain OD-distance conditioning,
survey weights and sparse-bin reliability correction.

Total transfer-count CDF error has 70% of the transfer-group weight, with 30% shared
by transfer types. A positive simulated-minus-observed CDF residual means too few
transfers; its squared penalty is multiplied by 3. Train usage above the observed
share multiplies that bin's rail-use Hellinger penalty by 3. Both multipliers are
configurable (`transfer_underestimate_multiplier`, `rail_overuse_multiplier`).
Overestimation of transfers and underuse of train still incur their ordinary penalties.

In-vehicle duration is measured directly from vehicle-stage timestamps in the survey
and boarding-to-alighting timestamps in Rust, including remaining vehicle dwell after
boarding. Total in-vehicle duration receives half the group weight; observed mode-specific
durations share the other half. Mode-specific distributions condition on survey use of
that mode for the corresponding OD, rather than on the simulated route's use of it.
Unavailable or sparsely observed duration metrics are documented and disabled.

Each raw group loss is divided by its fixed initial-coefficient training loss (floor
1e-5), so the 50/30/20 weights express relative improvement from that baseline.
Validation and bootstrap use these same training scales, never their own scales.
`objective_normalization.json` records the scales and the baseline routes are saved.
Successful-route distributions exclude failures; the weighted failure fraction is
added explicitly to the final loss. The weak default-coefficient prior remains.

For a changed objective, warm startup reroutes the requested `warm_start_seed` and
up to `warm_replay_limit` archived candidates (default 16 total), rescoring all selected
points with the new objective. The complete feasible bank and replay provenance are
saved; no old scalar loss or covariance is imported. The initial CMA mean is the
requested last optimum, even if a replayed candidate scores better on the new targets.
Every new evaluation saves its aligned route metrics in Parquet for future rescoring.

## Validation and independent comparisons

For an independent default-versus-best replay, `scripts/compare_pt_routing.py` takes
a calibration cache, a new output directory and a JSON snapshot of the branch's
default-parameter source (`content`, `display_url` and `sha`, as returned by GitHub
file retrieval). Use `--threads 6` to run from a terminal with six available CPUs.
The script reads the existing worker/snapshot without changing the calibration
cache, freezes `best.json` at startup, reroutes both coefficient sets in one worker,
and checks the best training loss against the archive. It writes a standalone HTML
report, a distance-bin figure, overall/bin/split CSV statistics, aligned trip-level
CSV/Parquet comparisons, raw responses and source/parameter provenance. Reported
means and mode-use shares condition on successful PT trips and available observations;
no-route fractions use all trips. Objective losses retain their explicit failure penalty.

Local tests cover distribution identity, weight invariance, overflow/failure handling,
identifier alignment, missing stage measurements, respondent splitting, sampling
weights, optimizer budget and resume. A three-stop real-JAR fixture verifies both
backends change itinerary after a cost update without restarting and compares their
distance/time/transfer metrics. Tests live in ignored `tests/` and are not tracked.
