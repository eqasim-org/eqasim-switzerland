# Loaded-network speed calibration

`mode_choice.calibration.speed_calibration` fits six speed multipliers to the
historical travel-time observations from `analysis.travel_times.APIs.target`.
It runs inside shared routing calibration, before personal ASCs:

**mixed → (speeds → routing utilities → mixed), up to 15 rounds → personal ASCs**.

Routing coefficients and speed factors remain fixed during the final personal
ASC layer. Its deterministic rerouting continues using the calibrated speeds,
learned routing costs, current car probabilities and smoothed hourly BPR state.
Initial driving and parking costs remain fixed.

## Preparation and execution

All mode-choice routing reads `matsim.scenario.network.final["network"]` directly,
including when `route_population_once: true`. That option prepares endpoints and
reuses itineraries; it does not select another network. Speed calibration changes
its private native arrays and never edits the final-network stage's cached files.

The monitored `preprocessing` stage snaps each observation to the native graph
once, preserves its identifier and departure hour, and writes zero-weight probe
demand, observation targets and per-link group indices to its own Synpp cache.
The six groups combine the existing hierarchy (motorway/trunk, primary/secondary,
local) with intersection with a city-centre polygon (`city_score > 0`). Ramps
follow their hierarchy. Spatial operations never occur inside optimization.

The target stage uses the existing configured API data source and request policy.
The speed stage itself makes no API requests. For TomTom it consumes the stored
historical congested travel times, in seconds, with distance in metres. Nonempty,
uniquely keyed observations are required when speed calibration is enabled.

A separate persistent native probe engine reuses the prepared topology and
receives the demand engine's current loaded hourly travel times. Probes follow
minimum travel time, without the learned route-preference penalties, toll or
border penalties. They obey the same access and immediate-turn restrictions as
the road graph. They contribute no flow and never update BPR. Each path uses the
network state for its departure hour, matching the existing assignment convention.

For a fixed path and flow, let `s[g]` be a group speed factor. Native C++ reduces
its links to six exposures:

```
A[i,g] = sum(current_loaded_link_time * current_speed_factor[g])
predicted_time[i] = sum(A[i,g] / proposed_speed_factor[g])
```

Under fixed-flow BPR, this is exact. With travel-time EMA and changing routes it
is a local surrogate. SciPy optimizes just six log factors, using an analytical
Jacobian and bounded least squares. The objective is mean squared relative
time error plus a log-space prior towards one. Unobserved groups consequently
retain unit factors. This small solve does not benefit from JAX compilation;
routing, BPR updates and path reductions remain parallel C++.

Each proposal is damped, applied to the native free-flow baseline and hourly
state, and checked by congestion assignment and new probe shortest paths. It is
accepted only if actual relative time MSE improves on the same observation
cohort. A rejected update is backtracked up to three times, then rolled back,
including both free-flow speeds and the congestion state. Unreachable probes
and probes whose route/observed distance ratio exceeds the configured symmetric
bound are excluded before fitting. All exclusions and trial results are logged.

The following route-utility fit uses weighted traffic-count MSE, then mixed mode
shares update car probabilities and congestion. Routes are enriched between
rounds. Early stopping requires stable count objectives, stable speed updates,
converged mixed shares and settled assignment. These alternating conditional
fits do not certify a global optimum. Since observations contain congestion,
factors are effective baseline corrections conditional on the BPR model and
demand, rather than independent measurements of uncongested legal speed.

## Configuration

Speed fitting defaults to enabled within native, in-memory, expected-flow shared
routing calibration. Other calibration levels and the master off switch skip it
and its API-target dependency. Disable only this layer with
`mode_choice_speed_enabled: false`.

| Option | Default | Meaning |
|---|---:|---|
| `mode_choice_routing_calibration_rounds` | 15 | Maximum shared speed/routing/mixed rounds |
| `mode_choice_speed_enabled` | true | Fit speed factors in shared routing calibration |
| `mode_choice_speed_minimum_factor` | 0.5 | Lower speed multiplier |
| `mode_choice_speed_maximum_factor` | 1.5 | Upper speed multiplier |
| `mode_choice_speed_damping` | 0.5 | Initial fraction of the proposed log-factor update |
| `mode_choice_speed_prior` | 0.01 | Log-factor regularization towards one |
| `mode_choice_speed_max_evaluations` | 50 | Small least-squares budget per shared round |
| `mode_choice_speed_max_distance_ratio` | 1.5 | Maximum observed/simulated distance mismatch in either direction |

Every factor starts at **1**, relative to the input network's existing freespeed.
Existing regional corrections are already included in that input and are not
reapplied. Calibrated speed is `free_speed * speed_factor`, in m/s. A fresh
assignment replay must apply the factors before reading its calibrated hourly
state; that state can legitimately be faster than the original baseline.

## Cache outputs

`mode_choice.run` publishes:

- `car_routes.csv`: **all routed road requests**, including unselected car
  alternatives, passengers with zero assignment weight, and fixed background
  cars, freight and LCVs. It retains person/trip keys and complete link paths.
  Unroutable requests retain their explicit missing-route values.
- `speed_factors.parquet`: `link_id`, `free_speed` (input m/s), `speed_factor`.
- `calibrated_network_parameters.json`: routing utility coefficients, group
  speed factors, formulas, units and relative paths to the link table and routes.
  Group factors are small; millions of per-link values remain in Parquet.
- `network_routing.json`: existing network-state manifest, additionally pointing
  to the published speed factors and combined parameter JSON when rerouting ran.
- `routing_calibration/speed_calibration/calibration.json`: settings, accepted
  trials, relative MSE, exclusions, factors and elapsed time per round.
- `routing_calibration/speed_calibration/probes.parquet`: observed and simulated
  times/distances at the final shared-calibration state, with the inclusion mask.

The speed fitter owns its numerical outputs in its cache subdirectory. The run
collector copies those artifacts once; immutable route and factor files use hard
links on the same filesystem, with a copy fallback. There is no intermediate
national CSV or JSON serialization during optimization. Probe engines are closed
before personal ASC calibration. Final paths are exported by the existing
native checkpoint after personal calibration, using deterministic fitted costs.

With calibration disabled, the native backend still exports all road paths,
unit speed factors and the initial routing coefficients. The Java backend also
publishes its full road CSV and unit factors. Pandana retains its travel-time
contract and cannot supply complete reusable itineraries; shared routing/speed
calibration requires the native backend. The separate population-route collector
filters the full alternative CSV by final selected modes for MATSim preparation.
