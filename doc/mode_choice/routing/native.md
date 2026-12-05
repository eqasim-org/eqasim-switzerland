# Native CCH road assignment

For count-guided distance, hierarchy and city-centre preferences, see
[shared route-preference calibration](calibration.md).

This is the default road backend. Its settings can be explicit in the configuration's `config` section:

```yaml
mode_choice_car_routing_backend: native
mode_choice_native_turn_restrictions: true
threads: 24
```

Native replaces Java car/truck
routing and MARouter assignment; `use_marouter_in_mode_choice` applies only to
the Java car backend. PT, walking and cycling retain their independent backend
choices. Shared prepared facilities provide reusable endpoints; Java can route PT.

Full link itineraries for candidate cars, fixed road cars, freight and LCVs are
always written to `car_routes.csv`, including when
`mode_choice_calibrate_alphas: false`. Network calibration retains final paths in
its checkpoint; `routing.eqasim.exports.road_routes_path(context)` selects those
when available. Saving paths is independent of `route_population_once`, which
controls their reuse by the downstream MATSim population router. Pandana remains
a travel-time/distance backend and does not produce full link itineraries.

## Stages and runtime

| Stage | Result |
|---|---|
| `mode_choice.routing.native.runtime` | Compiled standalone C++/OpenMP executable |
| `mode_choice.routing.native.network` | Indexed network, original link IDs and reusable topology order |
| `mode_choice.routing.native.demand` | Mixed trip table, endpoint indices, weights and canton diagnostics |
| `mode_choice.routing.native.run` | Assignment logs, route CSV, variables, iterations and hourly link states |
| `mode_choice.routing_variables.car` | Existing trip-keyed time/distance result and separate driving-cost artifact |

The runtime builds RoutingKit commit
`54d49bb0cdea56dde182357522e4e86a03c57852`, from
<https://github.com/RoutingKit/RoutingKit>. It needs Git, make, a C++17 compiler,
OpenMP and zlib. Build output is saved in the runtime stage's `build.log`.
`mode_choice_native_source_path` optionally supplies an existing checkout at
that revision; the stage copies it before building. `mode_choice_native_cxx`
defaults to `g++`. Compilation avoids CPU-specific instruction flags so the
cached binary can be reused across machines with the same base architecture.

Network ordering and endpoint preprocessing do not depend on assignment
iteration limits, smoothing or BPR parameters. Those options invalidate the
assignment, while retaining the reusable upstream preparations.

## Network and endpoints

The graph retains directed parallel links and original MATSim link identities.
Car and truck access masks remain distinct; truck travel times also respect
`mode_choice_native_truck_max_speed` (default 80 km/h). Immediate next-link turn
restrictions are enabled by default; set
`mode_choice_native_turn_restrictions: false` to recover node-based routing.
Longer prohibited sequences are counted
and left unsupported; they are never shortened into stronger immediate bans.
When population route reuse is enabled, endpoints come from the same
shared assigned facilities and commercial endpoints restored in the simulation. Otherwise,
coordinates are matched to the nearest permitted link segment; equal-distance
ties resolve by original arc index. Detailed geometry is not used for snapping.

Departure-link traversal is excluded from time, distance and vehicle passages;
the destination link is included. A same-link trip has zero traversals. Exported
link sequences include both endpoints, matching the existing reusable-route
format and network-calibration parser. Invalid explicit endpoints are not
silently snapped elsewhere.

### Immediate turn topology

The network stage extracts MATSim `disallowedNextLinks` by mode into packed
physical-arc pairs. C++ combines their mode masks and builds a reusable CCH
topology whose states are directed physical links and whose arcs are legal next
links. Car-passenger probes follow car rules; truck bans remain separate.
Traversing a transition pays the destination link's generalized cost, including
time, distance, hierarchy/city preferences, toll and border penalties. Starting
and ending at link states enforces the first and final turns too.

Physical link indices, times, capacities, contributions and exported IDs retain
their existing order. CCH path transitions map back to destination physical
links before any flow or count accumulation; capacities and passage counts are
not duplicated over movements. Same-link trips retain zero traversals.

Only topology preprocessing reads restrictions. Each metric update computes
physical link costs once and gathers them into legal transition weights in C++.
The topology is shared by hours and vehicle classes, with mode-specific masks.
The stage writes `turn_restrictions.json`, `routing_topology.json`, numeric
restriction/transition files and `preparation.log`. Restriction metadata reports
ignored longer sequences and pairs referencing unavailable mode links. Invalid
JSON, malformed immediate sequences or disconnected existing links fail early.

Changes to topology require rebuilding network routing and cached path pools.
Legacy caches without turn arrays remain readable as node-based graphs; their
existing routes do not gain turn restrictions without rebuilding.

### Reproducible timing comparison

`scripts/benchmark_native_turns.py` compares both topologies on the exact
physical graph and demand pinned by a completed routing-calibration run:

```sh
python -m scripts.benchmark_native_turns \
  --inputs /path/to/run/inputs.json \
  --result /path/to/run/working/mode_choice.run__replay.cache \
  --output /path/to/fresh/benchmark \
  --threads 48 --repeats 3
```

Run inside an allocation. The benchmark copies source graph files, compiles
both adapters against the pinned RoutingKit build and times topology ordering
separately. Frozen free-flow and congested comparisons share all demand, hourly
times and fitted preferences. They include full path retrieval and metric
customization, but exclude the separately timed audit of every physical path.
The production two-pass congestion refresh is timed separately using original
initial demand weights and distance preferences in both variants. It includes
BPR and route packing; it is not a frozen-time query comparison.

Outputs are numeric CSVs, preparation/query logs and `summary.json`. The summary
records repeated timings, reachable trips, illegal transitions, checksums,
construction times, parameters and source fingerprints. Source caches remain
read-only. The benchmark does not rebuild the population or recalibrate ASCs.

The national check on 2026-12-03 used 48 threads on an AMD EPYC 9654 allocation,
8,719,063 requests and three repetitions. Median times were:

| Operation | No turn restrictions | Immediate turn restrictions |
|---|---:|---:|
| Frozen free-flow routing, including full paths | 5.75 s | 12.39 s |
| Frozen congested routing, including full paths | 5.75 s | 12.46 s |
| Production congestion refresh, including both routing passes and packing | 16.30 s | 29.56 s |
| One-time topology preparation/ordering | 23.77 s | 45.97 s |

Restriction extraction took another 6.26 seconds once. Shared network reading,
CCH construction, path audits and route/state serialization are separate from
the frozen-query timings. Full paths are retrieved in the routing timings;
giant CSV/JSON exports are not generated by this benchmark.

All requests remained routable, with zero immediate forbidden transitions in
restricted paths. The unrestricted case had violations on 50.71% of requests;
13.07% had at least one forbidden movement strictly inside the path, excluding
the first and final movements. These request counts include zero-flow passenger
probes and do not describe the fraction of selected car traffic. An independent
four-thread audit reproduced the 48-thread path checksum exactly.

The retained physical path/state buffers during production refresh increased
from 3.84 to 4.13 GiB; these figures exclude the graph/CCH and Python runtime.
The complete benchmark job peaked at approximately 8.48 GiB RSS. These timings
measure this pinned graph, demand and cost specification, rather than promising
the same ratio for every scenario.

Routing minimizes travel time plus the existing calibrated
`routingDistanceUtility * length / 10`, monetary tolls converted using the
config's `eqasim:networkCalibration.tollsValueOfTime` (fallback 15 currency/hour), and the existing
180-second border-crossing penalty. Monetary toll sensitivity is the population
average; per-vehicle random toll sensitivity remains specific to Java routing.
Metrics use integer milliseconds, while reported times remain floating point.
Unrepresentable metric costs are treated as infinite.

## Demand and sample scaling

Selectable drivers receive their residence-canton weight:

```
all eligible canton trips * target driver share / car-available canton trips
```

People without car availability remain in the canton totals. Their car-passenger
alternatives are zero-flow probes, routed once after assignment. Freight, LCV
and fixed-mode background traffic are included with their exported fleet PCUs.
Passengers do not add vehicles. Canton weighting is shared with Java MARouter.

For each link and departure hour, C++ accumulates `weight * PCU`. It scales
the full network's hourly capacity by `input_downsampling` once. Flows are not
also expanded by the inverse sample fraction. MATSim capacity-period units are
converted to hourly total-link capacities; lanes are not multiplied a second time.
Background inputs retain the same scenario sampling convention as the rest of
the prepared population.

## Native assignment loop

Each departure hour is an independent static assignment. A trip uses that hour's
metric for its entire itinerary; the model does not propagate queues or change
the metric when the trip crosses into a subsequent hour. Hours are processed
sequentially, with `threads` parallel queries inside an hour. The topology is
shared, one query object is reused per worker, and only the current hour's paths
and flow/time arrays are retained in memory.

1. Route positive-weight demand under free-flow costs.
2. Calculate `BPR = free_time * (1 + alpha * (flow / sampled_capacity)^beta)`.
3. Update `time = old_time + smoothing * (BPR - old_time)`.
4. On update `k`, independently select each contributing trip with probability
   `1 / (k + 1)`: 50%, 33.3%, 25%, 20%, and so on.
5. Route selected trips against the frozen current costs, subtract their previous
   path contributions and add their new contributions. Unselected paths remain.
6. Repeat the BPR, smoothing and convergence checks.

Routing, sampling, flow changes, VDF evaluation, smoothing, convergence checks
and final path travel-time calculation all execute in C++. Parallel path queries
are followed by ordered native flow updates. This avoids floating-point atomics
and full dense flow arrays per worker. Random selections derive from stable trip
IDs, the configured seed and iteration, independently of worker scheduling.

The partial updates are a practical randomized MSA-style approximation. They do
not establish a formal equilibrium guarantee for finite weighted trips.

## Convergence and logs

The following conditions must pass on two successive updates:

- PCU-weighted route-cost gap at or below the configured tolerance;
- flow-weighted relative travel-time change at or below its tolerance;
- relative difference between smoothed times and current BPR times at or below
  that tolerance, including unused links whose old congestion is still decaying.

A fixed seeded monitoring sample supplies routine gap checks. Before declaring
convergence, C++ checks shortest costs for all reachable positive-weight trips.
The last allowed iteration also receives a full check. Reaching the iteration
limit is reported explicitly. Failed routes are logged and excluded from the
gap, rather than being counted as successful zero-cost routes.

Final times are recomputed for every retained path under the final smoothed
network. There is no last wholesale shortest-path replacement, which would
change the assigned flows again. Passenger probes are routed on that same final
network without loading any demand.

Each hour/iteration logs requested rerouting percentage, actual routed count,
routing/VDF/check/total seconds, gap, time change, BPR residual and convergence.
The stage retains `assignment.log` and machine-readable `iterations.csv`.
`link_states.csv` records positive-flow links with hour, arc index, PCU flow,
smoothed time and raw BPR time. Zero-flow links are omitted from this diagnostic;
their internal times can still be decaying during assignment.

| Option | Default |
|---|---:|
| `mode_choice_native_max_iterations` | 20 updates after initial routing |
| `mode_choice_native_gap_tolerance` | 0.01 |
| `mode_choice_native_time_tolerance` | 0.01 |
| `mode_choice_native_smoothing` | 0.5 |
| `mode_choice_native_bpr_alpha` | 0.15 |
| `mode_choice_native_bpr_beta` | 4.0 |
| `mode_choice_native_monitor_fraction` | 0.05 |

These defaults and validation live in `mode_choice/routing/native/settings.py`.

## Downstream contracts and calibration

The native route CSV uses the existing reusable-route JSON format. The car stage
publishes it using an immutable hard link when the cache filesystem permits,
otherwise a copy. Network ASC calibration, population route reuse and SUMO road
path reuse consume the same artifact. Missing routes receive the existing high
time sentinel in mode-choice variables. Driving costs use `dmc.cost.car` through
the shared cost helper and remain in a separate cost artifact.

Assignment runs before mode choice. Global, cantonal and network ASC calibration
reuse these prepared paths and variables; they do not reroute within each ASC
evaluation. Route convergence and traffic-count fit are different diagnostics.

## Validation

Local regressions cover weighted flow conservation, sample/capacity scaling,
travel-time smoothing, final path times, missing routes, truck restrictions,
same-link trips, passenger probes and exact reproducibility across thread counts.

On 2026-12-01 the production native adapter also processed 100,000 seeded real
car requests on the cached national graph (796,622 nodes; 1,563,164 arcs), using
six CPUs. The assignment subprocess took 49.6 seconds including hourly metric
updates, convergence checks and complete JSON/CSV exports. It returned no missing
routes; 1,000 randomly selected exported paths passed continuity, distance and
final-time checks. All 24 departure-hour samples converged, generally after two
updates. This sparse request sample is not a full national-demand convergence
test. The smoke-test graph reused the benchmark's attribute-free cache; the
production network stage reads toll and border attributes.

### Persistent calibration routing

Network calibration can keep CCH topology, hourly times and packed numeric paths
in a persistent C++ engine, eliminating intermediate route text exports. See
[congestion feedback](../network_rerouting.md) for memory/storage options,
benchmarks and final-export contracts. The runtime builds `road_assignment.so`
alongside the unchanged executable return value.
