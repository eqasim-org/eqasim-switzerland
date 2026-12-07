# Loaded network and regional scenarios

`sumo.macro_scenario` loads the full scenario before cutting it. The
default method is native `marouter` **incremental macroscopic assignment**.
Demand is loaded in increments and route choice responds to flow-dependent
edge costs. A seeded, balanced integer realization retains its assigned route
distribution. Connected endpoint mapping feeds `marouter` directly, without a
separate `duarouter` pass before or after assignment. Assigned routes are checked
for vehicle permissions and turn connectivity. The cutter uses those paths and estimated entry
times, then the regional stage runs microscopic or mesoscopic traffic.

Set `sumo_loading_method: SUE` for native stochastic assignment, or explicitly
select `dua` for iterative routing and traffic simulation via `duaIterate.py`.
DUA starts from network speeds and updates routes with measured simulated
costs; MSA progressively reduces route-changing probability. Only that opt-in
method represents full-network queues and junction interactions during loading.

`sumo_modes` is shared by population plans, commercial trips, vehicle demand,
loading and connectivity checks. Its default is `[car, truck]`; **truck includes
LCV** (`vClass="delivery"`). Select `[car]` for private drivers, `[lcv]` for only
light commercials, or `[car, truck, lcv]` explicitly. The population tables retain
their source records; exports omit unselected movements. Person plans split at
omitted legs instead of connecting activities across missing travel. Passenger
trips do not create additional cars. `sumo_modes: null` retains the previous
all-mode export/query behavior; it does not create a transit fleet.

Demand preparation defaults to `exlude_external_population_in_sumo: true` and
`clip_trips_to_border_in_sumo: true`. The latter validates/reuses saved mode-choice road paths before
loading and cuts their actual crossings, with estimated border-entry times. See [Swiss-border demand clipping](../population/README.md#road-route-reuse-and-swiss-border-demand-clipping).
The routed regional cutter below still follows assigned roads and loaded times.

## Stages

| Stage | Result |
| --- | --- |
| `sumo.macro_scenario.demand` | Selected individual vehicle loading trips and optional car-network queries |
| `sumo.macro_scenario.connected_network` | Cached Arrow road geometry and per-class origin/destination reachability on the full assignment network |
| `sumo.macro_scenario` | Full network, structured `routes.arrow` with edge exit times, edge weights, `trip_metrics.arrow` and `loading_report.json` |
| `sumo.micro_scenario.region` | Polygon union in the network CRS and local offset, preserving holes |
| `sumo.macro_scenario.assignment_network` | Original network, or optional buffered network with whole boundary links |
| `sumo.micro_scenario.network` | Whole links intersecting the region, permitted turns and `edge_mapping.json` |
| `sumo.micro_scenario.routes` | Native IPC batches containing every inside visit |
| `sumo.micro_scenario.demand` | Sorted regional XML for every inside visit with adjusted departure and endpoint positions, plus `cut_report.json` |
| `sumo.micro_scenario` | Read-only regional network/route paths, reports and local `microscopic.sumocfg`; portable copies belong to `sumo.output` |
| `sumo.simulation.run_microscopic` | Microscopic execution of the cut scenario, with outputs in its own cache |
| `sumo.simulation.run_mesoscopic` | Mesoscopic execution of the cut scenario, with outputs in its own cache |
| `sumo.run` | Selects one regional run stage using `sumo_simulation_model` |

Loading uses the original network, or the optional buffered assignment network.
Links are no longer split at the final simulation boundary before loading.
Both SUMO network cuts retain complete links whose directed geometry intersects
the polygon. Their original identifiers and endpoints survive. This includes a
long or curved link crossing the region with both nodes outside; no artificial
boundary nodes are added. The simulated footprint therefore extends beyond the
polygon along these boundary links.

Native `netconvert` exports and rebuilds plain definitions, preserving lane
access, permitted turns and retained signal programs. Vectorized Shapely/GEOS
predicates select edges, and igraph computes components. Whole-edge mappings
feed the existing parallel C++ route cutter. The old `split_network` stage is
kept as a compatibility alias for `assignment_network`; the current workflow
does not depend on it.

## Reachable trip endpoints

Before assignment, `sumo.macro_scenario.connected_network` indexes the exact full
assignment network, without regional boundary splits. Its `routing_edges.arrow`
contains road shapes and separate origin/destination masks for each simulated
vehicle class. The graph uses permitted lane-to-lane turns, rather than only
geometric proximity or shared junctions. A transition must permit the vehicle
class on both lanes **and on the connection itself** (`allow`/`disallow`).
A delivery-only turn between two otherwise car-accessible roads is not a car
connection. The same checks apply to route validation and regional component
filtering.

Origins must be able to reach the main strongly connected road core;
destinations must be reachable from it. One-way entry and exit branches remain
eligible for their respective roles. Small acyclic networks use their main
weak component and incoming/outgoing degree checks instead. No network edges
are deleted by this index.

Loading maps geographic endpoints onto eligible edges. Explicit endpoints are
preserved when eligible; otherwise they are rematched, retaining their travel
direction. Search expands from 500 m in 500 m steps.
`sumo_mapmatch_distance: null` (default) imposes no distance cutoff; a positive
value explicitly restores a maximum distance.
Swiss-border clipping also constrains replacement positions to the Swiss side.
This prevents a nearby road with no incoming turns from becoming an unreachable
destination. Trips, departures, vehicle types and source metadata are preserved.
`endpoint_mapping.json` records counts, expanded endpoints, maximum search
radius, maximum mapping distance and examples
of repaired edges; the loading report includes the same summary. An endpoint
with no suitable road anywhere on the supplied network fails explicitly; demand is never silently dropped.
Mapped trips feed native `marouter` directly. Its assigned routes are validated
for vehicle permissions and turn connectivity without an additional route search.

## Cutting behavior

Set `sumo_region_geometry` to a polygon file readable by GeoPandas/GDAL, such as
SHP, GPKG or GeoJSON. `sumo_region_layer` selects a layer where necessary.
The file's CRS is transformed using the network's projection and `netOffset`.
For an unlabelled geometry, set `sumo_region_crs`; for a nongeographic test or
plain network without projection metadata, set `sumo_network_crs` to its
unshifted coordinate CRS. Polygon parts are unioned and holes retained.

The cutter follows each loaded route and retains contiguous sequences of selected whole links:

- A crossing trip is included even when both endpoints lie outside the region.
- A trip using no retained links is omitted.
- A trip leaving and re-entering becomes separate vehicles, with suffixes
  `__cut_0`, `__cut_1`, etc. No route connects across the outside gap.
- Original person/trip metadata survives. `sumo_parent_vehicle_id` and
  `sumo_cut_visit` identify the source and visit; departure and arrival positions
  follow the retained portion of the route. Newly cut entries start at position
  zero on the first retained link, and exits end at the end of the last link.
  Original activity endpoints within retained links keep their existing positions.
- Crossing vehicles enter on the best route-compatible lane at maximum allowed
  speed, following SUMO's route-cutting defaults; their actual entry speed
  and lane are not inferred from an edge travel time.
- Departures are sorted by the loaded entry clock. Edge exit times describe
  the full-network loading; running the regional scenario recomputes its traffic.

Selection follows each directed edge's reference shape, retaining it whole
when it touches or crosses the polygon. No link/polygon crossing coordinates
are calculated for regional endpoints. Connectivity means the weak
graph of **permitted road turns**: one-way entry/exit boundaries prevent demanding
strong connectivity. By default `sumo_cutter_components: largest` retains the
largest such component and reports discarded edges. `error` fails on disconnected
geometry; `all` explicitly retains every component. Routes never bridge a removed
component or a forbidden turn. `sumo_cutter_min_edge_length` defaults to 0.01 m.

By default, native realization and regional cutting exchange structured IPC,
not national route XML. The cutter scans integer edge arrays in C++, processes
retained routes in parallel batches, and preserves metadata and entry clocks.
Only the regional export writes route XML, in buffered gzip blocks. See
[batch and I/O controls](../performance.md#batch-and-io-controls).

The trip report counts omitted trips, repeated visits and visits requiring
within-edge time interpolation. The standard whole-link workflow
has no such interpolation: entry time is the preceding edge's loaded exit time
and exit time is the last retained edge's loaded exit time. The low-level cutter
still supports fractional mappings and labels their interpolated times explicitly.

## Loading settings and interpretation

| Option | Default | Meaning |
| --- | --- | --- |
| `sumo_loading_method` | `incremental` | Native macro `incremental` or `SUE`; simulation-based `dua` is opt-in |
| `sumo_loading_mesoscopic` | `true` | For `dua` only: mesoscopic loading; false uses microscopic loading |
| `sumo_loading_route_choice` | `msa` | `msa`, `gawron` or `logit`, for DUA |
| `sumo_assignment_routing_algorithm` | `CCH` | Default native path-search algorithm |
| `sumo_assignment_iterations` | `20` | Maximum DUA iterations or native macro increments/iterations |
| `sumo_assignment_interval` | `3600` s | Aggregation of loaded edge costs |
| `sumo_assignment_scale` | `1` | Demand expansion; use 10 only for representative 10% demand |
| `sumo_loading_convergence_window` | `5` | DUA mean travel-time observation window |
| `sumo_loading_convergence_tolerance` | `0.01` | Relative standard deviation threshold; zero disables early stopping |
| `sumo_loading_require_convergence` | `false` | Fail when DUA misses this stability threshold |
| `sumo_begin` / `sumo_end` | `0` / `null` | Automatic departure coverage for macro assignment; simulations finish all vehicles; a positive end sets a strict cutoff |

With `sumo_end: null`, macroscopic assignment computes an exclusive end at the
next aggregation boundary after the last selected departure. For example, a
last departure at 129510 s and hourly aggregation give an assignment end of
129600 s. This window covers departure-based edge costs; regional simulations
and DUA omit the end time and run until all vehicles have finished. Explicit
windows must cover all departures and are checked before native routing begins.

For DUA, the convergence report includes iteration means, relative standard deviation
and `equilibrium_guaranteed: false`. Stable mean travel time alone does not prove
user equilibrium or route-level convergence. Assess iteration and aggregation
sensitivity before interpreting an assignment as settled. Undeparted or
unfinished DUA vehicles cause an error; extend the horizon or inspect deadlocks.
Teleportation is disabled.

Both macro and DUA expansion export native scale clones; their
`sumo_original_trip_id` identifies the original trip. The expansion factor must
be at least one to retain every original trip. Macroscopic route shares use
largest-remainder rounding and a configured-seed shuffle of vehicle identities;
each assigned route count differs from its fractional target by less than one
vehicle per distribution and departure slice. No new paths are calculated.
Both macro methods use the original or optionally buffered network, with intact
boundary links. Boundary times
are **estimates** accumulated from loaded edge costs in each trip's departure
slice, with partial endpoint positions accounted for. They do not model queue
propagation between slices or demonstrate user equilibrium. The realization
report records this approximation. See [macroscopic cost assumptions](../config/README.md).

The private `sumo.native.marouter` build uses each demand cell's actual vehicle
class and supports CCH. Cars, trucks and LCV share congestion while retaining
access and turn restrictions. Exported routes are validated for those permissions;
there is no preliminary or subsequent duarouter pass in the default workflow.

`trip_metrics.arrow` contains source IDs, original travel-time references,
loaded travel time and distance. DUA time measures actual departure to arrival;
its distance uses native simulated route length where available. Macroscopic
and regional cut distances sum travelled normal-edge lengths, with endpoint
position corrections; junction-internal connector lengths are excluded there.
Requested departure is retained in the route parameter `sumo_requested_depart`.
Source travel times are references, not imposed costs. Regional simulation
reproduces the extracted paths and entry demand, but cannot preserve outside
queues or downstream congestion beyond its boundary. Choose a sufficiently
large region when those effects matter.

## Running

Use the existing synthesis cache and working settings:

```bash
uv run -m synpp config_dib_10.yml --run sumo.macro_scenario \
    --config sumo_assignment_scale 1

uv run -m synpp config_dib_10.yml --run sumo.micro_scenario \
    --config sumo_assignment_scale 1 \
    --config sumo_region_geometry /path/to/zurich_region.gpkg
```

These commands can execute uncached synthesis and a full-network assignment.
The final region can be cut from an existing assignment without splitting its
network first. Enable buffered assignment before loading to restrict the macro
model around that region.
The local ignored `config_sumo_load.yml` selects the loading stage using the
current 10% synthesis configuration. The portable
[cut.example.yml](cut.example.yml) demonstrates existing network/trip inputs.
Use the returned bundle config with the isolated runtime's `sumo.run` helper.
Both regional presets enable GPS rerouting (`sumo_rerouting_probability: 1`)
every 60 seconds and gridlock recovery (`sumo_time_to_teleport: 600`). Set
rerouting probability to 0 to preserve extracted paths, or teleport time to -1
to disable teleporting. Review teleport warnings when interpreting travel times.

## Run the cut scenario

Set `sumo_simulation_model` to `microscopic` (default) or `mesoscopic` and run
`sumo.run`. Both choices consume `sumo.micro_scenario` and generate a fresh local
config using the corresponding shared preset. The microscopic preset uses
`sumo_micro_*` settings; the mesoscopic preset uses `sumo_meso_*` settings.
`sumo_loading_mesoscopic` controls only explicitly selected full-network DUA
loading; it has no effect on the default macroscopic assignment.

```bash
uv run -m synpp config_sumo_load.yml --run sumo.run \
    --config sumo_region_geometry /path/to/zurich_region.gpkg \
    --config sumo_simulation_model microscopic

uv run -m synpp config_sumo_load.yml --run sumo.run \
    --config sumo_region_geometry /path/to/zurich_region.gpkg \
    --config sumo_simulation_model mesoscopic
```

Alternatively select `--run sumo.simulation.run_microscopic` or
`--run sumo.simulation.run_mesoscopic` directly. Those fixed stages use the named
model regardless of `sumo_simulation_model`. The portable
[run.example.yml](run.example.yml) shows the dispatcher with existing inputs.
These targets can build missing upstream demand, loading and cutter caches.

Each fixed stage returns `model`, `config`, `network`, `input_routes`, input
`count`, and output paths `tripinfo`, `edge_data`, `summary` and `routes`.
`simulation_report.json` records those paths. `count` describes the input demand;
inspect tripinfo for completed, unfinished and undeparted vehicles, especially
when an explicit `sumo_end` is set.
The shared additional statistics file and all standard simulation outputs are
written in the run stage cache. The cached cutter network and routes are read
without modification; switching models keeps separate execution caches.

The final run stages do not apply `sumo_assignment_scale` again. They simulate
the vehicles already present in the cut routes, including scale clones from
either loading method. No new sampling or expansion is applied by these stages.

The older `sumo.simulation.run` remains the runner for separately generated
`sumo.config.microscopic` / `sumo.config.mesoscopic` configs and explicit inputs;
use `sumo.run` for the complete cutter-to-simulation workflow.

Reusable scenario readers/writers live in `sumo.functions.scenario.tools`,
`sumo.functions.scenario.network.tools` and `sumo.functions.scenario.population.writer`.
Spatial and temporal cutting helpers live in `sumo.functions.cutter.tools`. Upstream
network, demand and loading caches are never edited.

References: [SUMO dynamic user assignment](https://sumo.dlr.de/docs/Demand/Dynamic_User_Assignment.html),
[assignment tools](https://sumo.dlr.de/docs/Tools/Assign.html),
[route-cutting tools](https://sumo.dlr.de/docs/Tools/Routes.html),
[plain network definitions](https://sumo.dlr.de/docs/Networks/PlainXML.html).
