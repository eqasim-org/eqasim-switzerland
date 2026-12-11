# SUMO workflow

The main entry points are deliberately short:

```mermaid
flowchart LR
    INPUT[/"synthesis.prepared + road network"/] --> MACRO["sumo.macro_scenario\nNational loaded routes"]
    MACRO --> MICRO["sumo.micro_scenario\nRegional network and demand"]
    REGION[/"Region polygon"/] --> MICRO
    MICRO --> RUN["sumo.run\nMicro or mesoscopic simulation"]
    RUN --> QUALITY["sumo.monitoring\nSimulation quality report"]
    QUALITY --> OUT["sumo.output\nPortable output directory"]
    RUN --> OUT
```

`micro_scenario` means the regional, detailed scenario. Both microscopic and
mesoscopic simulations use it. External pipeline stages are inputs; their
internal dependencies are not expanded in these diagrams.

## Independently cached tasks

```mermaid
flowchart TB
    PREP[/"synthesis.prepared.population"/] --> POP["macro_scenario.population\nAdapt final plans to IPC"]
    POP --> VEH["macro_scenario.vehicles\nFreight and LCV XML"]
    POP --> TRIPS["macro_scenario.trips\nOriginal vehicle trips"]
    VEH --> TRIPS
    TRIPS --> SELECT["macro_scenario.selected\nOriginal Swiss endpoint selection"]
    SELECT --> AREA["macro_scenario.assignment_area\nOptional buffered itinerary cut"]
    SELECT --> APATH["routing.assignment_paths\nEnabled only for buffered assignment"]
    APATH --> AINDEX["macro_scenario.assignment_index\nNative numeric itinerary cache"]
    AINDEX --> AREA
    BUFFER["macro_scenario.assignment_region\nRegion + 10 km by default"] --> AREA
    AREA --> CLIP["macro_scenario.clipped\nSwiss cut, or reuse buffered cut"]
    PATHS["routing.paths\nValidate saved road paths"] --> CLIP
    SELECT --> PATHS
    JAVA[/"Mode-choice road router and saved paths"/] --> PATHS
    SWISS[/"Swiss boundary"/] --> SELECT
    SWISS --> CLIP
    CLIP --> SCALE["macro_scenario.scaled\nExpand to full demand"]
    FAC[/"synthesis.prepared.facilities"/] --> SCALE
    SCALE --> DEMAND["macro_scenario.demand\nSorted SUMO trip XML"]
    NETIN[/"OSM or prepared SUMO network"/] --> NET["macro_scenario.network"]
    ANET --> CALNET["macro_scenario.calibrated_network\nShared capacities, fitted speeds and route costs"]
    MCAL[/"Mode-choice calibration JSON, city centres and MATSim capacity rules"/] --> CALNET
    NET --> ANET["macro_scenario.assignment_network\nOptional buffered network"]
    BUFFER --> ANET
    GEO["micro_scenario.region\nProject region polygon"] --> CUTNET
    REGION[/"Region geometry"/] --> GEO
    CALNET --> CONNECT["macro_scenario.connected_network\nPer-class reachability index"]
    CONNECT --> MAP["macro_scenario.mapped\nMap endpoints"]
    DEMAND --> MAP
    MAP --> ASSIGN["macro_scenario.assignment\nmarouter: CCH, 30 increments"]
    ASSIGN --> INDEX["macro_scenario.indexed\nNative XML to IPC batches"]
    INDEX --> ALLOC["macro_scenario.allocation\nSeeded integer route shares"]
    ALLOC --> ROUTES["macro_scenario.routes\nNative validation, clocks and IPC metrics"]
    ROUTES --> MACRO["sumo.macro_scenario\nPublish national manifest"]
    MACRO --> CUTNET["micro_scenario.network\nRetain regional roads and turns"]
    MACRO --> CUTROUTES["micro_scenario.routes\nCut IPC batches in C++"]
    CUTNET --> CUTROUTES
    CUTROUTES --> EXPORT["micro_scenario.demand\nSort IPC; write regional XML"]
    EXPORT --> SIGNALS["micro_scenario.signals\nOptional Webster timing and corridor coordination"]
    CUTNET --> SIGNALS
    SIGNALS --> MICRO
    EXPORT --> MICRO["sumo.micro_scenario\nRegional manifest and convenience config"]
    CUTNET --> MICRO
    MICRO --> RUN["sumo.run"]
    RUN --> QUALITY["sumo.monitoring\nStream simulation diagnostics"]
    QUALITY --> OUTPUT["sumo.output"]
    RUN --> OUTPUT
```

Stage labels without the `sumo.` prefix belong to SUMO. The diagram omits
runtime/compiler dependencies and repeated input arrows. Without a region,
assignment uses the original network. Boundary links stay whole in both buffered
assignment and final regional networks. Explicit trip files replace the population
adapter; setting `clip_trips_to_border_in_sumo: false` skips Swiss clipping.

The prepared population already contains corrected plans and optional external,
cross-border, freight, LCV and airport demand. SUMO does not assemble those
sources again. Airport replacement plans are exported once. The independent
`exlude_external_population_in_sumo` switch still defaults to true; mode filtering
uses `sumo_modes: [car, truck]`, with truck including LCV.

Swiss clipping processes originals before expansion. Both endpoints inside:
keep; both outside: drop; one outside: use the routed border crossing. Regional
cutting instead follows the national assigned route, retaining through-trips
and separate visits after re-entry, with departures adjusted to loaded entry
times. Splitting regional crossings before assignment supplies explicit entry
edges while retaining the full national assignment network.

CCH accelerates path searches inside marouter; incremental assignment still
updates congestion costs over 30 increments. Realization uses seeded, balanced
integer allocation of marouter's route shares, with estimated edge exit clocks.
Native parsing is cached in `indexed`; `allocation` retains the established Python
random stream and writes compact selections. C++ realization stores integer edge
sequences and exit-time arrays in national IPC batches. The native cutter reads
those batches directly. XML is written after regional sorting, with ordered
parallel gzip compression. `sumo_native_routes: false` retains the Python/XML
reference path; explicit DUA loading also retains XML publication.
There is no second path search or national mesoscopic run in this default flow.
`sumo_loading_method: dua` explicitly selects simulation-based loading instead.

## Package tree

```text
sumo/
  macro_scenario/  national demand, network, assignment and realized routes
  micro_scenario/ regional geometry, network, route visits and scenario
  simulation/     run_microscopic, run_mesoscopic and execution helpers
  scenario/       shared tables, writers, metrics and demand helpers
  cutter/         shared spatial and route-cutting functions
  routing/        validation/reuse of saved mode-choice road paths for Swiss clipping
  native/         C++ XML writer, route clocks/cutting/filter, CCH marouter build
  config/         shared simulation/assignment configuration writers
  runtime/        private SUMO installation and executable launcher
  router/         optional standalone loaded-skims workflow
  tables.py       Polars conversion and IPC I/O
  run.py          choose microscopic or mesoscopic regional execution
  output.py       copy results into a portable export
```

Each expensive task has its own cache. For example, changing the regional writer
or route realization does not require rerunning assignment when its cache is
valid. Stage results contain paths and small manifests, not population DataFrames.
Upstream caches are read-only; portable copies are made by `sumo.output`.

## Running and migration

With a complete local configuration:

```bash
uv run -m synpp config_sumo.yml --run sumo.macro_scenario
uv run -m synpp config_sumo.yml --run sumo.micro_scenario
uv run -m synpp config_sumo.yml --run sumo.run
uv run -m synpp config_sumo.yml --run sumo.output
```

`sumo_simulation_model` selects `microscopic` (default) or `mesoscopic`.
`--run` requests a target and all missing dependencies. Do not request the
assignment stage explicitly when you only intend to reuse its valid cache.

The former `sumo.scenario.*` construction stages now live under
`sumo.macro_scenario`; `sumo.simulation.load_network` becomes
`sumo.macro_scenario`, and `sumo.cutter.scenario` becomes `sumo.micro_scenario`.
The three loading tasks are now `mapped`, `assignment`, and `routes` under
`macro_scenario`. Old regional `route_parts` and `trips` become
`micro_scenario.routes` and `micro_scenario.demand`.

Renamed stages and the prepared-source contract require new caches on the first
run. Keep Synpp `debug: false` to validate dependencies normally; old caches are
left untouched. No new national performance measurement is implied by the
small-fixture validation. See [performance](performance.md),
[population](population/README.md), [cutting](cutter/README.md) and
[configuration](config/README.md) for details.

All Python stage helpers and C++ sources live under `sumo.functions`; only stage
modules remain outside it. Every stage uses `@monitored` to request background
runtime and memory updates. See [monitoring and quality reports](monitoring.md).
