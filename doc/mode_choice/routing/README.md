# Routing organization

```text
mode_choice/routing/
  java/       server/client, requests, config, preparation, routing,
              PT components/pricing, population exports and SUMO bridges
  python/     Pandana routing, hourly linkstats, walk/bike factors, simple PT prices
  flash/      FLASH-TB build, timetable, native queries, PT adapter and benchmarks
  osm/        Swiss network, active OSM graph builds and benchmarks
  options.py  shared routing/pricing configuration and validation
  results.py  missing/invalid route handling
```

The Synpp stages in `mode_choice.routing_variables` are the public entry points.
They return trip IDs plus routing variables. PT pricing is selected independently:

```yaml
mode_choice_pt_routing_backend: flash  # java (default) or flash
# Omit pricing: java for Java routing, python for FLASH routing.
mode_choice_pt_price_backend: python  # explicit override: java or python
```

Java routing with Java pricing asks for both in one request. Python pricing always
uses `dmc.cost.pt.estimate_simple_cost`, whichever router produced the distance.
FLASH with Java pricing calls the server's `/cost` endpoint; raw PT inputs require
Java to compute its own itinerary internally. This can differ from the FLASH path.

Fare artifacts keep the existing `routing_variables.pt/cost.parquet` contract.
Routing implementations do not duplicate the Python fare model.
[FLASH documentation and benchmarks](flash/README.md) describe the experimental limits.


## Active OSM routing

Both `mode_choice_walk_routing_backend` and `mode_choice_bike_routing_backend`
default to `precomputed`, reading `synthesis.prepared.modes_variables` without
routing again or multiplying distances by another detour factor. The shared
`active_mode_variables.parquet` is keyed by person and plan-trip position.
`mode_choice.routing_variables.precomputed` aligns both modes once; downstream
mode stages project the columns they need from its cached Parquet. A `precomputed`
MATSim strategy also requires these shared tables. For other MATSim strategies,
choose `osrm`, `valhalla` or `graphhopper` explicitly through the mode-choice
backend options. Each returns trip-keyed kilometres and
minutes. The routers query each directed origin–destination pair once per mode,
snap each endpoint within 150 m and return nulls when the trip cannot be routed.
The returned values cover the path between the snapped endpoints.

All three engines use `latest_osm_for_correction` when the file exists. Otherwise, the
network stage selects the Swiss extract from `osm_file`. Paths relative to the
configuration resolve under `data_path/osm`. OSRM builds a separate multi-level
graph for each requested mode with the standard `foot.lua` and `bicycle.lua`.
Valhalla shares one graph across both modes.

Add the Python bindings to the `uv` run for the selected engines. The versions
below are the ones used for the benchmark. OSRM also needs `osrm-extract`,
`osrm-partition`, `osrm-customize` and the Lua profiles from the same release. Set
`active_osrm_bin_dir` if the tools are outside PATH. Set
`active_osrm_profiles_dir` if the profiles directory is outside the binary directory.

```bash
uv run --with osrm-bindings==26.10.0 --with pyvalhalla==3.9.3 -m synpp your_config.yml
```

The shared elevation stage downloads Skadi terrain tiles for the Swiss extract. For offline builds, point
`active_valhalla_skadi_dir` at a pre-downloaded directory arranged as
`N46/N46E006.hgt.gz` or `N46/N46E006.hgt`. The elevation stage reads
`data_path/osm/elevations.csv` when present and transforms the LV95
(`EPSG:2056`) samples to WGS84. It blends local height corrections into the base
terrain and writes HGT tiles in the cache. Use `active_valhalla_elevation_csv`
to point to a different CSV with `x`, `y` and `z` in the same coordinate system.
The terrain grid provides height coverage between samples.


### GraphHopper CH

```yaml
mode_choice_walk_routing_backend: graphhopper
mode_choice_bike_routing_backend: graphhopper
```

GraphHopper 11.1 imports one Swiss graph and prepares a contraction hierarchy
for each of its stock `foot` and `bike` profiles in 2D. A single local JVM per
mode reads all unique directed pairs in binary batches and returns just their
distances and times. The JVM reuses the loaded graph across batches and routes
each batch in parallel. `threads` sets the worker count and
`mode_choice_routing_batch_size` sets the batch size.

Set `active_graphhopper_elevation: true` to prepare 3D CH profiles, which use
GraphHopper's slope models for both modes. By default the dedicated
[`synthesis.prepared.modes_variables`](../../synthesis/prepared/README.md#walking-and-cycling-travel-variables)
stage requests the 3D graph and routes both modes in one JVM.

The graph stage uses the configured Java runtime and downloads a checksum-pinned
GraphHopper JAR. Set `active_graphhopper_jar` to a local GraphHopper 11.1 web JAR
for an offline build. You can set `active_graphhopper_memory` to override the
default JVM maximum heap of `12G`. Run with `uv run -m synpp your_config.yml` when
GraphHopper is the only OSM routing backend selected.

### Compare OSRM and Valhalla

Use a separate Synpp configuration with `mode_choice.routing.osm.benchmark`
as the sole stage in `run`. Carry over the OSM and data path options from your
scenario. Under `config`, set `active_routing_benchmark_trips` to an existing
MATSim `output_trips.csv` file (plain or compressed) and include `threads` and `random_seed`. The benchmark
samples 500 walk and 500 bike trips by main mode
(`active_routing_benchmark_trips_per_mode`). Trips must have both a recorded
MATSim distance and a straight-line distance under 4 km, with both endpoints
inside Switzerland. Results also report how many new routes are under 4 km. The benchmark writes paired `routes.csv` and `summary.json` in its cache,
including route coverage, paired differences, graph build time, router startup
time and batch runtime.
