# SUMO scenario

SUMO consumes the final `synthesis.prepared` population and facilities. The
national network is built from one OSM extract or an existing SUMO network;
Swiss border clipping reuses the extended MATSim road paths from mode choice.

The main flow is `synthesis.prepared → sumo.macro_scenario →
sumo.micro_scenario → sumo.run → sumo.output`. The national scenario uses
marouter with **CCH by default**, then the regional scenario cuts assigned paths
for either mesoscopic or microscopic simulation. Each task has a separate cache.
The default native path keeps national routes in Arrow IPC and writes route XML
after regional cutting, using bounded batches and buffered I/O.

For faster regional preparation,
[buffered assignment](config/README.md#optional-buffered-assignment) uses saved
mode-choice itineraries to clip demand and the assignment network to the final
region plus a configurable buffer (10 km by default). Buffered assignment is
enabled by default and requires `sumo_region_geometry`. Set `sumo_assignment_regional: false`
for national assignment.

For a regional run, the execution order is:

1. Read `sumo_region_geometry` and apply `sumo_assignment_buffer` for MAROUTER.
   An explicit assignment polygon can replace that buffer for a supplied network
   with a fixed footprint.
2. Select original demand using cached mode-choice itineraries, expand the
   selected sample, and prepare the assignment network.
3. If `use_mode_choice_calibrated_routing_parameters` is true, apply the fitted
   speed factors, routing penalties and road-class assignment capacities to that
   assignment network. Otherwise use its original parameters.
4. Map demand endpoints and run loaded MAROUTER assignment, then realize vehicle
   routes from the assigned path distributions.
5. Cut the assigned network and routes to the original simulation region,
   retaining through-trips and correcting regional departure times.
6. Optionally estimate signals, run the selected microscopic or mesoscopic model,
   and export its scenario, results and quality report.

The assignment buffer does not enlarge the final simulation region. Signal
estimation is independently configurable; disabling it retains the input
network's signal programs. A normal pipeline run validates each stage's cache;
the debug configurations used for individual experiments deliberately reuse
upstream caches without validation and are not required for this workflow.

Start with the [workflow and stage flowcharts](WORKFLOW.md) for the complete
SUMO structure, including network loading, regional cutting, simulation and
the standalone config/assignment branches. Other pipeline stages are grouped
as inputs in those diagrams.

Optional [signal-timing estimation and major-corridor coordination](signals.md)
can be applied to the regional routes before either simulation model. It is off
by default.

## Configuration defaults

The [`sumo.default` class](../../sumo/functions/defaults.py) lists the YAML keys,
their defaults, accepted values and units. The sections follow the workflow from
network inputs and demand through assignment, count fitting, signals, regional
simulation and resource limits. The stages read these same values.

To inspect a default without running Synpp, use Python from the repository root.

```python
import sumo

print(sumo.default.sumo_assignment_buffer)  # 10000 metres
print(sumo.default.sumo_assignment_iterations)  # 30
```

Override individual keys under `config` in the run YAML. For example, this selects
a 5 km assignment buffer and a mesoscopic regional simulation.

```yaml
config:
  sumo_assignment_buffer: 5000
  sumo_simulation_model: mesoscopic
```

The class lists fallback values. To read the effective value in a stage, use
`context.config("sumo_assignment_buffer")` after declaring it in `configure`.
Required pipeline inputs such as `threads`, `random_seed` and `input_downsampling`
still come from the run configuration. Regional runs require a polygon in
`sumo_region_geometry`. Mode-choice calibration and BPR settings retain their
upstream defaults.

When adding an option, document it immediately above its value in the class.
Register it only where the stage needs it, preserving any conditional dependencies.

```python
from sumo import default

def configure(context):
    context.config("sumo_assignment_buffer", default.sumo_assignment_buffer)
    context.config("sumo_modes", default.sumo_modes.copy())
```

## Stages and shared functions

Every Python module outside `sumo.functions` is a Synpp stage. The main stages
keep their existing names and separate caches:

```text
sumo/
├── macro_scenario/     national demand, assignment and route realization
├── micro_scenario/     regional network, routed visits and final demand
├── config/             standalone configuration stages
├── native/             cached native build stages
├── routing/            validation/reuse of saved mode-choice road paths
├── runtime/            isolated SUMO installation stage
├── simulation/         microscopic and mesoscopic execution stages
├── monitoring.py       simulation quality report stage
├── run.py              simulation model selection stage
├── output.py           portable scenario and report export stage
└── functions/          all reusable Python functions and native sources
    ├── scenario/       tables, selection, scaling, routes and XML writers
    ├── cutter/         boundary geometry and routed-visit clipping
    ├── macro_scenario/ stage-specific preparation helpers
    ├── micro_scenario/ stage-specific regional helpers
    ├── config/         shared config writers and presets
    ├── native/         build helpers, C++ sources and the marouter patch
    ├── routing/        extended-network path helpers
    ├── runtime/        tool execution and environment helpers
    ├── simulation/     assignment and execution helpers
    ├── tables.py       external-data conversion and IPC persistence
    └── output_tools.py portable export helpers
```

The optional `router/` stages retain the separate loaded-skims workflow.
Stages import `@monitored` from `scripts.monitoring` for `execute(context)`. See
[monitoring, quality reports and departure-route retention](monitoring.md).

## Install the runtime

From the repository root:

```bash
uv run -m synpp config.yml --run sumo.runtime.sumo \
    --working-directory cache_sumo
```

This installs the official `eclipse-sumo` applications and matching `sumo-data`
into a private virtual environment under the runtime stage's Synpp cache.
The default version is `1.28.0`; override it with `sumo_version`.
Neither `pyproject.toml`, `uv.lock`, nor the project environment is changed by
the installer. Installation needs access to PyPI; network and simulation stages
reuse the cached runtime dependency. Explicitly selecting `sumo.runtime.sumo`
again reinstalls it because Synpp reruns explicitly requested targets.
Load the cluster's `eth_proxy` module when needed,
as in `run.sh`. No administrator privileges or system installation is required.
These examples use the repository's ignored `cache_sumo/` directory. Omit
`--working-directory cache_sumo` to use the configuration's working directory.

SUMO is available through the helper below; it is not added to your shell's PATH.
The stage returns a dictionary with `home`, `python`, and `version`.

## Build the road network

```bash
uv run -m synpp config.yml --run sumo.scenario.network.road_network \
    --working-directory cache_sumo
```

The `--run` option selects this stage instead of the configuration's normal
MATSim output target. OSM conversion depends on `sumo.runtime.sumo`; returning
a prepared SUMO network has no runtime dependency.

By default, the source is `data_path/osm/<latest_osm_for_correction>`, whose
default is `switzerland-261004.osm.pbf`, the latest Swiss extract currently used
by this repository. This selects an existing local file; it does not download
new OSM releases or automatically choose files by modification time.
Set `sumo_network_file` to an absolute path, an existing path relative to the
repository root, or a filename under `data_path/osm`. The stage checks the
supplied path first, then looks under `data_path/osm` if it is not a file.
Existing direct paths do not require the `data_path/osm` directory to exist.
To select a different single extract:

```bash
uv run -m synpp config.yml --run sumo.scenario.network.road_network \
    --working-directory cache_sumo \
    --config sumo_network_file switzerland-latest-2026.osm.pbf
```

This single option accepts a prepared SUMO network, OSM XML (including gzip),
or OSM PBF. `detect_network_format()` in `sumo.functions.scenario.network.tools` reads at
most 64 KiB of the header and returns `sumo`, `osm` or `osm_pbf`. It recognizes
gzip by its magic bytes, XML by its root element (`<net>` or `<osm>`) after any
declaration/comments, and PBF by its first OSM header. Names and suffixes do not
override the contents. Unknown formats and headers exceeding that bound raise
a clear error; the detector never scans the whole network.

`sumo_osm_file` remains a compatibility fallback when `sumo_network_file` is
unset. If both are unset, `latest_osm_for_correction` selects the default OSM.

PBF input is streamed to compressed OSM XML in this stage's temporary directory,
then removed after conversion. XML and compressed XML inputs are read directly.
Source files and upstream caches remain untouched. The configured `random_seed`
is passed to `netconvert`. The default conversion options simplify geometry,
infer ramps and traffic lights, join junctions, and retain edges usable by
passenger cars, taxis, delivery vehicles, buses, trucks, motorcycles or mopeds.
They retain the largest connected component, remove isolated roads, import OSM
turn lanes and lane access, use EPSG:2056, and enable `--ignore-errors`.
Pedestrian-only and bicycle-only edges are omitted by this filter. Multimodal
demand may need a network with those edges included.

`sumo_netconvert_options` accepts a YAML list of strings replacing those defaults.
Input, output, seed, original OSM names and log paths are supplied by the stage.
Inspect `netconvert.log` in the stage cache when assessing conversion warnings.
Input path, size and modification time participate in cache validation.
As with other Synpp stages, an explicitly selected network target runs again;
downstream consumers reuse its valid cache.

The stage returns the absolute path to its cached `sumo_road_network.net.xml.gz`.
To reuse an already prepared SUMO `.net.xml` or `.net.xml.gz` file instead, set:

```yaml
sumo_network_file: /path/to/prepared.net.xml.gz
```

The road-network stage returns that file's absolute path directly, checks that
it exists, and tracks changes to it for cache validation. It does not copy or
modify the file, register the runtime dependency, or require OSM inputs and
conversion settings. Every network consumer depends on the road-network stage,
so an OSM input is converted before it reaches simulation, routing or cutting.
Source-change cache validation belongs to that stage for both input formats.

A downstream stage declares and loads it with:

```python
def configure(context):
    context.stage("sumo.macro_scenario.network")


def execute(context):

    # Load the cached SUMO network.

    return context.stage("sumo.macro_scenario.network")
```

## Run SUMO tools from another stage

```python
from sumo.functions.runtime import sumo


def configure(context):
    context.stage("sumo.runtime.sumo")


def execute(context):

    # Run a tool using the isolated runtime.

    return sumo.run(context, ["--version"], catch_output=True)
```

Use `sumo.run(context, ["-c", "scenario.sumocfg"])` to run a prepared simulation.
Set `binary="netconvert"` or another installed SUMO executable to select a tool.
The helper sets `SUMO_HOME` and PATH only for the child process, defaults to the
calling stage's cache directory, streams output, and raises on a nonzero exit.
It uses the wheel's bundled projection database through `PROJ_DATA` and
`PROJ_LIB` when those variables have not already been set. This is needed for
explicit CRS names such as `EPSG:2056`.
`catch_output=True` returns decoded stdout; otherwise it returns the exit code.
`cwd` can select another working directory.

## Population and demand

[Polars caches and native XML](native/README.md) describes the shared conversion
boundary, memory-mapped IPC tables, parallel sorting and compiled vehicle writer.

[Population and plan export](population/README.md) describes the person-plan
file, separate freight/commercial trips, shared tools, and XML writer.
[Simulation presets and loaded assignment](config/README.md) covers microscopic,
mesoscopic and macroscopic configs, execution stages, and congestion-aware
per-trip travel times and distances.
[Network loading and regional scenarios](cutter/README.md) describes default
macroscopic assignment, shared `sumo_modes`, polygon clipping, estimated
crossing-trip entry times and runnable regional bundles. Its default passes
`marouter`'s assigned paths directly to the cutter and preserves them in the
regional input; simulation-based full-network DUA is an explicit option.
Vehicle demand defaults to excluding the external population and clipping completed
road paths to Switzerland before assignment. See [route reuse and Swiss-border timing](population/README.md#road-route-reuse-and-swiss-border-demand-clipping).
`sumo.run` executes that cut scenario; `sumo_simulation_model` selects
`microscopic` (default) or `mesoscopic`. See the
[regional execution commands](cutter/README.md#run-the-cut-scenario).

References: [official installation instructions](https://sumo.dlr.de/docs/Downloads.php),
[OSM import and conversion options](https://sumo.dlr.de/docs/Networks/Import/OpenStreetMap.html).
