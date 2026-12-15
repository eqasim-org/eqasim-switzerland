# Shared MATSim configuration

`matsim.config.config` is the only stage that calls `RunGenerateConfig` and the
CMDP `RunAdaptConfig`. It returns the absolute path to an adapted config. It
depends on the Java runtime, configuration values and the car-routing utility
stage, so routing, calibration and population stages can reuse it without a
dependency cycle.

The shared config contains the prefix, sampling, seed, threads, freight
strategies, car cost model, bicycle routing, SBB transit settings and PT pricing
module. `eqasim.routingDistanceUtility` is set here from
`calibration.car_routing_vot.optimal_value`, so every consumer inherits it.
Its scenario input filenames and PT pricing filenames are relative;
the stage does not load population, network, schedule, pricing or fitted
calibration files.

Each consumer copies the config into its own directory before editing it:

| Consumer | Local changes |
| --- | --- |
| `matsim.simulation.prepare` | Local pricing paths, calibrated PT parameters, counts and travel-time targets, calibration regions, simulation and calibration settings |
| `matsim.config.pt` | Local network/schedule/vehicles/pricing files and PT parameters; remove population inputs and freight replanning |
| `mode_choice.routing.eqasim.config` | Copy the prepared PT config, resolve its transit/pricing paths and select fitted cost parameters |
| Cutter and output stages | Edit their existing cut or simulation-output config using shared tools; preserve fitted scenario settings |
| `matsim.simulation.run` with `simulation_inputs_path` | Copy the supplied config into the run cache, resolve its input paths against the source config, preserve sampling/fitted settings and override run output/iteration settings |

`matsim.config.pt` replaces both PT routing and PT pricing config generators.
PT calibration requests this same stage with `calibrate_pt_routing_params=False`
under the alias `pt_calibration_config`. This supplies initial parameters without
creating a cycle; other consumers use the configured or fitted parameters.

`matsim.config.config.adapt_for_routing` applies local PT pricing paths and routing
parameters. `adapt_for_simulation` also applies network calibration, mode-share
calibration, delays, DMC paths, iteration counts and output intervals using the
helpers in `matsim.config.tools`. Preparation applies simulation settings after
population routing and validation, keeping calibration inactive during those steps.

`matsim.simulation.prepare` returns the completed config path.
`matsim.simulation.run` selects the Java runner and its launch switches. With a
nonempty `simulation_inputs_path`, it skips the preparation dependency and uses
the supplied scenario instead. See [simulation stages](../simulation/README.md). The
waiting-to-enter-traffic option and VDF network-event generation remain Java
launch switches because the runners require them.
PT2MATSim converter and mapper templates are different config formats and remain
in their respective stages; they use the same shared XML helpers.

## Default PT routing preferences

With `calibrate_pt_routing_params: false` (the default), the parameter stage uses
the following fixed preferences:

| Parameter | Value |
| --- | ---: |
| Rail travel time, utility/hour | -1.00 |
| Bus travel time, utility/hour | -1.14784 |
| Other travel time, utility/hour | -1.21536 |
| Tram and subway travel time, utility/hour | -0.90333 |
| Waiting time, utility/hour | -1.29 |
| Walking time, utility/hour | -1.35 |
| Generic per-transfer utility | 0.00 |
| Rail/non-rail transfer penalty | 0.1216 |
| Rail/rail transfer penalty | 0.11352 |
| Other transfer penalty | 0.09696 |

These settings reduce the previous transfer penalties by 20%, bus travel-time
disutility by 15%, and tram/subway and other travel-time disutility by 10%.
Rail, waiting and walking coefficients retain their previous values. The shared
XML writer rounds the coefficients to three decimal places. These settings affect
PT route selection and are not new discrete mode-choice coefficients. Their
effect on route choice and passenger counts still requires simulation validation.
Setting `calibrate_pt_routing_params: true` continues to use the calibration
stage's estimated values instead. Both routing and prepared simulation configs
receive these parameters through the shared config helpers. Existing exported
configs are unchanged until rebuilt or explicitly updated.

## Compression of simulation files

`matsim.config.tools.resolve_output_file` resolves each requested file as `.gz`,
`.zst`, or uncompressed, in that order. Mixed-compression folders are supported;
no files are renamed or recompressed. `glob_output_files` deduplicates variants
of the same logical file; `find_simulation_output` also searches iteration
outputs when the final output is absent. The analysis package's former
`analysis.output_files` module forwards to these shared functions for compatibility.

The cutter resolves all parent simulation inputs and events before launching
Java, and resolves the generated regional network before filtering counts and
geometry. Export and external-input simulation stages preserve actual suffixes
when copying scenario files. `scenario_input_parameters` supplies relative input
paths matching those copied files, so exported configs remain portable with
gzip, Zstandard or mixed inputs. Simulation completion checks use the same
resolver.

The cutter also resolves the mode/cost parameter YAML and all eight PT-pricing
inputs to absolute local paths **before** Java starts. Its injector reads these
files during cutting, even though calibration is disabled. Files copied later
by `matsim.cutter.scenario` cannot satisfy this earlier initialization. The
source config stays unchanged; only the consuming cutter's local config is
rewritten. Missing supporting files fail before the large simulation/events
inputs are read. Scenario assembly still copies the supporting files into the
regional scenario and restores portable, relative paths for the regional run.

The cutter and regional non-VDF simulations always select QSim, overriding any
inherited DSim engine choice. `use_dsim` controls the parent simulation only;
the cutter and its downstream stages do not read this option. The regional
launcher explicitly passes `--use-dsim false` and selects `controller.mobsim=qsim`.

## Portable prepared scenarios

When `only_french_tolls` is enabled, `NetworkHandler` excludes toll candidates
whose full geometry intersects the Swiss boundary, including its 10 m buffer.
Detailed curves are used when available; otherwise link endpoints define the
shape. Existing toll attributes are removed from excluded links as well.
French OSM extract names alone do not establish that a link is outside
Switzerland, since these extracts overlap the border. This guard applies when
building the scenario network; existing simulation results are not rewritten.

Preparation uses `adapt_for_routing(..., local=True)` before population routing,
then `adapt_for_simulation(..., local=True)` once routing and validation finish.
The `local` option uses `tPricing/<filename>` for pricing and filenames beside the config for DMC inputs,
and the configured prefix for cantonal mode shares. Simulation settings copy
count targets, travel-time targets and special-region files into
`network_calibration_files/` once and reference them with relative paths.

Moving the whole prepared folder preserves these references. Optional beta
calibration also needs the pipeline cache: its `eqasimCachePath` is relative to
the prepared directory in local mode, so retain the same relative cache layout.
The default `local=False` behavior remains available for other consumers.
The pipeline resolves legacy Java calibration paths in launch arguments when the
simulation runs from a different directory; the prepared XML remains unchanged.
For a direct Java invocation, run from the prepared scenario directory.

Shared XML writes enable pretty printing and normalize indentation to four
spaces, including after editing compact XML. Comments and the DOCTYPE survive.

## Editing

All XML editing helpers and simulation configuration helpers live in
`matsim.config.tools`. The previous `matsim.simulation.config_utils` module and
config editors in `matsim.cutter.cutter_tools` were removed. Cutter clipping and
geometry helpers remain in `cutter_tools`.

```python
from pathlib import Path
from matsim.config import tools

# configure(context)
context.stage("matsim.config.config")

# execute(context)
path = Path(context.path()) / "local_config.xml"
tools.copy_config(context.stage("matsim.config.config"), path)
tools.change_params(path, {
    "plans.inputPlansFile": "local_population.xml.gz",
    "eqasim.costParametersPath": "/path/to/cost_parameters.yml",
}, create=True)
```

`change_params` updates existing fields strictly by default. Use `create=True`
when adding missing modules, nested parameter sets or parameters. Dot-separated
paths support nested parameter sets and zero-based indices. Booleans and `None`
are written as `true`/`false` and `null`. Comments and DOCTYPE are retained, and
identical duplicate config entries are collapsed.

For editing an XML tree, use `get_module`, `get_parameter_set`, `get_param` and
`set_param`, then `write_config`. `get_parameter_set` matches identifying fields
such as `fromMode`/`toMode` or `scheduleMode`; updating transfer penalties and
mode assignments is idempotent.

`copy_config(..., input_paths={...})` resolves selected relative input paths
against the source config before relocating it. Nested parameter sets and
semicolon-separated calibration region files are supported.

## Validation

Focused tests cover config generation, consumer-specific overrides, unchanged
source templates, nested fields, PT parameter idempotence, external custom
settings, network converter/mapper options, and prepared queue/VDF simulations
with alpha/beta calibration. Java generation and reloading of
PT-modified configs can be exercised with the configured eqasim JAR. Before
running Java checks, verify that the selected JAR is a valid archive and contains
the required main classes. Cluster builds need explicit Maven proxy settings;
the launchers enable these through `MAVEN_USE_ENV_PROXY=true`.

Dependency graphs are checked without executing pipeline stages. The default
configuration has one shared generator. Testing PT parameter calibration also
requires an explicit `eqasim_commit`: the existing main and calibration runtime
stages declare different defaults for that option. The graph checks pin this
option consistently; this refactor does not change the runtime JAR versions.

### PT pricing bundle

`data.pt_pricing.pt_pricing` returns the path of its `tPricing/` directory.
Preparation, PT routing, cross-border routing, cutting and export copy that
complete bundle. It contains `SBB_all_distances.csv`, `gtfs_zones.csv`,
`pricingDescription.xml`, `lemanpass_products.csv`, `lemanpass_stations.csv`,
`od_stops.csv`, `od_fares.csv` and `pt_routes.csv`.

Every generated `ptPricing` file parameter references this folder. Exported
scenario configs use `tPricing/<filename>`; configs inside `simulation_output/`
use `../tPricing/<filename>`. Cutting creates its own bundle before Java starts
and copies it into the assembled regional scenario. Upstream caches are read-only.

Older flat scenarios and cached tuple results remain readable. Missing optional
tables receive header-only defaults only when the older config does not specify
them. A configured missing file or an incomplete new bundle raises an error,
rather than silently disabling fares. Subscription-zone processing and the
subscription map now use the stage's returned pricing directory.
