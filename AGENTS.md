# Repository guidance

This repository is the Python eqasim Switzerland pipeline, orchestrated by `synpp`.
It builds a synthetic population, creates a MATSim transport scenario, runs it,
and analyzes the results. Project documentation lives in [doc/](doc/INDEX.md).
Run commands from the repository root unless a document explicitly says otherwise.

## Configuration and execution

- Inspect `config_dib_10.yml` before changing or running the pipeline. It is the
  working source of truth for stages, inputs, outputs, resource settings and
  scenario choices. Private configuration files are usually ignored by Git.
- The standard command is `uv run -m synpp config_dib_10.yml`. Other local
  configurations select different samples, analysis runs or secondary-location
  algorithms. Inspect the configuration actually named in the user's request.
- `config.yml` is the short beginner template. Keep it focused on important
  inputs and scenario choices, with short comments. Do not copy private paths,
  credentials or every advanced option into it.
- Declare an option's default on its first use in `configure(context)`. Subsequent
  reads use `context.config("option")`. Keep defaults consistent across stages;
  Synpp can reject conflicting declarations even before executing a stage.
  Do not introduce a separate `pipeline_defaults` registry.
- For every new or changed SUMO option with a default, update the public
  `sumo.default` class in `sumo/functions/defaults.py`. Use the exact YAML key
  and put a comment immediately above the value describing its effect, units,
  accepted values and any `None` behavior. Import `from sumo import default`
  and pass the attribute to the first `context.config` call in each consumer.
  Copy mutable defaults. Keep required inputs required and preserve conditional
  declarations. Update the [SUMO configuration guide](doc/sumo/README.md#configuration-defaults)
  when changing the usage or adding a new group of options.
- Use paths and values from the configuration or stage context instead of
  hard-coding cluster locations. Do not print entire private configurations:
  they can contain API keys.
- Use the repository's `uv` environment. Check `pyproject.toml` and `uv.lock`
  for dependency versions and source overrides; do not patch installed packages
  in `.venv/` or rely on a version described only in prose documentation.

## Where things belong

- `data/`: source datasets, GTFS/OSM cleaning, spatial layers and cross-border inputs.
- `synthesis/`: household/person synthesis, trips, departures and activity locations.
- `synthesis/population/spatial/secondary/` and `secondary_nn/`: RDA and neural
  secondary-location assignment. Keep algorithm-specific dependencies conditional.
- `dmc/`: survey preparation, estimation, parameter export and value-of-time logic.
- `mode_choice/`: applying those utilities to the synthetic population and routing.
- `matsim/config/`: shared MATSim config generation and XML editing tools.
- `matsim/scenario/`, `simulation/`, `cutter/`, `output.py`: scenario construction,
  preparation/execution, regional cutting and export respectively.
- `analysis/`: mode shares, counts, travel times and public-transport comparisons.
- `calibration/`: calibration inputs and regional/manual corrections.

## Stage layout and readability

- After imports and module-level constants, define `configure(context)` first
  and `execute(context)` second.
- All pipeline stages under `mode_choice/` and `sumo/` must decorate
  `execute(context)` with `@monitored`, imported with
  `from scripts.monitoring import monitored`. Use this shared decorator for
  stage timing and memory monitoring, including when adding or moving stages.
- Import reusable helper functions from the appropriate module. Define helpers
  specific to the stage below `execute(context)`, rather than placing them
  between `configure` and `execute` or before those stage functions.
- Keep `execute(context)` organized into small, clearly ordered logical blocks.
  Start each block with a short comment explaining what it does. Put a blank
  line before the comment and another blank line between the comment and its
  code, including for the first block:

```python
def execute(context):

    # Load input data.

    data = ...

    # Prepare the results.

    result = ...

    # Return stage results.

    return result
```

## Stage contracts and caches

- Register configuration and dependencies in `configure(context)` before using
  them in `execute(context)`. Preserve conditional dependencies and avoid cycles.
- `context.stage(name)` returns that stage's Python result; it is not necessarily
  a filename. `context.path(name)` gives its cache directory. Inspect the producer
  before constructing a path or changing a return type.
- In particular, `data.gtfs.cleaned` writes extracted feed files under its
  `output/` directory, including `output/routes.txt`. It returns the path of the
  compressed copy `merged-gtfs-<YYYYMMDD>.zip` (build date) in its cache
  directory; consumers that need extracted files still read `output/`.
- Treat upstream caches as read-only. Copy inputs into the consuming stage before
  editing them. Export copies of simulation results so cached simulations remain
  usable; do not move their files out of the cache.
- When moving logic into imported helpers or reading configurable external files,
  check cache invalidation. Include relevant helper code and file identities or
  contents in stage validation when Synpp would not otherwise detect changes.
- Use the configured random seed for sampling. Preserve person/trip identifiers,
  row alignment and reproducibility. Avoid unseeded global RNG state and Python's
  process-dependent `hash()` for persistent cache keys.

## MATSim and network conventions

- Generate the base config in `matsim.config.config`; edit local copies through
  `matsim.config.tools`. Do not restore duplicate generators or XML string replacements.
- `matsim.simulation.prepare` copies scenario inputs, detailed geometry and
  `network_calibration_files/` into its directory. Calibration inputs use relative
  paths in the prepared config. `matsim.output` copies these prepared files.
- Preparation returns the completed config path. Check the current run-stage
  contract before changing how Java main classes and launch arguments are chosen.
- Check the Java contract against the runtime selected by `matsim.runtime.eqasim`;
  a nearby Java checkout may differ from the configured branch, commit or JAR.
- Network parameters use `eqasim:networkParameters` and one `regionsFile` per
  component. `calibration.road_regions.penalty_calibration` and
  `freespeed_calibration` return GeoPackage paths; embedded text at the bottom
  of each stage defines its defaults. Share these tables between conversion and
  simulation, preserve bounds and v2 metadata, and match named regions by car-link
  midpoint with `global` fallback. See [network regions](doc/calibration/network_regions.md).
- MATSim files may be plain XML, `.gz` or `.zst`, including mixed formats in one
  scenario. Use the resolution helpers in `matsim.config.tools`; preserve actual
  compression or transcode when retaining an existing filename. Renaming a
  compressed file's extension does not convert its contents.
- Keep link IDs and detailed geometries aligned through filtering, merging,
  splitting and PT correction. Existing detailed curves must survive; new or
  reversed links need matching directed shapes. Counts match current simulated
  IDs directly, without reconstructing old merged-link fragments.
- The mapper feeds optional `matsim.scenario.network.corrected`, followed by
  `matsim.scenario.network.pt` and then `matsim.scenario.network.final`. Final-network
  consumers use the latter's network, matching geometry and schedule. Its source
  path is only for survey algorithms explicitly preserving pre-adjustment
  lengths. The final stage adds no boundary nodes or links.
- Shared cross-border demand corrections belong in `synthesis.prepared.crossborder`.
  Population, trips, facilities, households and vehicles must consume the same
  corrected bundle. Prepared facilities own permanent link IDs, including
  directional border source/sink
  facilities one metre to the right of their real directed road links. Preserve
  these assignments in routing and XML (`facility.linkId`, `activity.link`). Java
  preparation fills missing assignments and must retain existing valid IDs.
  MATSim preparation copies these inputs; it must not rematch crossings, restore
  assignments or rebalance demand again. See
  [cross-border preparation](doc/synthesis/prepared/crossborder.md).
- Preserve turn restrictions, `old_osm_id` provenance, toll boundaries and summed
  tolls when merging links. Maintain car and truck connectivity; disconnected
  truck access is removed from allowed modes rather than deleting those links.
- Pass `context=context` to `matsim.readers.read_network` so it can reuse the
  shared binary cache. Cache identity includes source path, modification time,
  size and reader options/schema. Open XML parser streams in binary mode,
  including compressed files; `lxml.iterparse` requires bytes.
- MATSim output households may omit custom attributes. Mode-share analysis reads
  output households first, then falls back to the parent scenario's
  `<output_prefix>households.xml.gz` if income classes are absent.

## Regional simulation and export

- Use `matsim.cutter.cantons.regional_calibration_cantons` to select cantons with
  strictly more than 40% of their full area inside `extent_path`, measured in
  EPSG:2056. Get names and geometries from `data.spatial.cantons`; its optional
  French canton is `fr`, not Fribourg. Do not hard-code a canton list.
- During regional runs, `keep_canton` alpha calibration targets the cut input
  plans' initial shares for the selected home cantons, not full national canton
  totals. Java requires eligible trips in every selected canton. See
  [regional mode shares](doc/calibration/regional_mode_shares.md).
- After a completed regional run, `matsim.output.prepare_regional_model` replaces
  exported inputs with final outputs under the existing input paths, copies final
  parameter files when available, and disables alpha/beta calibration and network
  updates (`calibrate` empty). Preserve this distinction between calibration
  during the regional run and fixed-parameter replay of its exported results.

## DMC and population conventions

- Home and destination OVGK qualities are `homePtQuality` and
  `destinationPtQuality`: A/B/C/D/none map to 0/1/2/3/4.
- PT utility uses an estimated beta times quality raised to an estimated exponent
  for each feature. Both quality betas start at -0.05 and exponents at 1.
  Keep JAX, Biogeme, population utilities, parameter mappings and writers consistent.
- Default JAX VOT constraints target car 32 and combined PT 18 CHF/hour. These are
  external calibration assumptions; do not describe them as unconstrained estimates.
- Keep departure corrections keyed by `person_id` and `trip_index`. Preserve
  sampled arrival times, non-travellers and activity/trip consistency.

## Cluster runtime and validation

- Inspect the relevant launch script before changing modules or Slurm resources.
  `run.sh`, `run_analysis_one.sh` and `run_secondary_comparison.sh` load the proxy
  and enable `MAVEN_USE_ENV_PROXY=true`. The shared Maven wrapper creates temporary
  proxy settings; `eth_proxy` environment variables alone do not configure Maven.
  Preserve the user's `~/.m2/settings.xml`.
- For a Java failure, find the first Maven/Java error before the Python traceback.
  Check repository access, the actual JAR path, archive validity and required
  classes before changing Python call sites or JVM memory settings.
- Prefer focused validation: YAML parsing, affected dependency graphs, local
  regression tests, shell syntax checks, small fixtures or read-only checks on
  existing outputs. Do not launch a full population build or MATSim run for a
  small analysis, documentation or reader change.
- `tests/` is intentionally local and ignored. Keep local tests available, but
  do not track them, force-add them or add ignore exceptions for individual tests.
- Preserve existing staged and unstaged user work. Do not include unrelated
  changes in a commit, rewrite caches, or push without the user's instruction.

## Documentation

- Keep project guides, module READMEs and changelogs in `doc/`, mirroring package
  paths where useful. [doc/INDEX.md](doc/INDEX.md) is the documentation index.
- Keep `README.md` at the repository root so GitHub displays the project overview,
  and keep this `AGENTS.md` there for automatic discovery. Other documentation
  belongs in `doc/`. Update links and package metadata when moving documents.
- Leave third-party environment files and generated analysis artifacts in their
  own directories. Moving source documentation must not alter installed packages
  or break generated report workflows.
