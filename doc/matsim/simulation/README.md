# Simulation stages and preparation helpers

`matsim.simulation.run` is the single simulation entry point. With an empty
`simulation_inputs_path` (default), it depends on `matsim.simulation.prepare`
and runs the pipeline-prepared scenario. With a nonempty path, it depends only
on the Java/eqasim runtimes and runs a supplied scenario. The former separate
`matsim.simulation.run_from_inputs` stage has been removed; change old run lists
to `matsim.simulation.run`.

```yaml
run:
  - matsim.simulation.run
config:
  simulation_inputs_path: /path/to/exported/scenario
  output_prefix: geneva_
  simulation_config_path: geneva_config.xml
  last_iteration: 140
  threads: 8
  use_vdf: false
  use_dsim: false
  use_rust_router: true
```

If `simulation_config_path` is empty, it defaults to `<output_prefix>config.xml`.
The config is copied into the run cache; input paths are resolved against the
original config. Files retain their existing names and compression. Source
inputs are read in place and are not rewritten or copied, so keep that folder
available throughout the run. Source sampling, freight, calibrated parameters
and other scenario settings are preserved. `input_downsampling` does not
resample an existing scenario or change its capacity factors.

Both modes use the current CH_CMDP Java runner, engine switches and thread
settings. The existing-scenario mode sets `last_iteration` (default 140) and
writes results to the run stage's `simulation_output/`; it no longer forces one
iteration or nests results under `experiment_name`. VDF enables network events;
DSim selection applies only without VDF. The stage returns its cache directory
in either mode. Changes to the source config or referenced input file metadata
invalidate the existing-scenario run cache.

`use_rust_router` defaults to `true`. For QSim and DSim, the stage passes
`--useRustRouter true` to `org.eqasim.switzerland.ch_cmdp.RunSimulation`.
Set it to `false` to pass `--useRustRouter false` and use the Java PT router.
This applies to pipeline-prepared and supplied scenarios. VDF uses its separate
launcher and does not receive this switch. Native installation and preprocessing
are managed by the configured eqasim runtime through its `swissRustRouting` settings.

Use the same `run.sh` launcher and a configuration whose run list selects this
stage. No separate simulation shell script is required. Selecting `matsim.output`
or analysis stages can introduce their own pipeline dependencies; the shortcut
applies to the run stage's preparation dependency.

## Files in `matsim/simulation`

| File | Role |
| --- | --- |
| `prepare.py` | Copy corrected shared demand and the final network, add pricing/config settings, and route/validate the population. |
| `run.py` | Select pipeline or existing-scenario inputs and launch QSim, DSim or VDF through the configured eqasim runtime. |
| `cross_border_links.py` | Match Swiss-resident and foreign-resident border activities/facilities to directionally suitable car links. |
| `border_road_matching.py` | Follow a survey point's road corridor to the border and obtain an appropriate directional crossing/capacity, using detailed road geometry. |
| `border_route_choice.py` | Repair crossing choices within grouped survey interview places using route feasibility and journey times while preserving survey weights and Swiss destinations. |
| `BorderRouteQueries.java` | Batch car-route queries for those repairs using the configured JAR's router and turn restrictions; does not write the scenario network. |
| `gotthard_transit.py` | Optionally adjust whole foreign transit journeys to a Gotthard daily passage target while respecting gateway controls; keep population, household and vehicle copies aligned. |

Only `prepare.py` and `run.py` are Synpp stages. The other files are reused by `synthesis.prepared.crossborder` during shared demand preparation, rather than applying demand corrections inside simulation preparation.
They are not additional simulation launchers. Their algorithms and stage
contracts must keep upstream caches read-only.

Directional source/sink facilities are implemented in
`synthesis.prepared.crossborder.endpoints`. MATSim preparation consumes their
permanent link assignments directly.
