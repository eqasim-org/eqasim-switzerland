# Regional SUMO traffic counts

Run after exporting a regional SUMO simulation:

```bash
uv run -m synpp config_dib_sumo.yml --run analysis.sumo.counts
```

This does not run SUMO or MATSim. It reads the exported georeferenced network,
edge statistics and the configured region polygon. Its independently cached tasks
are `analysis.sumo.counts.inputs`, `.prepare`, `.matching`, `.flows`, followed by
`analysis.sumo.counts` for reporting. Shared functions live in `tools.py`,
`report.py` and `map.py`.

Reports go to `<output_path>/<output_id>/analysis/sumo/counts/`: `index.html`,
`comparison.png`, an interactive `map.html`, `comparison.csv` and `.gpkg`,
`matched_edges.csv`, `simulated_hourly.csv`, and `statistics.json`.

The map reuses the renderer from `analysis.counts.runs.transcality`: switch between
percentage difference, absolute difference and GEH, adjust colour ranges and
accuracy centres, filter stations, and inspect the cumulative GEH curve. Click a
station to highlight its directed matched edges, inspect its source and matching
details, and view its simulated hourly profile. Available link flows use the same
viridis scale clipped at P95. Only matched stations with both observed and simulated daily flows above
`sumo_counts_min_daily_flow` (default 240 vehicles/day) are shown; excluded stations
remain in the audit.
The background uses public swisstopo tiles without an API key. Station details
omit unavailable information, including observed hourly profiles, count bounds
and vehicle-category breakdowns. The map uses the same GEH values as this report.

## Observation footprints

The default sources are ASTRA (`ch`), Vaud (`vaud`) and Lausanne city (`lausanne`).
ASTRA preparation reuses the existing counts reader and source stage. Vaud's
`Direction=0` already sums both directions: directions 1/2 are not added again.
The latest dated annual observation is selected per Vaud station. Weekday DWV is
used when `only_weekday: true`; otherwise DTV is used. Missing values remain in
the regional audit as invalid observations.

Lausanne cardinal directions are matched individually, without also adding their
combined total as another observation. Incoming/outgoing labels without an
absolute compass direction are compared as combined totals. Explicit one-way
approaches with zero opposite counts use one directed edge. Camera IDs can repeat
across junction approaches; stable IDs incorporate the approach geometry and OSM
hint. Duplicate source rows caused by earlier road joins are removed. Lausanne
provides road segments, whose midpoints are used as station locations; the original
geometry is retained as WKT for inspection. Their unspecified day type remains
visible instead of silently labelling them weekday measurements.

Only station locations covered by the modeled polygon are considered. Matching
uses nearby detailed SUMO lane geometry, transformed to EPSG:2056 with the network's
projection and net offset. Directional matching uses the local directed tangent;
two-way observations require a complete opposite edge pair. Existing geometry
and angle utilities are reused from `analysis.counts.matching`. OSM hints are
preferences within the search radius. Every chosen SUMO edge represents all its
lanes: flows are neither divided nor multiplied by lane count.

ASTRA matching first uses the shared reviewed measurement groups in
`analysis.counts.cantons.ch_overrides`. Other stations use all lane sensors in
`<counts_path>/Switzerland/astra_sensors/sensors_20261118.csv` when available.
The station marker is the sensor/group centroid. Every sensor/group anchor must
lie inside the region.
Reviewed anchors use their directed angle and prefer their OSM reference among
nearby valid edges; bounded position/direction matching supports SUMO networks
with different OSM segmentation. A-road stations retain motorway/trunk mainline
and ramp candidates. Ramps are included when present in the measurement footprint.
Several lane sensors on one directed edge contribute that edge's all-lane flow
once. The matcher rejects incomplete footprints, opposite directions mapped to
the same edge, and serial links in the same direction. Reviewed groups cannot
collapse onto one edge. Unresolved stations remain explicitly unmatched instead
of falling back to the workbook position. The geometry registry is reused without
importing MATSim's simulation-dependent station exclusion decisions.
Stations without sensor data retain the ordinary spatial matching method.
`matched_edges.csv` includes sensor IDs, group names, reference coordinates,
direction numbers and matching methods for auditing.

The exact `sumo_region_geometry` polygon is checked during preparation and again
when generating the report, including its holes. Boundary points are included.
The interactive map, scatter plots, GEH curves and agreement statistics share
the same minimum daily-flow selection: both values must be strictly greater
than 240 vehicles/day by default (10 vehicles/hour averaged over 24 hours). `comparison.csv` and `.gpkg`
retain excluded records with `inside_region`, `compared` and
`comparison_exclusion` fields; matching-coverage charts retain all regional records.
Changing the minimum flow changes the evaluation cohort, so filtered metrics should
only be compared with earlier runs using the same selection.

## Simulation comparison

The default window is 00:00–24:00, with flow defined as `entered + departed` for
each edge and interval. This includes vehicles initially inserted on an edge and
sums opposite edges once for two-way observations. It is an **edge-entry proxy**,
not an exact virtual detector at the count station's position: trips starting or
ending partway along a matched edge can affect the comparison. Internal junction
edges are excluded from matching. No second population upscaling is applied.

Matches above the configured minimum flow remain in the figures even when discrepancies are large.
Unknown matches and incomplete flow coverage remain in the audit rather than
being converted to zero.
The map supports reviewing station location, chosen edges, distance and direction
through the accompanying audit tables. Matching is geometric, not a manual
validation of every detector; check junctions, parallel roads and grade separation.

Daily RMSE/MAE and source-specific summaries are provided. The GEH figure compares
**mean hourly flows** (daily totals / 24), not observed peak-hour counts. Sources can
overlap physically and refer to different survey years: aggregate observation sums
are not network demand totals. Prefer source-specific summaries. Counts may include
vehicle classes not present in the modeled SUMO demand.

## Configuration

- `sumo_counts_simulation_path`: exported SUMO folder; default `<output_path>/<output_id>`.
- `sumo_region_geometry`, `sumo_region_layer`: polygon used for the regional model.
- `sumo_counts_sources`: default `[ch, vaud, lausanne]`.
- `counts_path`: defaults to `<data_path>/traffic_counts`.
- `only_weekday`: default `true`.
- `sumo_counts_min_daily_flow`: default 240 vehicles/day; both observed and simulated
  daily totals must exceed it. Set 0 to retain all strictly positive flows.
- `sumo_counts_search_radius`: default 50 metres.
- `sumo_counts_angle_tolerance`: default 45 degrees for directional observations.
- `sumo_counts_begin`, `sumo_counts_end`: default 0 and 86400 seconds. Window
  boundaries must align with edge-data intervals; no fractional counts are invented.
- `sumo_network_crs`: optional fallback for networks without projection metadata;
  use the georeferenced export, not the Cartesian-only GUI copy.
- `sumo_counts_file`: optional additional GPKG/GeoJSON with `id`, `flow`, `mode`,
  and geometry; directional observations also require `angle` in degrees
  counter-clockwise from east. Optional `osm_id`, `direction`, and `year` preserve
  hints and provenance. Use `mode: directional`, `bidirectional`, or explicit
  `oneway`; all flows must already be daily, all-lane counts.

To use another region, select its available sources explicitly or supply a
normalized `sumo_counts_file`; Lausanne adapters are not universal canton readers.
