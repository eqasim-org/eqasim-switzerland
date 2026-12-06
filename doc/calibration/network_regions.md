# Shared network parameter regions

`calibration.road_regions.penalty_calibration` and
`calibration.road_regions.freespeed_calibration`
each return the absolute path to one GeoPackage in their own stage cache. These
are the canonical inputs for both `matsim.scenario.network.convert_osm` and
MATSim simulation preparation. Each stage returns one table path, replacing the
previous semicolon-separated list.

## Editing values and bounds

Each stage embeds its built-in polygons (WGS84 WKT) in `DEFAULT_REGIONS` and
its initial values and per-region bounds in `DEFAULT_VALUES`, at the bottom of
the Python file. There are no separate CSV inputs. Edit these text tables to
change the built-in defaults. Padding around column headers, region names and
other text cells is stripped, so spaces used to align the tables are ignored.
Initial speed factors are provisional unweighted
means across the former
municipality groups for each region and road class, with the old global group as
fallback. Penalties retain the old zero defaults. No urban/rural subdivision is
implicit anymore. These values are starting assumptions, not new estimates.

Each generated table has `name`, `description`, geometry and five road columns:
`motorway`, `primary`, `secondary`, `tertiary`, `residential`. Each road also has
`_min` and `_max` columns. Penalties are travel-time fractions (0.15 means 15%);
speed factors multiply original free speeds. Default bounds in `DEFAULT_VALUES`
are [0, 0.25] and [0.5, 1.3], respectively, and are written explicitly for every
region/road pair. Bounds limit calibration updates; fixed replay accepts valid
finite initial values outside the bounds, matching Java.

To reuse calibration output or supply edited regions, configure:

```yaml
config:
  network_regions.penalties_file: /path/to/final_penalty_regions.gpkg
  network_regions.freespeed_file: /path/to/final_freespeed_regions.gpkg
```

GeoPackage and GeoParquet overrides are supported. Supply explicit values and
bounds for every road in every row, including a `global` row with null geometry.
Stages validate and copy these files into their caches as GeoPackages in EPSG:2056;
source files and upstream caches remain unchanged. File content changes invalidate
the stage cache. When external population is enabled, the union of configured
`cross_border_exclude_shapefiles` supplies the `France` polygon only for built-in
tables; its position is determined by its row in `DEFAULT_VALUES`.

## Matching and handoff

Named polygons classify car links at the average of their endpoint coordinates,
including boundaries, exactly as Java `RegionTable` does. Unmatched links use
`global`. Overlapping matches raise an error. Built-in polygons are repaired,
clipped in EPSG:2056 in `DEFAULT_VALUES` row order: each new polygon cuts its
overlap out of all earlier polygons, keeping its own area intact at that step.
The current defaults place `France` first among named regions, so later regions
cut their areas out of France. The `global` row has no geometry and remains the
fallback. Fully covered regions are omitted; all remaining polygon parts are kept.
Shared boundaries still require unambiguous link
midpoints. External overrides must already have non-overlapping interiors.
Residential road classification retains the lane/speed promotion to tertiary;
motorway includes trunk and ramps. Values are stored in the network's `penalty`
and `speedFactor` attributes, without multiplying the base freespeed here.

Preparation copies tables to `network_calibration_files/` and sets relative
`eqasim:networkParameters.costCalibration.regionsFile` and
`eqasim:networkParameters.freespeedCalibration.regionsFile` paths. Both components
apply stored values even with `network_calibration.activate: false`; that Python
option controls optimization. Existing Python `network_calibration.*` switches
retain their names. This requires eqasim-java's named-region contract (commit
`ed70ab617` or later); older JARs/config modules are incompatible. Java geospatial
I/O requires GeoPandas and PyArrow in its `regionIoPython` interpreter (default
`python`, supplied by the pipeline's uv environment).
The shared MATSim config sets `global.coordinateSystem` to `EPSG:2056`, matching
network coordinates. Java uses this CRS to reproject the region polygons;
MATSim's placeholder `Atlantis` is not a valid projection for this reader.

Exports and cut scenarios prefer Java's `final_penalty_regions.gpkg` and
`final_freespeed_regions.gpkg`, retaining calibrated values and bounds. They copy
files instead of moving them from simulation caches. Reusing final tables as the
configured overrides applies those calibrated defaults during the next network
build as well.

## Penalty implementation: v1 or v2

Select the Java implementation in simulation preparation:

```yaml
config:
  network_calibration.disutilities_code_version: v2 # v1 is the default
```

`matsim.simulation.prepare` writes
`eqasim:networkParameters.costCalibration.version` before initial routing and
retains it in the simulation config. V1 keeps the independent road/region factors;
v2 uses shared road effects, a city-centre effect and per-road regional offsets.
This requires eqasim-java `cmdp_new_developments` commit `e953d4b` or later.

OSM conversion depends on `data.spatial.city_centers`, which returns a GeoPackage.
After municipality-type assignment, each link receives integer
`city_center_score`: the maximum polygon score (1–3) at either endpoint, or zero
outside all centres. Boundary points count as inside, and overlapping centres
use the highest score. Scores are refreshed after link simplification to reflect
its resulting endpoints. No midpoint or line-intersection approximation is used.

Built-in penalty-region tables include zero-valued `v2_road_<road>`,
`v2_city_center`, `v2_region_offset_<road>` and `v2_fallback_<road>` columns.
V1 ignores these metadata fields. Supplied tables retain their existing values;
legacy v1 overrides without metadata use Java's v2 initialization from ordinary
penalty values. Embedded v2 JSON models in GeoPackage/GeoParquet overrides are
preserved during conversion into the local GeoPackage, so calibrated models can
be reused without losing their coefficients or fallback metadata.
