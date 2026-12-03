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
change the built-in defaults. Initial speed factors are provisional unweighted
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
the stage cache. The optional configured cross-border remainder is appended only
to built-in tables, preserving all polygon parts.

## Matching and handoff

Named polygons classify car links at the average of their endpoint coordinates,
including boundaries, exactly as Java `RegionTable` does. Unmatched links use
`global`. Overlapping matches raise an error. Built-in polygons are repaired,
clipped in EPSG:2056 using their previous
first-region precedence. Shared boundaries still require unambiguous link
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

Exports and cut scenarios prefer Java's `final_penalty_regions.gpkg` and
`final_freespeed_regions.gpkg`, retaining calibrated values and bounds. They copy
files instead of moving them from simulation caches. Reusing final tables as the
configured overrides applies those calibrated defaults during the next network
build as well.
