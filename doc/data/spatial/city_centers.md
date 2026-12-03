# Functional city centres

`data.spatial.city_centers` writes `city_centers.gpkg` in its stage directory
and returns the file path. The `city_centers` layer contains named centre
polygons in **EPSG:2056**, ready for a routing stage to intersect with link
geometries. `summary.json` records the method, thresholds and input totals.
The stage also writes `city_centers.html`, an interactive review map using the
public Swisstopo WMTS background, without an API key.

## Definition and sources

These are **inferred functional centres**, not official BFS boundaries or a
claim to identify only historic city centres. They represent compact areas with
concentrated employment, public-facing businesses and a residential setting.
Distinct secondary centres can be retained. Industrial estates, isolated large
employers and airports do not qualify on employment alone.

The BFS City Statistics documentation defines its core city (`Kernstadt`) using
the political municipality. That is unsuitable as the polygon of a city-centre
routing preference. ARE's zoning category `Zentrumszonen` is another possible
source, but includes village/core zones and describes permitted land use rather
than the same observed functional definition. This stage therefore reuses the
pipeline's detailed observations without a new download or external API:

- `data.statpop.persons`: permanent residents at their primary residence;
- `data.statent.statent`: establishment coordinates, NOGA and employment;
- `data.spatial.municipalities`: Swiss coverage and centre names only.

Population rows with invalid coordinates or the raw-stage administrative-centre
geocoding flag are excluded. Employment uses FTE where available, otherwise
employee headcount for that establishment. Neither population projections nor
synthetic-population downsampling affect this observed layer. Additional
international-organization rows follow the existing STATENT stage's inclusion
settings. The current source coverage is Switzerland, not the external French
population extent.

Public-facing business counts use NOGA prefixes `47`, `55`, `56`, `90`, `91`,
`93`, `95`, `96`: retail, accommodation, food, culture/recreation, repairs and
personal services. Retail fuel stations (`473`) and non-store retail (`479`)
are excluded. Every establishment contributes one business, independently of
its employment, so a single shopping centre or large employer cannot substitute
for a concentration of establishments. Individual retail sites inside a mall
can still form a centre if its surrounding activity meets all criteria.

## Detection

1. Aggregate residents, jobs and public-facing sites onto a 100 m metric grid.
2. Smooth each grid with a Gaussian kernel; its standard deviation is expressed
   in metres. Convert all three surfaces to counts per square kilometre.
3. Mark strong core cells where **all three** density thresholds are met.
4. Grow each core through contiguous cells meeting the lower thresholds
   (`growth_ratio` times each strong threshold). Weak regions without a strong
   core are not retained. Four-neighbour connectivity avoids joining cells only
   at corners; one-cell morphological closing fills small gaps. Enclosed holes
   up to 0.25 km² (25 hectares) are filled, allowing parks or large junctions to
   belong to their surrounding centre. Large holes and open exterior gaps are
   retained. Zero disables this hole-filling step.
5. Remove components below the minimum area or business count. Union the
   surviving cell squares and intersect with Swiss coverage. No convex hulls or
   whole-municipality boundaries are used. Topology-preserving simplification
   with a 50 m tolerance reduces stair-step outlines before the Swiss boundary
   clipping; zero disables this simplification.
6. Name each component after the municipality at its strongest core cell, using
   the product of employment and business densities to select that cell.
   Multiple centres with the same municipal name receive numbered suffixes.

The resulting boundaries have approximately grid-level precision. The Gaussian
kernel and thresholds are modelling choices, not BFS thresholds. In particular,
the resident condition helps distinguish mixed urban centres from isolated
employment zones, but can omit genuinely central districts with very few
residents. Review the polygons before using them to estimate a routing penalty.

## Activity scores for routing

Every polygon has an integer `score`: **1 (small), 2 (medium), 3 (large)**.
The score combines the centre's employment size with its concentration of
public-facing establishments:

`activity_index = sqrt(jobs_fte * public_businesses / area_km2)`

Equivalently, it is the square root of total jobs multiplied by businesses per
km². This avoids treating a tiny, dense shopping district as a major metropolitan
centre purely because its density is high. It also avoids assigning a high
score to a large office area with few public-facing businesses.

| Activity index | Score |
| --- | ---: |
| Below 2000 | 1 |
| 2000 to below 5000 | 2 |
| 5000 or above | 3 |

Thresholds are fixed configurable modelling choices, independent of city names,
simulation sample size and the number of other centres in the input. They are
descriptive activity classes, not estimated traffic-flow ratios or official BFS
city classes. The intended routing feature is zero outside centre polygons and
the polygon's `score` inside, with calibration estimating its coefficient.
Disconnected secondary centres receive their own score from their own activity.

The HTML uses three colours, shows class counts in its legend, and displays the
score, activity index and density measurements in polygon tooltips. Summary
metadata records the formula, thresholds and number of centres in each class.

## Configuration

Defaults are declared in the stage's `configure(context)`:

| Option | Default | Meaning |
| --- | ---: | --- |
| `city_centers.grid_size_m` | 100 | Cell width in metres |
| `city_centers.smoothing_m` | 200 | Gaussian standard deviation in metres |
| `city_centers.min_jobs_per_km2` | 8000 | Strong-core employment density |
| `city_centers.min_population_per_km2` | 1500 | Strong-core resident density |
| `city_centers.min_businesses_per_km2` | 100 | Strong-core public-facing site density |
| `city_centers.growth_ratio` | 0.5 | Fringe-to-core density threshold ratio |
| `city_centers.min_area_km2` | 0.2 | Minimum polygon area |
| `city_centers.min_businesses` | 20 | Minimum observed public-facing sites per component |
| `city_centers.max_hole_area_km2` | 0.25 | Maximum enclosed gap to fill; zero disables filling |
| `city_centers.boundary_smoothing_m` | 50 | Topology-preserving outline simplification tolerance; zero disables simplification |
| `city_centers.score_medium_threshold` | 2000 | Activity index at which score 2 starts |
| `city_centers.score_large_threshold` | 5000 | Activity index at which score 3 starts |

The implementation uses Polars aggregation before allocating dense arrays,
compiled SciPy filtering/connected components and Shapely polygonization of
surviving cells only. A 25-million-cell limit rejects impractically fine national
grids before allocation. It contains no random draws and uses a fixed metric
grid origin, deterministic peak selection and stable input sorting.

## Output contract

Read the stage result as a path:

```python
path = context.stage("data.spatial.city_centers")
centers = geopandas.read_file(path, layer="city_centers")
```

Each row has `center_id`, `name`, `municipality_id`, `municipality_name`,
`score`, `activity_index`, `businesses_per_km2`, `jobs_per_km2`,
`geometry`, `area_km2`, `population`, `jobs_fte`, `public_businesses`, the
strongest cell's `peak_x`/`peak_y`, and its three density measurements. Counts
are observed totals in the selected grid cells, including filled holes. Final
outline simplification can slightly change the footprint relative to those
cells; these counts remain grid-based diagnostics. IDs encode the strongest cell's lower-left
coordinates. They are reproducible for unchanged data/settings, but can change
when a different cell becomes the peak.

An empty result is a valid empty GeoPackage layer. Centres can cross municipal
boundaries and are clipped only to the overall Swiss coverage. The stage itself
does not yet assign routing penalties or change the network.

For a focused run, replace the run list in a copy of the working configuration:

```yaml
run:
  - data.spatial.city_centers
```

## Initial national check

On 2026-12-03, a focused execution with the cached observed inputs produced
**56 centres covering 114.54 km²** from 8,908,967 retained residents and 714,999
establishments. Detection and GeoPackage writing took **8.55 seconds**, including
loading the cached dependencies; the Slurm step peaked at approximately 0.82 GiB
RSS. All polygons were valid and IDs/names were unique.

Before the subsequent hole filling and outline simplification, the primary
Zürich, Genève and Lausanne components covered 18.63, 15.00 and
7.32 km² respectively. These are mixed-use functional cores, potentially wider
than historic shopping districts. Secondary centres can occur within the same
city. A review export is available under the run's output `city_centers/`
directory, including an interactive map and an overview PNG.

The subsequent smoothing refresh retained all 56 centre IDs, filled Genève's
two enclosed gaps (5 and 11 hectares) and Bern's 5-hectare gap, and produced
114.75 km² of valid centre polygons. It took 9.22 seconds using the same cached
inputs. The regenerated map uses Swisstopo tiles; a Geneva tile request was
checked to return HTTP 200 and a JPEG without credentials.

The activity-score refresh retained the same 56 geometries and assigned 35
centres to score 1, 16 to score 2 and five to score 3. The five score-3 centres
were Zürich, Genève, Basel, Bern and Lausanne. Their names are not used by the
classification. Regeneration from the pinned cached inputs took 8.73 seconds.

Focused regressions cover cross-boundary centres, isolated factories/airport
retail, raw population filters, FTE fallback, deterministic input ordering,
unchanged upstream data, empty layers and the stage return contract. The stage
dependency graph also configures successfully with `config_dib_10.yml`.

## Official references

- [BFS City Statistics: spatial definitions](https://statistik.admin.ch/de/themen/raeumliche-analysen/city-statistics-lebensqualitaet-staedten)
- [ARE: population and FTE-based land-use density](https://www.are.admin.ch/de/raumnutzungsdichte)
- [ARE: building-zone statistics and harmonized geodata](https://www.are.admin.ch/de/bauzonenstatistik-schweiz)
