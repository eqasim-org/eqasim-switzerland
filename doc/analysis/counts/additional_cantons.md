# Additional cantonal weekday traffic counts

The pipeline includes official **Ticino**, **Thurgau**, **St. Gallen** and **City of Fribourg** observations in
`analysis.counts.run` and `analysis.counts.target`. Each canton has a preparation
stage under `analysis.counts.cantons` and a comparison stage under
`analysis.counts.runs`. Stage names are `ticino`, `thurgau`, `saint_gallen` and `fribourg`.
Each stage declares its own dependencies and runs its preprocessing or comparison
directly, following the existing canton stages. The calibration target registers
and loads each canton explicitly; there is no additional canton registry or
authority execution layer.

## Sources and offline delivery

Data are stored below the configured `counts_path`, in separate `Ticino/`,
`Thurgau/`, `Saint-gallen/` and `Fribourg/` directories. `sources.json` records the publisher page, download URLs,
retrieval time, downloaded-file SHA256 checksums and processing rules. Preparation
stages never download data during a pipeline run.

- **Ticino:** [OASI traffic counts](https://www.oasi.ti.ch/web/dati/traffico.html),
  the official `Tutti_posti_2025.pdf` and the OASI road-station WFS. The PDF reports
  `Traffico feriale medio (TFM)` and `Traffico giornaliero medio (TGM)`. The download
  tool transcribes reported **two-direction totals**, preserving each station's
  actual reference year, operating days and PDF page. It does not recompute means
  from rounded hourly charts. Bicycle reports are excluded. WFS locations are
  transformed from LV03 to EPSG:2056. `annual_counts_2025.csv` is the offline
  transcription; the original PDF and GML are retained alongside it.
- **Thurgau:** [hourly motor-vehicle traffic counts, dbu-tba-2](https://data.tg.ch/explore/dataset/dbu-tba-2/information/),
  published under CC0 1.0. The authority validates completed years; the current
  year's observations remain unvalidated. The 2025 archive is retained as
  `2025_data.csv.gz`, together with `holidays_2025.csv`. The source uses local MET
  time, is CP1252-encoded and distinguishes direction and lane within each station.

Refresh a completed-year delivery from the repository root:

```bash
uv run --with pymupdf -m scripts.download_cantonal_counts --counts-directory /path/to/traffic_counts --year 2025
```

PyMuPDF is needed only by the download/transcription tool. Pipeline stages read
local CSV files and do not require a PDF parser.

## Weekday means and quality selection

These stages require a real weekday value; **all-days averages never substitute
for missing weekday means**. Defaults are declared by the stages:

```yaml
analysis.counts.ticino_year: 2025
analysis.counts.thurgau_year: 2025
analysis.counts.saint_gallen_year: 2024 # Existing city delivery
analysis.counts.saint_gallen_canton_year: 2025
analysis.counts.fribourg_year: 2025
```

Ticino keeps only records for the selected reference year, with a published TFM,
valid coordinates and at least 180 operating days. A PDF edition can contain older
reference years; those stations are not silently mixed into the requested year.

Thurgau sums all observed lanes/directions into daily station totals, then takes
the arithmetic mean of complete Monday–Friday totals excluding the listed public
holidays. A complete day has one valid, nonnegative observation for each hour of
every known station lane/direction. Missing hours, missing lanes, duplicate hours
and invalid values invalidate the day; they are not filled with zero. At least
120 complete weekdays across six months are required, together with exactly two
recorded directions and one stable station coordinate. Parking counters and
explicit `Kreisel`/`Bypass` parallel-path counters are excluded because they do
not represent a two-direction road cross-section. `flow` is the all-days mean of
complete daily totals, and `flow_w` is the selected weekday mean.

Known ASTRA station locations within 10 metres are excluded from these deliveries to
avoid duplicate observations. Ticino additionally excludes matching official
`N_USTRA` identifiers. Thurgau's local station IDs are never interpreted as ASTRA
IDs. Excluded rows are saved as `federal_duplicates.csv` in the stage cache.

## Matching, calibration and figures

These station deliveries have coordinates but no manual OSM matching. The
existing bidirectional spatial matcher must find **two opposite directed links**
within 30 metres (15 metres for St. Gallen). Unmatched stations do not enter comparisons or targets. The
same matcher is used for calibration and analysis. This is a spatial match, not
a claim of manual validation; the matching audit/map should be reviewed where
nearby parallel roads or junctions could be ambiguous.

Target weight defaults to 1. The regular target quality filters and conversion
to vehicles/hour/lane still apply. GEH uses two represented directions and a
24-hour period. The comparison stages do not remove observations merely because
the simulated and observed totals disagree.

Outputs use the existing simulation analysis folder and naming conventions:
`flow_comparaison_ticino.png`, `flow_by_road_type_ticino.png`,
`counts_on_network_ticino.html`, and equivalent filenames for the other authorities.
Maps reuse the metric filters, GEH curve and optional detailed vehicle statistics.
The stage cache also includes `matching_audit.csv`, `matched_links.csv` and the
standard regional result pickle. No network PNGs are generated.

## Validation snapshot, updated 2 December 2026

On the cached prepared network associated with `config_dib_10.yml`:

| Canton | Qualified after federal deduplication | Spatially matched | Unmatched |
| --- | ---: | ---: | ---: |
| Ticino | 69 | 63 | 6 |
| Thurgau | 100 | 100 | 0 |
| St. Gallen (city + canton) | 94 | 94 | 0 |
| City of Fribourg | 8 | 8 | 0 |

Ticino additionally excluded 23 known ASTRA stations. Counts are per station,
with two directed links per matched station. These are matching totals before
the combined calibration target's other quality filters. Shared upstream caches
and existing authority deliveries were not changed.

## St. Gallen: existing city data and new cantonal reports

The existing city parquet delivery already contains daily directional counts and
`DWV` flags. The old pipeline ignored these flags and skipped St. Gallen in
weekday comparisons and targets. The stage now uses diagram-verified
`CITY_CHANNEL_GROUPS`: every tuple represents one direction of a single road
cross-section. All active lane channels in the two groups are summed on each
complete date before averaging. Every active channel must contain all 24 hourly
values; duplicate, incomplete or invalid days are excluded. Weekday means
require the publisher's DWV flag, Monday–Friday, excluding statutory St. Gallen
holidays, with at least 120 complete weekdays across six months. The 2024 city
delivery now yields 18 verified stations after the direction review below.

The [cantonal traffic-count reports](https://www.sg.ch/bauen/tiefbau/verkehrszahlen.html)
provide published DTV and DWV cross-section totals and LV95 coordinates. The new
snapshot includes 89 readable reports: 76 actually refer to 2025 and 13 to 2024.
Seven broken publisher links are recorded in `extraction_exclusions.csv`.
Selection uses the year printed in each PDF, not the website heading. The stage
requires at least 180 operating days, both positive directional DWV values, and
agreement with the published cross-section total within rounding tolerance.

```bash
uv run --with pypdf -m scripts.download_saint_gallen_counts --counts-directory /path/to/traffic_counts --year 2025
```

`Saint-gallen/cantonal_counts_2025.csv` is the offline transcription; original
PDFs and provenance are retained in `cantonal_reports_2025/`. City observations
within 10 metres of a cantonal station are removed, preferring the published
cantonal value. There were no such overlaps in this snapshot: 18 + 76 = 94
stations, all matched within 15 metres. Existing city parquet files are unchanged.

## Fribourg: city hourly counters

The [City of Fribourg mobility observatory](https://www.ville-fribourg.ch/observatoire-de-la-mobilite)
links to the public [counting portal](https://comptages-villefr.ch/map). Its hourly
observations provide a usable weekday source independently of the cantonal camera
feed. The snapshot includes 15 permanent ACET motor-vehicle counters, of which
8 meet the coverage and direction-definition requirements in 2025. Temporary counters, bicycle counters
and sensors with unverified vehicle-class mappings are not admitted.

```bash
uv run -m scripts.download_fribourg_counts --counts-directory /path/to/traffic_counts --year 2025
```

Metadata are stored in `Fribourg/stations.json`; original hourly responses are in
`Fribourg/observations_2025/*.json.gz`. The stage accepts only the ACET `tCat0`
total category and pairs directions A/B on complete local dates. Every direction
must have 24 unique hourly observations. Missing or duplicate intervals invalidate
the day; missing observations are never replaced with zero. Weekday means exclude
weekends and Catholic public/customary holiday closures in Fribourg. At least 120
complete paired-direction weekdays across six months are required. All 8
qualified stations match the network within 30 metres.

The separate cantonal SMo camera feed was also inspected. Under these complete
interval and coverage rules, the investigated 2025 camera data did not qualify;
its gaps are not treated as zero traffic or filled from peak-hour estimates.

## Neuchâtel: weekday fields exist, current export unverified

The official [RT7 data dictionary](https://sitn.ne.ch/web/dictionnaire/routes/complete/RT7_trafic.pdf)
explicitly documents `TJMO`, `TJMODIR1` and `TJMODIR2` (working-day traffic).
However, that document describes data last updated in 2009, with 2011 metadata
and intranet distribution. A current public export with dated weekday values
and suitable counting locations has not been verified. Public all-days and
peak-hour layers are not substituted for weekday observations. Neuchâtel has
therefore not been added to the weekday target from this source.

## Direction-definition corrections, 2 December 2026

St. Gallen city channel numbers 1/2 are not universally opposing directions.
The city's official diagram URLs are retained in the delivered location parquet,
and descriptions are published in
[the city's repository](https://github.com/CityofStGallen/Motorisierter-Individualverkehr-MIV).
The registry in `cantons/saint_gallen.py` contains reviewed single-road
cross-sections. Stations 10903 (Singenberg), 10904 (Heiligkreuz) and 10931
(St. Jakob-Strasse) are corrected by including all active lane channels across
both diagram-defined directions. Their active 2024 channels are 1/2/3, 1/2/4,
and 1/2/3 respectively. Diagram channel 4 at 10903 is inactive in this delivery;
if it becomes active, its complete observations are required as well.

The remaining unreviewed junction/multi-approach stations are excluded, rather
than summing unrelated roads or choosing channels 1/2 arbitrarily. Any active
channel outside a reviewed station's channel groups also excludes that station
until reviewed. Fourteen of the previously retained 32 city stations are removed;
18 remain, including the three corrected multilane totals. There is no assumption
that a sum of all junction approaches is comparable to two opposite network links.
`city_channel_audit.csv` in the producer cache records inclusion and rejection.
The 76 published cantonal DWV stations are unchanged.

Fribourg requires two distinct, usable direction descriptions and positive
observations for both A/B on complete paired dates. Labels such as `x`, `-`,
missing labels or `2 sens` do not define two single-direction channels. This
removes 33240099 (Bonnesfontaines: unused B channel) and 41287481 (Louis-Braille:
both channels described as bidirectional) from the original ten retained stations.
The producer writes `excluded_direction_stations.csv` with reasons.

Filtering occurs in the canton producers, so comparisons and calibration targets
receive the same corrected dataset. Raw shared source deliveries remain intact.


## Reviewed Ticino and Thurgau junction matches

The canton modules define `STATION_OSM_OVERRIDES`, shared by `counts.target` and
the corresponding `counts.runs` stages. Each entry anchors a measured movement
to an OSM way, LV95 position and local travel angle. Current or historical OSM
provenance resolves regenerated network IDs; unresolved groups leave the entire
station unmatched rather than falling back to a different nearby road. Reference
counts remain unchanged, and the comparison sums each selected movement once.

- Ticino 1523 (Massagno): Via San Gottardo instead of Via Praccio.
- Ticino 2610 (Mendrisio): the A2 ramps to/from the north, rather than the mainline.
  These movements need not be parallel; the official 2025 report identifies them
  on page 242.
- Ticino 2517 (Manno): the main-road cross-section, excluding the turning connector.
- Thurgau 72201 (Kreuzlingen): the Paulistrasse approach to Blauhausplatz, rather
  than Seminarstrasse. Its two carriageways diverge near the roundabout and fail
  the generic matcher's strict opposite-angle threshold.

The 2026-12-16 audit independently reconstructed both directional weekday means
for all 100 retained Thurgau stations, using complete nonzero days and the same
weekend/holiday exclusions. Their sums reproduce the used observed totals to
numerical precision. There is no general factor-of-two correction to apply.
98 retained stations have one lane per direction, and two have three lanes
across the two directions; simulation links already contain their total flow.
Existing completed simulations retain their original calibration target files;
these corrections apply when targets are regenerated for future runs.
