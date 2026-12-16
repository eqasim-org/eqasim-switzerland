"""Published motor-vehicle weekday means (TFM) from the canton of Ticino."""
import logging
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np


logger = logging.getLogger("synpp")


# Audited physical cross-sections (LV95), resolved by OSM provenance and direction.
# 1523: Via San Gottardo, not Via Praccio; 2610: ramps to/from north, not A2.
# 2517: main-road cross-section, excluding the parallel turning connector.
STATION_OSM_OVERRIDES = {
    "ticino:1523": [
        dict(group="san_gottardo_northwest", osm_id="1161041699", direction=1,
             x=2716650.017, y=1096853.846, angle=157.022),
        dict(group="san_gottardo_southeast", osm_id="1161041699", direction=2,
             x=2716650.017, y=1096853.846, angle=-22.978),
    ],
    "ticino:2610": [
        dict(group="from_north_exit", osm_id="43691916", direction=2,
             x=2719380.344, y=1081467.091, angle=-145.779),
        dict(group="to_north_entry", osm_id="8066640", direction=1,
             x=2719481.623, y=1081438.635, angle=65.667),
    ],
    "ticino:2517": [
        dict(group="north_approach_in", osm_id="7992862", direction=1,
             x=2714705.212, y=1098679.637, angle=-119.929),
        dict(group="north_approach_out", osm_id="975670132", direction=2,
             x=2714713.464, y=1098675.137, angle=59.871),
    ],
}


def configure(context):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))
    context.config("analysis.counts.ticino_year", default=2025)
    context.stage("analysis.counts.cantons.ch")


def execute(context):

    # Read the offline transcription of the official annual report and WFS locations.

    year = context.config("analysis.counts.ticino_year")
    counts = prepare_ticino_counts(Path(context.config("counts_path")) / "Ticino", year)

    # Exclude federal duplicates and export counts for analysis and calibration.

    return export_counts(context, counts)


def prepare_ticino_counts(directory, year):
    data = pd.read_csv(Path(directory) / f"annual_counts_{year}.csv", dtype={"station_id": str})
    data = data.loc[data.year.eq(year) & data.days_in_operation.ge(180)].copy()
    data = data.dropna(subset=["x", "y", "flow", "flow_w"])
    return gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.x, data.y), crs=2056)


def validate(context):
    year = context.config("analysis.counts.ticino_year")
    root = Path(context.config("counts_path")) / "Ticino"
    stat = (root / f"annual_counts_{year}.csv").stat()
    return (stat.st_size, stat.st_mtime_ns)


def export_counts(context, counts):
    """Export valid counts after removing this canton's federal duplicates."""
    city = 'ticino'
    counts = counts.copy()
    valid = np.isfinite(counts[["flow", "flow_w"]]).all(axis=1) & counts.flow_w.gt(0) & counts.flow.gt(0)
    counts = counts.loc[valid & counts.geometry.notna() & ~counts.geometry.is_empty].copy()
    station_file, _, _ = context.stage("analysis.counts.cantons.ch")
    federal = pd.read_excel(station_file, skiprows=10)
    federal.columns = [str(column).split()[1] for column in federal.columns]
    xy = federal[["Ost", "Nord"]].apply(pd.to_numeric, errors="coerce")
    geometry = gpd.GeoSeries(gpd.points_from_xy(xy.Ost, xy.Nord), crs=2056)
    overlapping, _ = geometry.sindex.query(counts.to_crs(2056).geometry, predicate="dwithin", distance=10)
    duplicate = np.zeros(len(counts), dtype=bool)
    duplicate[overlapping] = True
    # Ticino's N_USTRA is the same official federal station identifier.
    federal_ids = pd.to_numeric(federal["Numéro"], errors="coerce").dropna().astype(int)
    duplicate |= pd.to_numeric(counts.station_id, errors="coerce").isin(federal_ids).to_numpy()
    counts.loc[duplicate].drop(columns="geometry").to_csv(Path(context.path()) / "federal_duplicates.csv", index=False)
    logger.info("%s: %d usable weekday stations; %d already covered by ASTRA.", city, len(counts), duplicate.sum())
    counts = counts.loc[~duplicate].copy()
    counts["id"] = city + ":" + counts.station_id.astype(str)
    if not counts.id.is_unique:
        raise ValueError(f"{city} has duplicate station IDs for the selected year")
    output = Path(context.path()) / "processed_data.gpkg"
    counts.to_file(output, driver="GPKG")
    counts.drop(columns="geometry").to_csv(Path(context.path()) / "processed_daily_counts.csv", index=False)
    return str(output)
