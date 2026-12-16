"""Average weekday motor traffic from Thurgau's validated hourly observations."""
import logging
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd

logger = logging.getLogger("synpp")


# Paulistrasse approach: the two carriageways diverge near the roundabout.
# A strict opposite-angle search selected Seminarstrasse instead. Anchor both
# measured directions by OSM/geometry so regenerated link IDs remain irrelevant.
STATION_OSM_OVERRIDES = {
    "thurgau:72201": [
        dict(group="paulistrasse_in", osm_id="926133387", direction=1,
             x=2731111.795, y=1278437.994, angle=88.557),
        dict(group="paulistrasse_out", osm_id="770982795", direction=2,
             x=2731109.599, y=1278438.506, angle=-109.264),
    ],
}


def configure(context):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))
    context.config("analysis.counts.thurgau_year", default=2025)
    context.stage("analysis.counts.cantons.ch")


def execute(context):

    # Aggregate complete days, excluding weekends and cantonal public holidays.

    year = context.config("analysis.counts.thurgau_year")
    counts = prepare_thurgau_counts(Path(context.config("counts_path")) / "Thurgau", year)

    # Export qualified station means without duplicating federal counters.

    return export_counts(context, counts)


def prepare_thurgau_counts(directory, year, *, minimum_days=120, minimum_months=6):
    columns = ["code", "name", "richtung", "spur_code", "datum", "stunde", "anzahl", "koordinaten"]
    data = pd.read_csv(Path(directory) / f"{year}_data.csv.gz", encoding="cp1252", usecols=columns,
                       dtype={"code": str, "spur_code": str})
    data["datum"] = pd.to_datetime(data.datum)
    data = data.loc[data.datum.dt.year.eq(year)].copy()
    data["lane"] = data.richtung.astype(str) + ":" + data.spur_code.astype(str)
    slots = data.groupby("code").lane.nunique()
    directions = data.groupby("code").richtung.nunique()
    coordinates = data.groupby("code").koordinaten.nunique()
    names = data.groupby("code")["name"].first()
    parking = names.str.contains(r"Parkhaus|Parkplatz|Tiefgarage|Einstellhalle", case=False, na=False)
    parallel_paths = data.groupby("code").richtung.agg(
        lambda values: set(values.dropna().str.strip().str.lower()) == {"kreisel", "bypass"})
    numeric = data[["stunde", "anzahl"]].apply(pd.to_numeric, errors="coerce")
    data["stunde"], data["anzahl"] = numeric.stunde, numeric.anzahl
    data["bad"] = (~np.isfinite(numeric).all(axis=1) | numeric.anzahl.lt(0)
                   | ~numeric.stunde.isin(range(24))
                   | data.duplicated(["code", "lane", "datum", "stunde"], keep=False))
    daily = data.groupby(["code", "datum"], as_index=False).agg(
        total=("anzahl", "sum"), records=("anzahl", "size"), bad=("bad", "any"))
    daily = daily.loc[~daily.bad & daily.records.eq(daily.code.map(slots) * 24) & daily.total.gt(0)].copy()
    holidays = pd.to_datetime(pd.read_csv(Path(directory) / f"holidays_{year}.csv").date)
    workdays = daily.loc[daily.datum.dt.dayofweek.lt(5) & ~daily.datum.isin(holidays)].copy()
    workdays["month"] = workdays.datum.dt.month
    weekdays = workdays.groupby("code").agg(flow_w=("total", "mean"), valid_weekdays=("total", "size"),
                                            months=("month", "nunique"))
    all_days = daily.groupby("code").agg(flow=("total", "mean"), valid_days=("total", "size"))
    summary = weekdays.join(all_days)
    summary = summary.loc[summary.valid_weekdays.ge(minimum_days) & summary.months.ge(minimum_months)
                          & directions.reindex(summary.index).eq(2) & coordinates.reindex(summary.index).eq(1)
                          & ~parking.reindex(summary.index) & ~parallel_paths.reindex(summary.index)]
    metadata = data.drop_duplicates("code").set_index("code")[["name", "koordinaten"]]
    summary = summary.join(metadata).reset_index().rename(columns={"code": "station_id"})
    xy = summary.koordinaten.str.split(",", expand=True).reindex(columns=range(2)).apply(pd.to_numeric, errors="coerce")
    valid = xy[0].between(-90, 90) & xy[1].between(-180, 180)
    summary = summary.loc[valid].copy()
    summary["year"] = year
    logger.info("Thurgau: %d/%d stations have complete two-direction weekday coverage (at least %d days / %d months).",
                len(summary), data.code.nunique(), minimum_days, minimum_months)
    return gpd.GeoDataFrame(summary, geometry=gpd.points_from_xy(xy.loc[valid, 1], xy.loc[valid, 0]), crs=4326).to_crs(2056)


def validate(context):
    year = context.config("analysis.counts.thurgau_year")
    root = Path(context.config("counts_path")) / "Thurgau"
    return [(path.stat().st_size, path.stat().st_mtime_ns)
            for path in [root / f"{year}_data.csv.gz", root / f"holidays_{year}.csv"]]


def export_counts(context, counts):
    """Export valid counts after removing this canton's federal duplicates."""
    city = 'thurgau'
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
