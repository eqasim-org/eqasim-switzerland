"""Weekday motor traffic from the City of Fribourg's permanent ACET counters."""
import gzip
import json
import logging
from pathlib import Path

from dateutil.easter import easter
import geopandas as gpd
import numpy as np
import pandas as pd

from ..authorities import configure_counts, export_counts, validate_counts

logger = logging.getLogger("synpp")


def configure(context):
    configure_counts(context, "fribourg")


def execute(context):

    # Use complete paired-direction observations from the downloaded city delivery.

    year = context.config("analysis.counts.fribourg_year")
    counts = prepare_counts(Path(context.config("counts_path")) / "Fribourg", year)

    # Export weekday means without imputation or federal duplicate observations.

    return export_counts(context, "fribourg", counts)


def prepare_counts(root, year, *, minimum_days=120, minimum_months=6):
    root = Path(root)
    stations = json.loads((root / "stations.json").read_text())
    rows = []
    for station in stations:
        if station.get("station_type") != "permanent" or station.get("counter_type") != "acet":
            continue
        path = root / f"observations_{year}" / f"{station['id']}.json.gz"
        with gzip.open(path, "rt") as stream:
            observations = json.load(stream)
        if not observations:
            continue
        data = pd.DataFrame(observations)
        data["time"] = pd.to_datetime(data.timestamp, utc=True, format="ISO8601")
        data["value"] = pd.to_numeric(data.categories.map(
            lambda item: item.get("tCat0") if isinstance(item, dict) and set(item) == {"tCat0"} else np.nan), errors="coerce")
        local = data.time.dt.tz_convert("Europe/Zurich")
        data["date"] = local.dt.tz_localize(None).dt.normalize()
        data = data.loc[local.dt.year.eq(year) & data.direction.isin(["A", "B"])].copy()
        if data.empty:
            continue
        data["bad"] = (~np.isfinite(data.value) | data.value.lt(0)
                       | data.time.dt.minute.ne(0) | data.time.dt.second.ne(0)
                       | data.duplicated(["time", "direction"], keep=False))
        daily = data.groupby(["date", "direction"]).agg(total=("value", "sum"), hours=("time", "size"), bad=("bad", "any"))
        daily = daily.loc[daily.hours.eq(24) & ~daily.bad].total.unstack("direction").reindex(columns=["A", "B"]).dropna()
        daily = daily.sum(axis=1).rename("total").reset_index()
        daily = daily.loc[daily.total.gt(0)]
        workdays = daily.loc[daily.date.dt.dayofweek.lt(5) & ~daily.date.isin(public_holidays(year))]
        if len(workdays) < minimum_days or workdays.date.dt.month.nunique() < minimum_months:
            continue
        rows.append(dict(station_id=str(station["id"]), name=station["name"], year=year,
                         flow=float(daily.total.mean()), flow_w=float(workdays.total.mean()),
                         valid_weekdays=len(workdays), months=workdays.date.dt.month.nunique(),
                         valid_days=len(daily), first_date=str(workdays.date.min().date()),
                         last_date=str(workdays.date.max().date()), latitude=station["latitude"],
                         longitude=station["longitude"]))
    columns = ["station_id", "name", "year", "flow", "flow_w", "valid_weekdays", "months", "valid_days",
               "first_date", "last_date", "latitude", "longitude"]
    result = pd.DataFrame(rows, columns=columns)
    logger.info("Fribourg city: %d qualified weekday counters of %d permanent ACET sites.", len(result), len(stations))
    return gpd.GeoDataFrame(result, geometry=gpd.points_from_xy(result.longitude, result.latitude), crs=4326).to_crs(2056)


def public_holidays(year):
    # City of Fribourg: Catholic calendar plus customary weekday closures.
    dates = [pd.Timestamp(year, month, day) for month, day in
             [(1, 1), (1, 2), (8, 1), (8, 15), (11, 1), (12, 8), (12, 25), (12, 26)]]
    sunday = pd.Timestamp(easter(year))
    return dates + [sunday + pd.Timedelta(days=offset) for offset in [-2, 1, 39, 50, 60]]


def validate(context):
    year = context.config("analysis.counts.fribourg_year")
    root = Path(context.config("counts_path")) / "Fribourg"
    files = ["stations.json", *[str(path.relative_to(root)) for path in sorted((root / f"observations_{year}").glob("*.json.gz"))]]
    return validate_counts(context, "fribourg", files)
