"""Weekday motor traffic from the City of Fribourg's permanent ACET counters."""
import gzip
import json
import logging
import re
from pathlib import Path

from dateutil.easter import easter
import geopandas as gpd
import numpy as np
import pandas as pd


logger = logging.getLogger("synpp")


def configure(context):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))
    context.config("analysis.counts.fribourg_year", default=2025)
    context.stage("analysis.counts.cantons.ch")


def execute(context):

    # Use complete paired-direction observations from the downloaded city delivery.

    year = context.config("analysis.counts.fribourg_year")
    counts = prepare_counts(Path(context.config("counts_path")) / "Fribourg", year,
                            audit_path=Path(context.path()) / "excluded_direction_stations.csv")

    # Export weekday means without imputation or federal duplicate observations.

    return export_counts(context, counts)


def prepare_counts(root, year, *, minimum_days=120, minimum_months=6, audit_path=None):
    root = Path(root)
    stations = json.loads((root / "stations.json").read_text())
    rows, excluded = [], []
    for station in stations:
        if station.get("station_type") != "permanent" or station.get("counter_type") != "acet":
            continue
        labels = [str(station.get(key) or "").strip().casefold() for key in ("direction_a", "direction_b")]
        if (any(label in {"", "x", "-", "none", "nan"} or re.search(r"\b(?:2|deux)\s*sens\b", label)
                for label in labels) or labels[0] == labels[1]):
            excluded.append(dict(station_id=station["id"], name=station["name"],
                                 reason="Metadata do not describe two distinct single-direction channels"))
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
        if daily.empty or not daily[["A", "B"]].sum().gt(0).all():
            excluded.append(dict(station_id=station["id"], name=station["name"],
                                 reason="No positive observations in both directions on complete paired days"))
            continue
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
    if audit_path is not None:
        pd.DataFrame(excluded, columns=["station_id", "name", "reason"]).to_csv(audit_path, index=False)
    logger.info("Fribourg: excluded %d counters with unverified or unusable direction definitions.", len(excluded))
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
    return [(str(path), path.stat().st_size, path.stat().st_mtime_ns)
            for path in [root / name for name in files]]


def export_counts(context, counts):
    """Export valid counts after removing this canton's federal duplicates."""
    city = 'fribourg'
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
