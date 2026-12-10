"""Weekday counts from St. Gallen city observations and cantonal DWV reports."""
import hashlib
import logging
from pathlib import Path

from dateutil.easter import easter
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import contextily as ctx

logger = logging.getLogger("synpp")
MATCH_RADIUS_M = 15

# Verified against the city's official station diagrams. Each tuple is one
# direction of ONE road cross-section, not the total of a junction's approaches.
CITY_CHANNEL_GROUPS = {
    **{station: ((1,), (2,)) for station in (
        "10905", "10907", "10908", "10920", "10929", "10930", "10934", "10936",
        "10937", "10942", "10944", "10999", "11050", "11077", "11148", "11252", "11253",
    )},
    "10903": ((1, 2), (3, 4)),  # Singenberg: channel 4 is inactive in the 2024 delivery.
    "10904": ((1, 2), (4,)),    # Heiligkreuz: two inbound lanes, one outbound lane.
    "10931": ((1, 2), (3,)),    # St. Jakob-Strasse: two lanes opposed to one lane.
}


def configure(context):
    context.config("data_path")
    context.config("counts_path", default=str(Path(context.config("data_path")) / "traffic_counts"))
    context.config("analysis.counts.saint_gallen_year", default=2024)
    context.config("analysis.counts.saint_gallen_canton_year", default=2025)
    context.stage("analysis.counts.cantons.ch")


def execute(context):

    # Combine city observations with the published cantonal weekday means.

    root = Path(context.config("counts_path")) / "Saint-gallen"
    year = context.config("analysis.counts.saint_gallen_year")
    city = prepare_city_counts(root, year, audit_path=Path(context.path()) / "city_channel_audit.csv")
    canton = prepare_cantonal_counts(root, context.config("analysis.counts.saint_gallen_canton_year"))
    counts = combine_counts(city, canton)

    # Export the same station identifiers plus separate all-days and weekday means.

    counts["station_id"] = counts.objectid.astype(str)
    output = export_counts(context, counts)
    counts = gpd.read_file(output)
    if not counts.empty:
        figure, axis = plt.subplots(figsize=(10, 10))
        counts.plot(ax=axis, color="red", markersize=5)
        ctx.add_basemap(axis, source=ctx.providers.OpenStreetMap.Mapnik, crs=counts.crs)
        axis.set_axis_off()
        figure.savefig(Path(context.path()) / "fig.png", dpi=200)
        plt.close(figure)
    return str(output)


def prepare_city_counts(root, year, *, minimum_days=120, minimum_months=6, audit_path=None):
    root = Path(root)
    data = pd.read_parquet(root / "verkehrszahlung-miv-stadt-stgallen.parquet")
    data["datum"] = pd.to_datetime(data.datum)
    data["ri"] = pd.to_numeric(data.ri, errors="coerce")
    data = data.loc[data.datum.dt.year.eq(year)].copy()
    data["ort_id"] = data.ort_id.astype(str)

    # Use only diagram-verified cross-sections, with both directions represented.

    positive = data.loc[data.tagestotal.gt(0)]
    active = positive.groupby("ort_id").ri.agg(lambda values: set(values.dropna().astype(int)))
    expected = {}
    audit = []
    for station, channels in active.items():
        directions = CITY_CHANNEL_GROUPS.get(station)
        allowed = set().union(*map(set, directions)) if directions else set()
        eligible = (directions is not None and channels.issubset(allowed)
                    and all(channels.intersection(direction) for direction in directions))
        if eligible:
            expected[station] = channels
        audit.append(dict(station_id=station, active_channels=",".join(map(str, sorted(channels))),
                          included=eligible,
                          reason="Verified cross-section" if eligible else
                          "Unreviewed/junction channels or channel layout differs from official diagram"))
    data = data.loc[data.ort_id.isin(expected)].copy()
    data = data.loc[[row.ri in expected[row.ort_id] for row in data.itertuples()]]

    # Sum only dates with a complete record for EVERY active lane channel.

    hours = data[[str(hour) for hour in range(1, 25)]]
    valid = (np.isfinite(hours).all(axis=1) & hours.ge(0).all(axis=1)
             & np.isfinite(data.tagestotal) & data.tagestotal.ge(0))
    duplicate = data.duplicated(["ort_id", "datum", "ri"], keep=False)
    data = data.loc[valid & ~duplicate].copy()
    data["weekday"] = data.kennzahl.str.contains(r"\bDWV\b", na=False)
    daily = data.groupby(["ort_id", "datum"], as_index=False).agg(
        total=("tagestotal", "sum"), channels=("ri", "nunique"), weekday=("weekday", "all"))
    daily = daily.loc[daily.channels.eq(daily.ort_id.map({station: len(channels) for station, channels in expected.items()}))]
    daily = daily.loc[daily.total.gt(0)].copy()
    workdays = daily.loc[daily.weekday & daily.datum.dt.dayofweek.lt(5)
                         & ~daily.datum.isin(public_holidays(year))].copy()
    workdays["month"] = workdays.datum.dt.month
    summary = workdays.groupby("ort_id").agg(flow_w=("total", "mean"), valid_weekdays=("total", "size"),
                                            months=("month", "nunique"))
    summary = summary.loc[summary.valid_weekdays.ge(minimum_days) & summary.months.ge(minimum_months)]
    summary = summary.join(daily.groupby("ort_id").total.mean().rename("flow")).reset_index()
    locations = pd.read_parquet(root / "detailplane-und-geokoordinaten-miv-zahlstellen-stadt-stgallen.parquet")
    locations["ort_id"] = locations.ort_id.astype(str)
    summary = summary.merge(locations[["ort_id", "bezeichnung", "lv95_ost", "lv95_nord"]], on="ort_id", validate="one_to_one")
    summary = summary.dropna(subset=["lv95_ost", "lv95_nord"])
    summary["year"] = year
    summary = summary.rename(columns={"ort_id": "objectid", "bezeichnung": "name"})
    summary["channel_ids"] = summary.objectid.map(lambda station: ",".join(map(str, sorted(expected[station]))))
    retained = set(summary.objectid)
    for entry in audit:
        if entry["included"] and entry["station_id"] not in retained:
            entry.update(included=False, reason="Insufficient complete weekday coverage or missing location")
    if audit_path is not None:
        pd.DataFrame(audit).to_csv(audit_path, index=False)
    logger.info("St. Gallen city: %d stations have paired-direction weekday coverage in %d.", len(summary), year)
    return gpd.GeoDataFrame(summary, geometry=gpd.points_from_xy(summary.lv95_ost, summary.lv95_nord), crs=2056)


def prepare_cantonal_counts(root, year):
    data = pd.read_csv(Path(root) / f"cantonal_counts_{year}.csv", dtype={"station_id": str})
    valid = (data.year.eq(year) & data.days_in_operation.ge(180)
             & np.isfinite(data[["x", "y", "flow", "flow_w", "flow_w_r1", "flow_w_r2"]]).all(axis=1)
             & data.flow.gt(0) & data.flow_w.gt(0) & data.flow_w_r1.gt(0) & data.flow_w_r2.gt(0)
             & (data.flow_w - data.flow_w_r1 - data.flow_w_r2).abs().le(2))
    data = data.loc[valid].copy()
    data["objectid"] = "sg_canton:" + data.station_id
    logger.info("St. Gallen canton: %d qualified published DWV stations in %d.", len(data), year)
    return gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.x, data.y), crs=2056)


def combine_counts(city, canton):
    city = city.copy()
    city["source"] = "St. Gallen city daily observations"
    canton = canton.copy()
    canton["source"] = "St. Gallen canton published DWV"
    overlap, _ = canton.sindex.query(city.geometry, predicate="dwithin", distance=10)
    keep = np.ones(len(city), dtype=bool)
    keep[overlap] = False
    logger.info("St. Gallen: excluded %d city observations within 10 m of cantonal stations.", (~keep).sum())
    return gpd.GeoDataFrame(pd.concat([city.iloc[keep], canton], ignore_index=True), geometry="geometry", crs=2056)


def public_holidays(year):
    # Statutory public holidays under St. Gallen's RLG (sGS 552.1, Art. 2).
    dates = [pd.Timestamp(year, month, day) for month, day in [(1, 1), (8, 1), (11, 1), (12, 25), (12, 26)]]
    sunday = pd.Timestamp(easter(year))
    return dates + [sunday + pd.Timedelta(days=offset) for offset in [-2, 1, 39, 50]]


def validate(context):
    root = Path(context.config("counts_path")) / "Saint-gallen"
    digest = hashlib.sha256()
    files = [*sorted(root.glob("*.parquet")), root / f"cantonal_counts_{context.config('analysis.counts.saint_gallen_canton_year')}.csv"]
    for path in files:
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def export_counts(context, counts):
    """Export valid counts after removing this canton's federal duplicates."""
    city = 'saint_gallen'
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
