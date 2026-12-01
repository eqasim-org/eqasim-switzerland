"""Published motor-vehicle weekday means (TFM) from the canton of Ticino."""
from pathlib import Path
import geopandas as gpd
import pandas as pd
from ..authorities import configure_counts, export_counts, validate_counts


def configure(context):
    configure_counts(context, "ticino")


def execute(context):

    # Read the offline transcription of the official annual report and WFS locations.

    year = context.config("analysis.counts.ticino_year")
    counts = prepare_ticino_counts(Path(context.config("counts_path")) / "Ticino", year)

    # Exclude federal duplicates and export counts for analysis and calibration.

    return export_counts(context, "ticino", counts)


def prepare_ticino_counts(directory, year):
    data = pd.read_csv(Path(directory) / f"annual_counts_{year}.csv", dtype={"station_id": str})
    data = data.loc[data.year.eq(year) & data.days_in_operation.ge(180)].copy()
    data = data.dropna(subset=["x", "y", "flow", "flow_w"])
    return gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.x, data.y), crs=2056)


def validate(context):
    year = context.config("analysis.counts.ticino_year")
    return validate_counts(context, "ticino", [f"annual_counts_{year}.csv"])
