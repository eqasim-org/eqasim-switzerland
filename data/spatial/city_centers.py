"""Identify functional city centres from full-resolution STATPOP and STATENT."""
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
from scipy import ndimage
import shapely

logger = logging.getLogger("synpp")

CRS = "EPSG:2056"
SWISSTOPO_TILES = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{x}/{y}.jpeg"
MAX_GRID_CELLS = 25_000_000
PUBLIC_BUSINESS_PREFIXES = ("47", "55", "56", "90", "91", "93", "95", "96")
EXCLUDED_RETAIL_PREFIXES = ("473", "479")
METRICS = ("population", "jobs_fte", "public_businesses")
SCORE_COLORS = {1: "#f2ce77", 2: "#ef8a3b", 3: "#b2182b"}
SCORE_LABELS = {1: "Small", 2: "Medium", 3: "Large"}
OUTPUT_COLUMNS = {
    "center_id": "str", "name": "str", "municipality_id": "int64", "municipality_name": "str",
    "score": "int64", "activity_index": "float64",
    "businesses_per_km2": "float64", "jobs_per_km2": "float64",
    "area_km2": "float64", "population": "int64", "jobs_fte": "float64", "public_businesses": "int64",
    "peak_x": "float64", "peak_y": "float64", "peak_jobs_per_km2": "float64",
    "peak_population_per_km2": "float64", "peak_businesses_per_km2": "float64",
}


def configure(context):
    context.stage("data.statpop.persons")
    context.stage("data.statent.statent")
    context.stage("data.spatial.municipalities")
    context.config("city_centers.grid_size_m", 100.)
    context.config("city_centers.smoothing_m", 200.)
    context.config("city_centers.min_jobs_per_km2", 8000.)
    context.config("city_centers.min_population_per_km2", 1500.)
    context.config("city_centers.min_businesses_per_km2", 100.)
    context.config("city_centers.growth_ratio", .5)
    context.config("city_centers.min_area_km2", .2)
    context.config("city_centers.min_businesses", 20)
    context.config("city_centers.max_hole_area_km2", .25)
    context.config("city_centers.boundary_smoothing_m", 50.)
    context.config("city_centers.score_medium_threshold", 2000.)
    context.config("city_centers.score_large_threshold", 5000.)


def execute(context):

    # Read complete observed inputs, independently of the synthetic sample.

    persons = context.stage("data.statpop.persons")
    establishments = context.stage("data.statent.statent")
    municipalities, _ = context.stage("data.spatial.municipalities")
    settings = CenterSettings(
        grid_size_m=context.config("city_centers.grid_size_m"),
        smoothing_m=context.config("city_centers.smoothing_m"),
        min_jobs_per_km2=context.config("city_centers.min_jobs_per_km2"),
        min_population_per_km2=context.config("city_centers.min_population_per_km2"),
        min_businesses_per_km2=context.config("city_centers.min_businesses_per_km2"),
        growth_ratio=context.config("city_centers.growth_ratio"),
        min_area_km2=context.config("city_centers.min_area_km2"),
        min_businesses=context.config("city_centers.min_businesses"),
        max_hole_area_km2=context.config("city_centers.max_hole_area_km2"),
        boundary_smoothing_m=context.config("city_centers.boundary_smoothing_m"),
        score_medium_threshold=context.config("city_centers.score_medium_threshold"),
        score_large_threshold=context.config("city_centers.score_large_threshold"),
    )

    # Detect dense mixed-use cores; municipalities supply names, not boundaries.

    centers, summary = build_centers(persons, establishments, municipalities, settings)
    logger.info("Detected %d city centres covering %.2f km² from %d residents and %d establishments",
                len(centers), centers["area_km2"].sum(), summary["residents"], summary["establishments"])
    logger.info("City-centre activity scores: %s", summary["scores"]["centers_per_score"])

    # Publish named polygons and the settings/evidence needed to review them.

    directory = Path(context.path())
    path = directory / "city_centers.gpkg"
    centers.to_file(path, layer="city_centers", driver="GPKG", index=False)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_map(centers, directory / "city_centers.html")

    # Return the GeoPackage path for downstream routing stages.

    return str(path)


@dataclass(frozen=True)
class CenterSettings:
    grid_size_m: float
    smoothing_m: float
    min_jobs_per_km2: float
    min_population_per_km2: float
    min_businesses_per_km2: float
    growth_ratio: float
    min_area_km2: float
    min_businesses: int
    max_hole_area_km2: float
    boundary_smoothing_m: float
    score_medium_threshold: float
    score_large_threshold: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            optional = name in ("max_hole_area_km2", "boundary_smoothing_m")
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
                    or value < 0 or (value == 0 and not optional)):
                condition = "nonnegative" if optional else "positive"
                raise ValueError(f"city_centers.{name} must be finite and {condition}")
        if self.growth_ratio > 1:
            raise ValueError("city_centers.growth_ratio must be at most one")
        if not isinstance(self.min_businesses, int):
            raise ValueError("city_centers.min_businesses must be an integer")
        if self.score_medium_threshold >= self.score_large_threshold:
            raise ValueError("city_centers.score_medium_threshold must be below city_centers.score_large_threshold")


def build_centers(persons, establishments, municipalities, settings):
    """Return inferred polygons plus provenance; never mutate upstream frames."""
    municipalities = municipalities.loc[municipalities["municipality_id"] > 0,
        ["municipality_id", "municipality_name", "geometry"]].to_crs(CRS).copy()
    municipalities = municipalities.loc[~municipalities.geometry.is_empty & municipalities.geometry.notna()]
    if municipalities.empty:
        raise ValueError("City-centre detection requires Swiss municipality geometries")
    municipalities = municipalities.dissolve(by="municipality_id", as_index=False)
    bounds = municipalities.total_bounds
    cells, inputs = aggregate_cells(persons, establishments, bounds, settings.grid_size_m)
    centers = detect_centers(cells, municipalities, settings)
    summary = {
        "method": "statpop_statent_density", "official_boundary": False, "crs": CRS,
        "coverage": "Switzerland; external-population regions are not inferred",
        "population": "Permanent population, primary residence, valid non-administrative coordinates",
        "employment": "STATENT FTE; employee headcount used only where FTE is missing",
        "public_business_noga_prefixes": list(PUBLIC_BUSINESS_PREFIXES),
        "excluded_retail_noga_prefixes": list(EXCLUDED_RETAIL_PREFIXES),
        "smoothing": "Gaussian standard deviation in metres; densities per km²",
        "boundary": "Connected low-threshold cells containing a high-threshold seed; one-cell gap closing, bounded hole filling and topology-preserving simplification",
        "naming": "Municipality at the strongest core cell; polygons may cross municipal boundaries",
        "settings": asdict(settings), **inputs, "occupied_cells": cells.height,
        "centers": len(centers), "area_km2": float(centers["area_km2"].sum()),
        "scores": {
            "formula": "sqrt(public_businesses * jobs_fte / area_km2)",
            "meaning": "Activity-based routing multiplier; descriptive classes, not measured traffic-flow ratios",
            "medium_threshold": settings.score_medium_threshold,
            "large_threshold": settings.score_large_threshold,
            "centers_per_score": {str(score): int((centers["score"] == score).sum()) for score in SCORE_LABELS},
        },
    }
    return centers, summary


def frame_columns(frame, required, optional=()):
    columns = list(frame.columns)
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"City-centre input is missing columns: {sorted(missing)}")
    names = list(required) + [name for name in optional if name in columns]
    return frame.select(names) if isinstance(frame, pl.DataFrame) else pl.from_pandas(frame[names])


def valid_coordinates(x, y, bounds):
    return (pl.col(x).is_finite() & pl.col(y).is_finite()
            & pl.col(x).is_between(bounds[0], bounds[2]) & pl.col(y).is_between(bounds[1], bounds[3]))


def aggregate_cells(persons, establishments, bounds, size):
    """Aggregate observed counts before allocating any dense spatial arrays."""
    population = frame_columns(persons, ("home_x", "home_y"),
        ("population_type", "type_of_residence", "collective_housing_resident"))
    mask = valid_coordinates("home_x", "home_y", bounds)
    for column, value in (("population_type", 1), ("type_of_residence", 1)):
        if column in population.columns:
            mask &= pl.col(column) == value
    if "collective_housing_resident" in population.columns:
        # This raw-stage flag denotes missing/administrative-centre geocodes.
        mask &= ~pl.col("collective_housing_resident").fill_null(False)
    population = population.filter(mask.fill_null(False))
    residents = population.height
    population = population.group_by(
        (pl.col("home_x") / size).floor().cast(pl.Int32).alias("ix"),
        (pl.col("home_y") / size).floor().cast(pl.Int32).alias("iy"),
    ).agg(pl.len().cast(pl.Float64).alias("population"))

    business = frame_columns(establishments, ("x", "y", "noga", "number_employees"),
        ("number_employees_fte", "enterprise_id", "statent_year"))
    years = sorted(business["statent_year"].drop_nulls().unique().cast(pl.Int64).to_list()) if "statent_year" in business.columns else []
    if "enterprise_id" in business.columns:
        if business["enterprise_id"].is_null().any() or business["enterprise_id"].n_unique() != business.height:
            raise ValueError("STATENT requires unique, nonnull establishment IDs for centre detection")
    fte = pl.col("number_employees_fte").cast(pl.Float64) if "number_employees_fte" in business.columns else pl.lit(None, dtype=pl.Float64)
    jobs = pl.when(fte.is_finite()).then(fte).otherwise(pl.col("number_employees").cast(pl.Float64))
    noga = pl.col("noga").cast(pl.String).str.strip_chars()
    public = pl.any_horizontal(noga.str.starts_with(prefix) for prefix in PUBLIC_BUSINESS_PREFIXES)
    excluded = pl.any_horizontal(noga.str.starts_with(prefix) for prefix in EXCLUDED_RETAIL_PREFIXES)
    business = business.with_columns(jobs.alias("jobs_fte"),
        (public & ~excluded).fill_null(False).cast(pl.Float64).alias("public_businesses"))
    business = business.filter((valid_coordinates("x", "y", bounds)
                               & pl.col("jobs_fte").is_finite() & (pl.col("jobs_fte") >= 0)).fill_null(False))
    business_count = business.height
    jobs_total = float(business["jobs_fte"].sum())
    public_total = int(business["public_businesses"].sum())
    business = business.group_by(
        (pl.col("x") / size).floor().cast(pl.Int32).alias("ix"),
        (pl.col("y") / size).floor().cast(pl.Int32).alias("iy"),
    ).agg(pl.col("jobs_fte", "public_businesses").sum())
    cells = population.join(business, on=["ix", "iy"], how="full", coalesce=True).fill_null(0).sort("iy", "ix")
    return cells, {"residents": residents, "excluded_person_rows": len(persons) - residents,
                   "establishments": business_count, "excluded_establishment_rows": len(establishments) - business_count,
                   "jobs_fte": jobs_total, "public_businesses": public_total, "statent_years": years}


def empty_centers():
    return gpd.GeoDataFrame({name: np.array([], dtype=dtype) for name, dtype in OUTPUT_COLUMNS.items()},
                            geometry=gpd.GeoSeries([], crs=CRS), crs=CRS)


def detect_centers(cells, municipalities, settings):
    """Grow compact mixed-use components around strong density seeds."""
    if cells.is_empty():
        return empty_centers()
    size = settings.grid_size_m
    padding = int(np.ceil(4 * settings.smoothing_m / size)) + 1
    origin = cells.select("ix", "iy").min().row(0)
    x = cells["ix"].to_numpy() - origin[0] + padding
    y = cells["iy"].to_numpy() - origin[1] + padding
    shape = (int(y.max()) + padding + 1, int(x.max()) + padding + 1)
    if np.prod(shape, dtype=np.int64) > MAX_GRID_CELLS:
        raise ValueError("City-centre raster exceeds 25 million cells; increase city_centers.grid_size_m")
    densities = {}
    seed, growth = np.ones(shape, dtype=bool), np.ones(shape, dtype=bool)
    thresholds = (settings.min_population_per_km2, settings.min_jobs_per_km2, settings.min_businesses_per_km2)
    for metric, threshold in zip(METRICS, thresholds):
        values = np.zeros(shape, dtype=np.float32)
        values[y, x] = cells[metric].to_numpy()
        ndimage.gaussian_filter(values, settings.smoothing_m / size, output=values, mode="constant")
        values *= 1e6 / size**2
        densities[metric] = values
        seed &= values >= threshold
        growth &= values >= threshold * settings.growth_ratio
    if not seed.any():
        return empty_centers()
    connectivity = ndimage.generate_binary_structure(2, 1)
    mask = ndimage.binary_propagation(seed, structure=connectivity, mask=growth)
    mask |= ndimage.binary_closing(mask, structure=connectivity)
    mask = fill_small_holes(mask, size, settings.max_hole_area_km2)
    labels, count = ndimage.label(mask, structure=connectivity)
    areas = np.bincount(labels.ravel(), minlength=count + 1) * size**2 / 1e6
    totals = {metric: np.bincount(labels[y, x], weights=cells[metric].to_numpy(), minlength=count + 1)
              for metric in METRICS}
    eligible = (areas >= settings.min_area_km2) & (totals["public_businesses"] >= settings.min_businesses)
    eligible[0] = False
    if not eligible.any():
        return empty_centers()

    # Polygonize only surviving cells; avoid a national vector grid or a hull.

    boundary = municipalities.geometry.union_all()
    rows = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if not eligible[index]:
            continue
        yy, xx = np.nonzero(labels[slices] == index)
        xx, yy = xx + slices[1].start, yy + slices[0].start
        west, south = (xx + origin[0] - padding) * size, (yy + origin[1] - padding) * size
        geometry = shapely.coverage_union_all(shapely.box(west, south, west + size, south + size))
        if settings.boundary_smoothing_m:
            geometry = geometry.simplify(settings.boundary_smoothing_m, preserve_topology=True)
        geometry = geometry.intersection(boundary).buffer(0)
        area = geometry.area / 1e6
        if area < settings.min_area_km2:
            continue
        score = np.where(seed[yy, xx], densities["jobs_fte"][yy, xx] * densities["public_businesses"][yy, xx], -1.)
        peak = int(np.argmax(score))
        px, py = west[peak] + size / 2, south[peak] + size / 2
        rows.append({"center_id": f"cc_{int(west[peak])}_{int(south[peak])}",
                     "area_km2": area, "population": int(totals["population"][index]),
                     "jobs_fte": float(totals["jobs_fte"][index]), "public_businesses": int(totals["public_businesses"][index]),
                     "peak_x": px, "peak_y": py, "peak_jobs_per_km2": float(densities["jobs_fte"][yy[peak], xx[peak]]),
                     "peak_population_per_km2": float(densities["population"][yy[peak], xx[peak]]),
                     "peak_businesses_per_km2": float(densities["public_businesses"][yy[peak], xx[peak]]),
                     "geometry": geometry})
    if not rows:
        return empty_centers()
    centers = name_centers(gpd.GeoDataFrame(rows, crs=CRS), municipalities)
    return score_centers(centers, settings)


def score_centers(centers, settings):
    """Combine centre size and activity density using fixed, sample-independent cutoffs."""
    centers = centers.copy()
    centers["businesses_per_km2"] = centers["public_businesses"] / centers["area_km2"]
    centers["jobs_per_km2"] = centers["jobs_fte"] / centers["area_km2"]
    centers["activity_index"] = np.sqrt(centers["public_businesses"] * centers["jobs_per_km2"])
    centers["score"] = 1 + np.searchsorted(
        [settings.score_medium_threshold, settings.score_large_threshold], centers["activity_index"], side="right")
    return centers[list(OUTPUT_COLUMNS) + ["geometry"]].astype(OUTPUT_COLUMNS)


def fill_small_holes(mask, grid_size_m, max_area_km2):
    """Fill enclosed parks/junctions without expanding into open exterior gaps."""
    if max_area_km2 == 0:
        return mask
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, count = ndimage.label(holes)
    if not count:
        return mask
    area = np.bincount(labels.ravel(), minlength=count + 1) * grid_size_m**2 / 1e6
    fill = area <= max_area_km2
    fill[0] = False
    return mask | fill[labels]


def write_map(centers, path):
    """Publish a review map using the public, key-free federal WMTS basemap."""
    import folium

    review = folium.Map(location=[46.8, 8.2], zoom_start=8, tiles=None)
    folium.TileLayer(tiles=SWISSTOPO_TILES, attr="© swisstopo / geo.admin.ch",
                     name="Swisstopo national map", max_native_zoom=18, max_zoom=20).add_to(review)
    if not centers.empty:
        folium.GeoJson(centers.to_crs(4326), name="Inferred functional centres",
            style_function=lambda feature: {"fillColor": SCORE_COLORS[feature["properties"]["score"]],
                                            "color": "#5a4033", "weight": 1, "fillOpacity": .55},
            tooltip=folium.GeoJsonTooltip(fields=["name", "score", "activity_index", "area_km2", "population",
                                                 "jobs_fte", "public_businesses", "businesses_per_km2", "jobs_per_km2"],
                                         aliases=["Centre", "Activity score (1–3)", "Activity index", "Area (km²)",
                                                  "Residents", "Jobs (FTE)", "Public-facing businesses", "Businesses/km²", "Jobs/km²"],
                                         localize=True)).add_to(review)
    legend = "".join(
        f'<div><span style="display:inline-block;width:14px;height:14px;background:{SCORE_COLORS[score]};'
        f'margin-right:8px;border:1px solid #5a4033"></span>{score} – {label} '
        f'({int((centers["score"] == score).sum())})</div>' for score, label in SCORE_LABELS.items())
    review.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:25px;left:15px;z-index:1000;background:white;padding:12px 16px;'
        'border:1px solid #aaa;border-radius:5px;font:14px/1.7 sans-serif">'
        f'<strong>Centre activity score</strong>{legend}</div>'))
    folium.LayerControl().add_to(review)
    review.save(str(path))


def name_centers(centers, municipalities):
    """Assign names at core peaks without clipping to municipal boundaries."""
    peaks = gpd.GeoDataFrame(centers[["center_id"]],
        geometry=gpd.points_from_xy(centers["peak_x"], centers["peak_y"]), crs=CRS)
    names = gpd.sjoin_nearest(peaks, municipalities, how="left", distance_col="name_distance_m")
    names = names.sort_values(["center_id", "name_distance_m", "municipality_id"]).drop_duplicates("center_id")
    centers = centers.merge(names[["center_id", "municipality_id", "municipality_name"]], on="center_id", validate="1:1")
    centers = centers.sort_values(["municipality_name", "area_km2", "center_id"], ascending=[True, False, True]).reset_index(drop=True)
    rank = centers.groupby("municipality_name", sort=False).cumcount() + 1
    centers["name"] = centers["municipality_name"].astype(str)
    centers.loc[rank > 1, "name"] += " – " + rank[rank > 1].astype(str)
    return centers
