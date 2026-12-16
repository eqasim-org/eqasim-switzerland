"""Prepare continuous HGT terrain from Skadi and nearby Swiss height samples."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from math import ceil, floor, isqrt
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import requests
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, map_coordinates

from mode_choice.routing.osm.network import configure_network_dependency, file_signature
from scripts.monitoring import monitored
from mode_choice.defaults import Defaults

NODATA = -32768
SKADI_ENDPOINTS = ("https://elevation-tiles-prod.s3.amazonaws.com/skadi",
                   "https://s3.amazonaws.com/elevation-tiles-prod/skadi")


def configure(context):
    configure_network_dependency(context)
    context.config("data_path")
    context.config("active_valhalla_elevation_csv", Defaults.active_valhalla_elevation_csv)
    context.config("active_valhalla_skadi_dir", Defaults.active_valhalla_skadi_dir)
    context.config("threads", volatile=True)


@monitored
def execute(context):

    # Determine the one-degree HGT tiles needed by the Swiss extract.

    started = perf_counter()
    bounds = osm_bounds(context.stage("osm_network"))
    names = list(tile_names(bounds))
    output = Path(context.path()) / "elevation"
    output.mkdir(parents=True, exist_ok=True)

    # Read the LV95 point cache without modifying it or making Swisstopo API calls.

    csv = elevation_csv(context)
    if csv.is_file():
        points = read_points(csv)
    elif context.config("active_valhalla_elevation_csv"):
        raise FileNotFoundError(csv)
    else:
        points = np.empty((3, 0))

    # Layer local point corrections over a continuous base DEM.

    with TemporaryDirectory(prefix="skadi-", dir=context.path()) as temp:
        baseline = Path(context.config("active_valhalla_skadi_dir") or temp).expanduser().resolve()
        if not context.config("active_valhalla_skadi_dir"):
            download_tiles(baseline, names, context.config("threads"))
        written = prepare_tiles(baseline, output, names, points)
    context.set_info("elevation_tiles", len(names))
    context.set_info("corrected_elevation_cells", written)
    context.set_info("elapsed_seconds", perf_counter() - started)
    return str(output)


def validate(context):
    csv = elevation_csv(context)
    directory = context.config("active_valhalla_skadi_dir")
    sources = sorted(path for path in Path(directory).expanduser().rglob("*")
                     if path.name.endswith((".hgt", ".hgt.gz"))) if directory else []
    return [file_signature(__file__), file_signature(csv) if csv.is_file() else None,
            [file_signature(path) for path in sources]]


def elevation_csv(context):
    return Path(context.config("active_valhalla_elevation_csv") or
                (Path(context.config("data_path")) / "osm" / "elevations.csv")).expanduser()


def osm_bounds(path):
    import osmium

    with osmium.io.Reader(path, osmium.osm.NOTHING) as reader:
        bounds = reader.header().box()
    if bounds.valid():
        return bounds.bottom_left.lon, bounds.bottom_left.lat, bounds.top_right.lon, bounds.top_right.lat

    west, south, east, north = 180, 90, -180, -90
    for node in osmium.FileProcessor(path, osmium.osm.NODE):
        west, east = min(west, node.lon), max(east, node.lon)
        south, north = min(south, node.lat), max(north, node.lat)
    if east <= west or north <= south:
        raise ValueError(f"Cannot determine elevation bounds for {path}")
    return west, south, east, north


def tile_names(bounds):
    west, south, east, north = bounds
    for lat in range(floor(south), ceil(north)):
        for lon in range(floor(west), ceil(east)):
            latitude = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            longitude = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            yield lon, lat, Path(latitude) / (latitude + longitude + ".hgt")


def download_tiles(output, names, threads):
    with ThreadPoolExecutor(max_workers=min(threads, 8)) as pool:
        for _ in pool.map(lambda tile: download_tile(output, tile[2]), names):
            pass


def download_tile(output, name):
    target = output / name.with_suffix(".hgt.gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    for endpoint in SKADI_ENDPOINTS:
        try:
            with requests.get(f"{endpoint}/{name.as_posix()}.gz", stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                with target.open("wb") as file:
                    for block in response.iter_content(1 << 20):
                        file.write(block)
            return
        except (requests.RequestException, OSError) as error:
            last_error = error
    raise RuntimeError(f"Could not download Skadi tile {name}. Set active_valhalla_skadi_dir to a local tile directory.") from last_error


def read_points(path):
    coords = pl.read_csv(path, columns=["x", "y", "z"]).cast(pl.Float64)
    coords = coords.filter(pl.all_horizontal(pl.all().is_finite()))
    x, y, z = coords.to_numpy().T
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(x, y)
    return np.array([lon, lat, z])


def read_hgt(path):
    if path.is_file():
        raw = path.read_bytes()
    else:
        with gzip.open(str(path) + ".gz", "rb") as stream:
            raw = stream.read()
    size = isqrt(len(raw) // 2)
    if size != 3601 or len(raw) != size * size * 2:
        raise ValueError(f"Unexpected HGT tile length: {path}")
    return np.frombuffer(raw, dtype=">i2").reshape(size, size).astype(np.int16)


def prepare_tiles(baseline, output, names, points):
    lon, lat, height = points
    residual = np.full(height.shape, np.nan)
    for west, south, name in names:
        mask = (lon >= west) & (lon < west + 1) & (lat >= south) & (lat < south + 1)
        if not mask.any():
            continue
        dem = read_hgt(baseline / name)
        scale = dem.shape[0] - 1
        grid = dem.astype(np.float32)
        grid[dem == NODATA] = np.nan
        sampled = map_coordinates(grid, [(south + 1 - lat[mask]) * scale,
                                         (lon[mask] - west) * scale], order=1)
        residual[mask] = height[mask] - sampled

    count = 0
    for west, south, name in names:
        dem = read_hgt(baseline / name)
        count += blend_tile(dem, west, south, lon, lat, residual)
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        dem.astype(">i2").tofile(target)
    return count


def blend_tile(dem, west, south, lon, lat, residual):
    # Local corrections taper over three grid cells. The halo keeps adjacent
    # tiles consistent and the base DEM supplies elevations between samples.
    size = dem.shape[0]
    halo = 3
    row = np.rint((south + 1 - lat) * (size - 1)).astype(np.int32) + halo
    col = np.rint((lon - west) * (size - 1)).astype(np.int32) + halo
    width = size + 2 * halo
    valid = np.isfinite(residual) & (row >= 0) & (row < width) & (col >= 0) & (col < width)
    if not valid.any():
        return 0

    indices = row[valid], col[valid]
    sums = np.zeros((width, width), dtype=np.float32)
    weights = np.zeros_like(sums)
    np.add.at(sums, indices, residual[valid])
    np.add.at(weights, indices, 1)
    sample = weights > 0
    sums[sample] /= weights[sample]
    weights[sample] = 1
    window = np.s_[halo:-halo, halo:-halo]
    smooth_weights = gaussian_filter(weights, sigma=1, radius=halo, mode="constant")[window]
    smooth_sums = gaussian_filter(sums, sigma=1, radius=halo, mode="constant")[window]
    valid = (smooth_weights > 0) & (dem != NODATA)
    dem[valid] += np.rint(smooth_sums[valid] / (smooth_weights[valid] + 0.05)).astype(np.int16)
    return int(valid.sum())
