"""Source adapters, geometric matching and bounded SUMO flow readers."""

import hashlib
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString

from analysis.counts.matching.counts import Counts
from analysis.counts.matching.road_matching import (
    angular_difference,
    local_geometry_angle,
    select_opposite_pair,
)
from sumo.functions.scenario.tools import elements
from analysis.sumo.counts import sensors

logger = logging.getLogger("synpp")
CITY_ANGLES = {"est": 0.0, "west": 180.0, "ouest": 180.0, "nord": 90.0, "sud": 270.0}


def file_tokens(paths):
    return [
        [str(p), Path(p).stat().st_size, Path(p).stat().st_mtime_ns]
        for p in paths
        if p and Path(p).is_file()
    ]


def simulation_inputs(context):
    root = context.config("sumo_counts_simulation_path")
    root = (
        Path(root).expanduser()
        if root
        else Path(context.config("output_path")) / str(context.config("output_id"))
    )
    manifest = json.loads((root / "export.json").read_text())
    result = dict(
        network=str(root / "network.net.xml.gz"),
        edge_data=str(root / "results/edge_data.xml.gz"),
        region=str(Path(context.config("sumo_region_geometry")).expanduser()),
        config=str(root / "results" / (manifest["model"] + ".sumocfg")),
    )
    for path in result.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return result


def count_files(context):
    base = Path(context.config("counts_path"))
    paths = []
    for source in context.config("sumo_counts_sources"):
        if source == "lausanne":
            paths.append(base / "Lausanne/downTownLausanne.geojson")
        elif source == "vaud":
            paths.extend((base / "Lausanne").rglob("master_*.csv"))
        elif source == "ch":
            paths.append(base / "Switzerland/liste_des_postesdecomptage.xlsx")
            paths.extend((base / "Switzerland").glob("Bulletin_*_fr.xlsx"))
        else:
            raise ValueError(
                "Supported sumo_counts_sources are ch, vaud, lausanne; use sumo_counts_file for other normalized data"
            )
    if context.config("sumo_counts_file"):
        paths.append(Path(context.config("sumo_counts_file")))
    return paths


def read_observations(context):
    base = Path(context.config("counts_path"))
    frames = []
    weekday = context.config("only_weekday")
    if "ch" in context.config("sumo_counts_sources"):
        stations, counts, year = context.stage("analysis.counts.cantons.ch")
        data = Counts(
            counts, stations, year=year, minimum_months=8, context=context
        ).counts
        data = data.assign(
            source="ch",
            station_id=data.id.astype(str),
            observed=data["flow_w" if weekday else "flow"],
            mode="bidirectional",
            direction="both",
            year=year,
            period="weekday" if weekday else "all_days",
        )
        footprints = sensors.definitions(base)
        data['astra_route'] = data['route']
        data['astra_groups'] = data.station_id.map(
            lambda key: json.dumps(footprints[key]) if key in footprints else '')
        for index in data.index:
            definition = footprints.get(data.at[index, 'station_id'])
            if definition and definition['groups']:
                data.at[index, 'geometry'] = shapely.MultiPoint([
                    (g['x'], g['y']) for g in definition['groups']]).centroid
        frames.append(data)
    if "vaud" in context.config("sumo_counts_sources"):
        root = (
            base
            / "Lausanne/TR_ Demande d’informations complémentaires sur les données de comptage routier"
        )
        for kind in ("LR21", "quinquennaux_2022"):
            data = pd.read_csv(
                root / f"master_{kind}_indicateurs_comptages.csv", sep="|"
            )
            locations = pd.read_csv(
                root / f"master_{kind}_postes_comptages.csv", sep="|"
            )
            # Direction=0 is already the all-lane, two-direction total. Never add 1 and 2 again.
            data = data.loc[data.Direction.eq(0)].copy()
            data["observed"] = pd.to_numeric(
                data["DWV" if weekday else "DTV"], errors="coerce"
            )
            data["date"] = pd.to_datetime(
                data.DateFinMesure, dayfirst=True, errors="coerce"
            )
            data = data.sort_values(["Year", "date"]).drop_duplicates(
                "rMeasurementLocation", keep="last"
            )
            data = data.merge(
                locations.drop_duplicates("MLocNr"),
                left_on="rMeasurementLocation",
                right_on="MLocNr",
                validate="one_to_one",
            )
            data = gpd.GeoDataFrame(
                data, geometry=gpd.points_from_xy(data.X, data.Y), crs=2056
            )
            data = data.assign(
                source="vaud",
                station_id=data.rMeasurementLocation.astype(str),
                mode="bidirectional",
                direction="both",
                year=data.Year,
                period="weekday" if weekday else "all_days",
            )
            frames.append(data)
    if "lausanne" in context.config("sumo_counts_sources"):
        data = gpd.read_file(base / "Lausanne/downTownLausanne.geojson").to_crs(2056)
        data["_point"] = data.geometry.to_wkb(hex=True)
        data = data.drop_duplicates(
            ["Loc_id", "osm_id", "_point", "Total_d1", "Total_d2"]
        )
        for _, row in data.iterrows():
            row = row.to_dict()
            # Camera IDs repeat on junction approaches: retain each physical approach.
            identity = str(row.get("osm_id")).encode() + row["geometry"].wkb
            station_id = (
                str(row["Loc_id"]) + "@" + hashlib.sha1(identity).hexdigest()[:10]
            )
            if (
                str(row.get("Dir_1")).lower() in CITY_ANGLES
                and str(row.get("Dir_2")).lower() in CITY_ANGLES
            ):
                for i in (1, 2):
                    frames.append(
                        gpd.GeoDataFrame(
                            [
                                dict(
                                    row,
                                    source="lausanne",
                                    station_id=station_id,
                                    observed=row[f"Total_d{i}"],
                                    mode="directional",
                                    direction=str(row[f"Dir_{i}"]),
                                    angle=CITY_ANGLES[str(row[f"Dir_{i}"]).lower()],
                                    period="unspecified_daily",
                                    year=None,
                                )
                            ],
                            crs=2056,
                        )
                    )
            else:
                frames.append(
                    gpd.GeoDataFrame(
                        [
                            dict(
                                row,
                                source="lausanne",
                                station_id=station_id,
                                observed=row["Total"],
                                mode=(
                                    "oneway"
                                    if str(row.get("oneway")) in ("F", "T", "FT", "TF")
                                    and min(row["Total_d1"], row["Total_d2"]) == 0
                                    else "bidirectional"
                                ),
                                direction="both",
                                period="unspecified_daily",
                                year=None,
                            )
                        ],
                        crs=2056,
                    )
                )
    if context.config("sumo_counts_file"):
        data = gpd.read_file(context.config("sumo_counts_file")).to_crs(2056)
        required = {"id", "flow", "mode"}
        if not required.issubset(data):
            raise ValueError(
                "sumo_counts_file requires id, flow, mode and geometry; directional rows also require angle"
            )
        data = data.assign(
            source="custom",
            station_id=data.id.astype(str),
            observed=data.flow,
            direction=data.get("direction", data.id.astype(str)),
            period="daily",
            year=data.get("year"),
        )
        frames.append(data)
    if not frames:
        raise ValueError("No count sources selected")
    fields = [
        "source",
        "station_id",
        "observed",
        "mode",
        "direction",
        "angle",
        "osm_id",
        "year",
        "period",
        "geometry",
        "astra_route",
        "astra_groups",
    ]
    for frame in frames:
        for field in fields:
            if field not in frame:
                frame[field] = None
    data = gpd.GeoDataFrame(
        pd.concat([frame[fields] for frame in frames], ignore_index=True), crs=2056
    )
    data["id"] = data.source + ":" + data.station_id + ":" + data.direction.astype(str)
    if data.id.duplicated().any():
        raise ValueError(
            "Duplicate observation identifiers: "
            + str(
                data.loc[
                    data.id.duplicated(False), ["source", "station_id", "direction"]
                ]
                .head(12)
                .to_dict("records")
            )
        )
    data.observed = pd.to_numeric(data.observed, errors="coerce")
    # Lausanne provides road-segment geometries, not detector points. Keep their
    # originals for audit and use the midpoint as the station's matching location.
    data["source_geometry"] = data.geometry.to_wkt()
    data.geometry = data.geometry.map(
        lambda geometry: (
            geometry
            if geometry.geom_type == "Point"
            else geometry.interpolate(0.5, normalized=True)
        )
    )
    return data


def read_roads(path, crs=None):
    location = next(elements(path, ("location",)))
    projection = location.get("projParameter")
    offset = list(map(float, location.get("netOffset", "0,0").split(",")))
    if projection in (None, "!", "-"):
        if crs is None:
            raise ValueError(
                "Use georeferenced network.net.xml.gz, or set sumo_network_crs"
            )
        projection = crs
    transform = Transformer.from_crs(projection, 2056, always_xy=True)
    rows = []
    for edge in elements(path, ("edge",)):
        if edge.get("function") == "internal" or edge.get("id", "").startswith(":"):
            continue
        lanes = edge.findall("lane")
        if not lanes:
            continue
        from sumo.functions.scenario.network.tools import lane_allows

        if not any(
            lane_allows(lane.attrib, vclass)
            for lane in lanes
            for vclass in ("passenger", "truck", "delivery")
        ):
            continue
        lane = lanes[0]
        text = edge.get("shape") or lane.get("shape")
        if not text:
            continue
        xy = np.array([list(map(float, p.split(",")[:2])) for p in text.split()])
        x, y = transform.transform(xy[:, 0] - offset[0], xy[:, 1] - offset[1])
        params = {p.get("key"): p.get("value") for p in edge.findall("param")}
        original = (
            params.get("origId")
            or lane.get("origId")
            or edge.get("id", "").lstrip("-").split("#")[0].split("[")[0]
        )
        rows.append(
            dict(
                link_id=edge.get("id"),
                osm_id=original,
                num_lanes=len(lanes),
                road_type=edge.get('type', ''),
                from_node=edge.get('from'),
                to_node=edge.get('to'),
                geometry=LineString(zip(x, y)),
            )
        )
    return gpd.GeoDataFrame(rows, crs=2056)


def inside_region(observations, filename, layer=None):
    """Check station points against the exact region, including its boundary and holes."""
    region = gpd.read_file(filename, layer=layer).to_crs(2056).geometry.union_all()
    if region.is_empty or not region.is_valid:
        raise ValueError('SUMO count analysis requires a valid, nonempty regional polygon')
    points = observations.to_crs(2056).geometry
    return points.geom_type.eq('Point') & shapely.covers(region, points)


def prepare(context):
    source = context.stage("analysis.sumo.counts.inputs")
    cache = Path(context.path())
    data = read_observations(context)
    inside = inside_region(data, source['region'], context.config('sumo_region_layer'))
    regional = data.loc[inside].copy()
    polygon = gpd.read_file(source['region'], layer=context.config('sumo_region_layer')).to_crs(2056).geometry.union_all()
    regional['astra_groups_inside_region'] = regional.astra_groups.map(
        lambda value: all(shapely.covers(polygon, shapely.Point(g['x'], g['y']))
                          for g in json.loads(value)['groups']) if isinstance(value, str) and value else True)
    regional["valid_observation"] = (
        regional.observed.notna()
        & np.isfinite(regional.observed)
        & regional.observed.ge(0)
    )
    regional.to_parquet(cache / "observations.parquet", index=False)
    roads = read_roads(source["network"], context.config("sumo_network_crs"))
    roads.to_parquet(cache / "roads.parquet", index=False)
    logger.info(
        "SUMO counts: %d/%d observations inside region; %d valid; %d directed all-lane edges",
        len(regional),
        len(data),
        regional.valid_observation.sum(),
        len(roads),
    )
    return dict(
        observations=str(cache / "observations.parquet"),
        roads=str(cache / "roads.parquet"),
    )


def match_observations(observations, roads, radius, tolerance):
    if radius <= 0 or not 0 < tolerance < 90:
        raise ValueError("Use a positive radius and angle tolerance between 0 and 90")
    rows = []
    audit = []
    for station in observations.itertuples():
        status = "unmatched"
        chosen = roads.iloc[:0].copy()
        if (getattr(station, 'source', None) == 'ch' and isinstance(getattr(station, 'astra_groups', None), str)
                and station.astra_groups):
            matched, status = sensors.match(station, roads, radius, tolerance) if station.valid_observation else ([], 'invalid_observation')
            rows.extend(matched)
            audit.append(dict(id=station.id, match_status=status, matched_edges=len(matched)))
            continue
        if not station.valid_observation:
            status = "invalid_observation"
        else:
            candidates = roads.iloc[
                roads.sindex.query(
                    station.geometry.buffer(radius), predicate="intersects"
                )
            ].copy()
            candidates["distance"] = candidates.geometry.distance(station.geometry)
            candidates["road_angle"] = candidates.geometry.map(
                lambda g: local_geometry_angle(g, station.geometry)
            )
            if station.mode == "directional":
                angle = pd.to_numeric(station.angle, errors="coerce")
                if pd.notna(angle):
                    candidates = candidates.loc[
                        angular_difference(candidates.road_angle, float(angle))
                        <= tolerance
                    ].copy()
                    # OSM hints are preferences within the same bounded search, not permission to match distant edges.
                    key = str(station.osm_id).removesuffix(".0")
                    candidates["osm_preference"] = ~candidates.osm_id.astype(str).eq(
                        key
                    )
                    chosen = candidates.sort_values(
                        ["osm_preference", "distance", "link_id"]
                    ).head(1)
                else:
                    status = "missing_direction"
            elif station.mode == "oneway":
                key = str(station.osm_id).removesuffix(".0")
                candidates["osm_preference"] = ~candidates.osm_id.astype(str).eq(key)
                chosen = candidates.sort_values(
                    ["osm_preference", "distance", "link_id"]
                ).head(1)
            elif station.mode == "bidirectional":
                chosen = select_opposite_pair(candidates, tolerance=25.0)
            else:
                status = "unknown_direction_mode"
            if not chosen.empty:
                status = "matched"
                for edge in chosen.itertuples():
                    rows.append(
                        dict(
                            id=station.id,
                            link_id=edge.link_id,
                            distance=float(edge.distance),
                            num_lanes=int(edge.num_lanes),
                            road_angle=float(edge.road_angle),
                        )
                    )
        audit.append(
            dict(id=station.id, match_status=status, matched_edges=len(chosen))
        )
    columns = ["id", "link_id", "distance", "num_lanes", "road_angle"]
    return (pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)), pd.DataFrame(audit)


def match(context):
    source = context.stage("analysis.sumo.counts.prepare")
    cache = Path(context.path())
    observations = gpd.read_parquet(source["observations"])
    roads = gpd.read_parquet(source["roads"])
    matched, audit = match_observations(
        observations,
        roads,
        float(context.config("sumo_counts_search_radius")),
        float(context.config("sumo_counts_angle_tolerance")),
    )
    matched.to_parquet(cache / "matches.parquet", index=False)
    audit.to_csv(cache / "matching_audit.csv", index=False)
    logger.info(
        "SUMO counts matching: %d matched observations, %d unmatched",
        audit.match_status.eq("matched").sum(),
        audit.match_status.ne("matched").sum(),
    )
    return dict(
        matches=str(cache / "matches.parquet"), audit=str(cache / "matching_audit.csv")
    )


def read_flows(path, selected, begin, end):
    if begin < 0 or end <= begin:
        raise ValueError("Invalid sumo_counts_begin/end")
    daily = {}
    hourly = {}
    coverage = set()
    periods = set()
    for edge in elements(path, ("edge",)):
        identifier = edge.get("id")
        if identifier not in selected:
            continue
        interval = edge.getparent()
        start = float(interval.get("begin"))
        stop = float(interval.get("end"))
        if stop <= begin or start >= end:
            continue
        if start < begin or stop > end:
            raise ValueError(
                "Comparison window must align with edge-data intervals; no fractional count interpolation is applied"
            )
        coverage.add(identifier)
        periods.add((start, stop))
        count = float(edge.get("entered", 0)) + float(edge.get("departed", 0))
        daily[identifier] = daily.get(identifier, 0.0) + count
        hour = int(start // 3600)
        if stop > (hour + 1) * 3600:
            raise ValueError("Edge-data intervals must not straddle hourly boundaries")
        hourly[(identifier, hour)] = hourly.get((identifier, hour), 0.0) + count
    if selected and (
        not periods
        or min(p[0] for p in periods) > begin
        or max(p[1] for p in periods) < end
    ):
        raise ValueError(
            "Simulation edge data does not cover the full requested observation window"
        )
    return pd.DataFrame(
        [dict(link_id=k, simulated_flow=v) for k, v in daily.items()],
        columns=["link_id", "simulated_flow"],
    ), pd.DataFrame(
        [dict(link_id=k[0], hour=k[1], simulated_flow=v) for k, v in hourly.items()],
        columns=["link_id", "hour", "simulated_flow"],
    )


def flows(context):
    source = context.stage("analysis.sumo.counts.inputs")
    matched = pd.read_parquet(context.stage("analysis.sumo.counts.matching")["matches"])
    daily, hourly = read_flows(
        source["edge_data"],
        set(matched.link_id),
        float(context.config("sumo_counts_begin")),
        float(context.config("sumo_counts_end")),
    )
    cache = Path(context.path())
    daily.to_parquet(cache / "daily.parquet", index=False)
    hourly.to_parquet(cache / "hourly.parquet", index=False)
    return dict(
        daily=str(cache / "daily.parquet"), hourly=str(cache / "hourly.parquet")
    )
