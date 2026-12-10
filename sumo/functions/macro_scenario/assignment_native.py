"""Arrow preparation and publication for the coarse native assignment-area cut."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import shapely
from lxml import etree
from pyproj import Transformer

from sumo.functions.cutter.tools import read_region
from sumo.functions.native import processing
from sumo.functions.scenario.demand_tools import DEMAND_SCHEMA, TripSpool
from sumo.functions.scenario.selection import endpoint_xy
from sumo.functions.tables import read_table, write_table


def numeric_links(path):
    """Cache stable int32 link numbers and true node coordinates once per network."""
    links = read_table(path)
    if not {"from_x", "from_y", "to_x", "to_y"}.issubset(links.columns):
        # Compatibility with older road caches; newly built caches use actual nodes.
        shapes = shapely.from_wkb(links["geometry"].to_numpy())
        for prefix, offset in (("from", 0), ("to", -1)):
            xy = shapely.get_coordinates(shapely.get_point(shapes, offset))
            links = links.with_columns(
                pl.Series(prefix + "_x", xy[:, 0]),
                pl.Series(prefix + "_y", xy[:, 1]),
            )
    links = (
        links.with_row_index("link_number")
        .with_columns(
            pl.col("link_number").cast(pl.Int32),
            pl.col("modes").list.contains("car").cast(pl.Int64).alias("car_allowed"),
            pl.col("modes").list.contains("truck").cast(pl.Int64).alias("truck_allowed"),
        )
        .select(
            "link_number", "link_id", "from_node", "to_node", "length", "freespeed",
            "from_x", "from_y", "to_x", "to_y", "car_allowed", "truck_allowed",
        )
    )
    reverse = Transformer.from_crs(2056, 4326, always_xy=True)
    for prefix in ("from", "to"):
        x, y = links[prefix + "_x"].to_numpy(), links[prefix + "_y"].to_numpy()
        if not np.isfinite([x, y]).all():
            raise ValueError("Assignment index requires finite road node coordinates")
        lon, lat = reverse.transform(x, y, errcheck=True)
        links = links.with_columns(
            pl.Series(prefix + "_lon", lon), pl.Series(prefix + "_lat", lat)
        )
    return links


def index_paths(context, source, routed):
    cache = Path(context.path()).resolve()
    links = write_table(numeric_links(routed["links"]), cache / "links.arrow")
    trips = read_table(source["table"]).select("id", "mode", "origin", "destination")
    routes = read_table(routed["routes"]).select("id", "route", "travel_time")
    trips = trips.join(
        routes, on="id", how="left", validate="1:1", maintain_order="left"
    )
    if trips["route"].null_count():
        raise ValueError("SUMO assignment demand is missing completed road itineraries")
    for key in ("origin", "destination"):
        xy = endpoint_xy(trips, key)
        trips = trips.with_columns(
            pl.Series(key + "_x", xy[:, 0]), pl.Series(key + "_y", xy[:, 1])
        )
    request = write_table(trips.drop("origin", "destination"), cache / "requests.arrow")
    output = cache / "itineraries.arrow"
    try:
        processing.run(context, "buffer-index", links=links, input=request, output=output)
    finally:
        Path(request).unlink(missing_ok=True)
    return {
        "routes": str(output), "links": links, "count": trips.height,
        **{key: routed.get(key) for key in ("reused", "routed")},
    }


def node_states(links, polygon):
    """Vectorized node tests; boundary points count as inside, curves are irrelevant."""
    shapely.prepare(polygon)
    inside = [
        shapely.intersects_xy(
            polygon, links[prefix + "_x"].to_numpy(), links[prefix + "_y"].to_numpy()
        )
        for prefix in ("from", "to")
    ]
    origin, destination = inside
    states = np.zeros(links.height, dtype=np.int64)
    states[origin & destination] = 1
    states[~origin & destination] = 2
    states[origin & ~destination] = 3
    return pl.DataFrame({"state": states})


def clip_demand(context, source, indexed, region):
    cache = Path(context.path()).resolve()
    polygon = read_region(region)
    if source.get("border"):
        polygon = polygon.intersection(read_region(source["border"]))
        if polygon.is_empty or polygon.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(
                "Assignment buffer does not intersect Switzerland; change the region "
                "or disable clip_trips_to_border_in_sumo"
            )
        path = cache / "assignment_swiss.wkb"
        path.write_bytes(shapely.to_wkb(polygon))
        region = {**region, "geometry": str(path)}
    links = read_table(indexed["links"])
    states = write_table(node_states(links, polygon), cache / "link_states.arrow")
    metadata, report_path = cache / "visits.arrow", cache / "native_cut.json"
    processing.run(
        context, "buffer", links=indexed["links"], input=indexed["routes"],
        states=states, output=metadata, report=report_path,
    )
    report = json.loads(report_path.read_text())

    # Join numeric results in Polars; only commercial XML payloads need Python edits.

    trips = publish_visits(read_table(source["table"]), read_table(metadata), links)
    locks = write_table(trips.select(
        "id", (pl.col("change_origin") == 1).alias("_origin_fixed"),
        (pl.col("change_destination") == 1).alias("_destination_fixed"),
    ), cache / "endpoint_locks.arrow")
    fixed_parts = []
    for flag, prefix in (("change_origin", "from"), ("change_destination", "to")):
        fixed_parts.append(
            trips.filter(pl.col(flag) == 1).select(
                pl.col(prefix + "_x").alias("x"), pl.col(prefix + "_y").alias("y")
            )
        )
    fixed = write_table(
        pl.concat(fixed_parts).unique(maintain_order=True), cache / "fixed_endpoints.arrow"
    )
    payloads = trips.filter((pl.col("unchanged") == 0) & pl.col("xml").is_not_null())
    if payloads.height:
        updated = pl.DataFrame({
            "id": payloads["id"],
            "updated_xml": pl.Series(
                [rewrite_xml(row) for row in payloads.iter_rows(named=True)], dtype=pl.Binary
            ),
        })
        trips = trips.join(
            updated, on="id", how="left", validate="1:1", maintain_order="left"
        ).with_columns(pl.coalesce("updated_xml", "xml").alias("xml"))
    types = {element.get("id"): element for element in etree.fromstring(
        b"<routes>" + Path(source["types"]).read_bytes() + b"</routes>"
    )}
    with TripSpool(cache / "demand.arrow") as records:
        for batch in trips.select(*DEMAND_SCHEMA).iter_slices(context.config("sumo_route_batch_size")):
            records.add_frame(batch)
        result = records.write(cache / "unused.xml", types, write_xml=False)
    report.update({"retained_input_trips": report["input"] - report["outside"],
                   "swiss_clipping": bool(source.get("border")), "buffer_m": region["buffer_m"],
                   "engine": "C++", "boundary_rule": "directed node membership; boundary links retained in full",
                   "timing": "routed total time distributed in proportion to link free-flow costs",
                   "route_reuse": {key: indexed.get(key) for key in ("reused", "routed")}})
    return {**result, "border": region, "fixed_endpoints": fixed, "endpoint_locks": locks,
            "assignment_fixed_endpoints": fixed}, report


def publish_visits(source, visits, links):
    trips = visits.join(source, left_on="original_id", right_on="id", how="left", validate="m:1", maintain_order="left")
    if trips["depart"].null_count():
        raise ValueError("Native assignment cut returned an unknown source trip")
    for field, prefix in (("first_link", "from"), ("last_link", "to")):
        trips = trips.join(links.select("link_number", prefix + "_x", prefix + "_y",
                                       prefix + "_lon", prefix + "_lat"),
                           left_on=field, right_on="link_number", how="left", validate="m:1", maintain_order="left")
    trips = trips.with_columns(
        pl.when(pl.col("visits") > 1).then(pl.concat_str("original_id", pl.lit("__assignment_"), "visit"))
          .otherwise(pl.col("original_id")).alias("id"),
        (pl.col("depart") + pl.col("begin")).alias("depart"),
        pl.when(pl.col("unchanged") == 1).then(pl.col("reference")).otherwise(pl.col("duration")).alias("reference"),
        pl.when(pl.col("unchanged") == 1).then(pl.col("source_trip_id"))
          .otherwise(pl.coalesce("source_trip_id", "original_id")).alias("source_trip_id"),
    )
    for field, prefix, flag in (("origin", "from", "change_origin"), ("destination", "to", "change_destination")):
        trips = trips.with_columns(pl.when(pl.col(flag) == 1).then(
            pl.concat_str(pl.col(prefix + "_lon").cast(pl.String), pl.lit(","), pl.col(prefix + "_lat").cast(pl.String))
        ).otherwise(pl.col(field)).alias(field))
    return trips


def rewrite_xml(row):
    element = etree.fromstring(row["xml"])
    if any(key in element.attrib for key in ("via", "viaXY", "viaLonLat")):
        raise ValueError("Buffered clipping cannot preserve unrouted via constraints")
    for key in ("from", "to", "fromLonLat", "toLonLat", "fromXY", "toXY",
                "departPos", "arrivalPos", "departLane", "arrivalLane"):
        element.attrib.pop(key, None)
    element.attrib.update({"id": row["id"], "depart": str(row["depart"]),
                           "fromLonLat": row["origin"], "toLonLat": row["destination"]})
    for param in list(element.findall("param")):
        if param.get("key") in ("source_travel_time_s", "source_trip_id"):
            element.remove(param)
    for key, value in (("source_travel_time_s", row["reference"]), ("source_trip_id", row["source_trip_id"])):
        etree.SubElement(element, "param", key=key, value=str(value))
    return etree.tostring(element)
