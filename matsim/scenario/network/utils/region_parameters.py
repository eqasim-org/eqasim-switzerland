"""Apply the same named midpoint groups as Java RegionTable."""
import geopandas as gpd
import numpy as np

from calibration.road_regions.tools import ROADS, read


def link_midpoints(links, nodes):
    coordinates = nodes.set_index("node_id")[["x", "y"]]
    midpoint = (coordinates.reindex(links.from_node).to_numpy() + coordinates.reindex(links.to_node).to_numpy()) / 2
    if not np.isfinite(midpoint).all():
        raise ValueError("Missing or invalid network endpoint coordinates")
    return gpd.GeoDataFrame({"link_id": links.link_id.to_numpy()}, geometry=gpd.points_from_xy(*midpoint.T), crs=2056)


class RegionParameterProvider:
    def __init__(self, context, links, nodes, kind, attribute, neutral):
        self.links = links.copy()
        self.attribute = attribute
        self.neutral = neutral
        stage = "penalty_calibration" if kind == "penalties" else "freespeed_calibration"
        self.table = read(context.stage(f"calibration.road_regions.{stage}"), kind).set_index("name")
        self.values = self.table[list(ROADS)].to_dict("index")
        self.regions = {}
        if links.empty:
            return
        points = link_midpoints(links, nodes)
        points = points.loc[["car" in modes for modes in links.modes]]
        polygons = self.table.loc[self.table.index != "global"].reset_index()
        matches = gpd.sjoin(points, polygons[["name", "geometry"]], how="inner", predicate="intersects")
        if matches.link_id.duplicated().any():
            raise ValueError("Overlapping region matches at a car-link midpoint")
        self.regions = matches.set_index("link_id")["name"].to_dict()

    def process(self):
        from matsim.scenario.network.utils.speed_factors import SpeedFactorProvider

        if "attributes" not in self.links:
            return self.links
        attributes = []
        for row in self.links.itertuples():
            attr = dict(row.attributes) if isinstance(row.attributes, dict) else {}
            category = SpeedFactorProvider._get_link_base_category_from_values(attr, row.modes, row.permlanes, row.freespeed)
            region = self.regions.get(row.link_id, "global")
            attr[self.attribute] = self.neutral if category is None else float(self.values[region][ROADS[category - 1]])
            attributes.append(attr)
        self.links["attributes"] = attributes
        return self.links
