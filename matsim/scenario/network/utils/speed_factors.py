from matsim.scenario.network.utils.region_parameters import RegionParameterProvider

# The categorization of links is based on the OSM highway tag.
CATEGORY_1_HIGHWAY_TYPES = ["motorway", "motorway_link", "trunk", "trunk_link"]
CATEGORY_2_HIGHWAY_TYPES = ["primary", "primary_link"]
CATEGORY_3_HIGHWAY_TYPES = ["secondary", "secondary_link"]
CATEGORY_4_HIGHWAY_TYPES = ["tertiary", "tertiary_link"]
CATEGORY_5_HIGHWAY_TYPES = ["residential", "unclassified", "living_street", "service", "track"]

class SpeedFactorProvider(RegionParameterProvider):
    def __init__(self, context, links, nodes):
        super().__init__(context, links, nodes, "freespeed", "speedFactor", 1.0)

    @staticmethod
    def _get_link_base_category_from_values(
        attributes, modes, number_of_lanes, freespeed
    ):
        osm_highway = attributes.get("osm:way:highway", None)
        if osm_highway is None or "car" not in modes:
            return None
        if osm_highway in CATEGORY_1_HIGHWAY_TYPES:
            return 1
        if osm_highway in CATEGORY_2_HIGHWAY_TYPES:
            return 2
        if osm_highway in CATEGORY_3_HIGHWAY_TYPES:
            return 3
        if osm_highway in CATEGORY_4_HIGHWAY_TYPES:
            return 4
        if osm_highway in CATEGORY_5_HIGHWAY_TYPES:
            return 4 if (number_of_lanes > 1 or freespeed > 45 / 3.6) else 5
        return None
