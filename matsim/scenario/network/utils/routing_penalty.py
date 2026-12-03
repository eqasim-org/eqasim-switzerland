from matsim.scenario.network.utils.region_parameters import RegionParameterProvider, link_midpoints


class RoutingPenaltyProvider(RegionParameterProvider):
    def __init__(self, context, links, nodes):
        super().__init__(context, links, nodes, "penalties", "penalty", 0.0)

    @staticmethod
    def get_centroids(links, nodes):
        return link_midpoints(links, nodes)
