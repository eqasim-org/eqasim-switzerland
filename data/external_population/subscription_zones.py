"""The zones and lines of the PT subscriptions of the French population (utils.gtfs_router.french_subscriptions).

data.external_population.read_outputs gives the network of each French subscription (pt_subscription_network: urban,
departmental_coach, ter, unireso, combined, other) and its funding. The zones, lines and stations it covers are found
from the commute (home to the place of education, else of work: the activities of the French plans), routed on the
timetable as for the Swiss Verbundabos (synthesis.population.models.subscription_zones, whose routing options and
tools are shared).

The stage returns one row per French subscriber: person_id, network, purpose, method, subscription_zones (the zone
subscriptions, "StartEvad:A,B;Unireso:210", read by eqasim-java as the Swiss ones), subscription_lines (the line
subscriptions of utils.gtfs_router.pricing, "TER:Annemasse|Reignier;Y02:TANINGES|ANNEMASSE": Python only, as the fares of
these lines), subscription_product, lemanpass, lemanpass_annual_chf and funding. They are also written to
french_subscriptions.csv in the stage folder.
"""
import logging

import geopandas as gpd
import numpy as np

from synthesis.population.models.subscription_zones import configure_routing, routing_tools
from utils.gtfs_router.french_subscriptions import assign

logger = logging.getLogger("synpp")

PRIMARY = ("education", "work")   # the destination of the commute: the place of education, else of work


def configure(context):
    configure_routing(context)
    context.config("random_seed")

    # A subscription that holds nothing copies that of the nearest holder of its network living within this distance
    # (m; 0: no copies), also for the subscribers with a commute unless the second option is false
    context.config("french_subscriptions_neighbour_m", default = 10000)
    context.config("french_subscriptions_neighbour_commuters", default = True)

    context.stage("data.external_population.read_outputs")
    context.stage("data.spatial.swiss_border")


def execute(context):

    # Load the French subscribers and the destination of their commute.

    persons, activities, _ = context.stage("data.external_population.read_outputs")
    agents = commutes(persons, activities)
    border = gpd.GeoSeries(context.stage("data.spatial.swiss_border"), crs = 2056).union_all()
    swiss = gpd.GeoSeries(gpd.points_from_xy(agents["destination_x"], agents["destination_y"]), crs = 2056).within(border).to_numpy()
    logger.info(f"French subscribers: {len(agents)}, {(agents['purpose'] != 'none').sum()} with a commute, {swiss.sum()} to Switzerland")

    # Load the timetable, the fares, the zone polygons and the router of one date (as for the Swiss Verbundabos).

    tools = routing_tools(context)

    # Find what each subscription covers from its network and the commute.

    result = assign(agents, tools.tracks.zones, tools.router, tools.day, tools.pricing,
                    departure = context.config("subscription_zones_departure"), seed = context.config("random_seed"),
                    workers = max(1, int(context.config("threads"))), lemanpass = tools.lemanpass, swiss = swiss,
                    neighbour_m = context.config("french_subscriptions_neighbour_m"),
                    neighbour_commuters = context.config("french_subscriptions_neighbour_commuters"))
    result = result.merge(agents[["person_id", "funding"]], on = "person_id", how = "left")

    # Write and return the subscriptions.

    result.to_csv("%s/french_subscriptions.csv" % context.path(), index = False)
    return result


def commutes(persons, activities):
    """The French subscribers and their commute: person_id, age, network, funding, home_x, home_y, purpose (education,
    work or none), destination_x, destination_y (LV95; NaN without a destination). The destination is the first place
    of education of the plan, else its first workplace."""
    agents = persons.loc[persons["pt_subscription_network"] != "none",
                         ["person_id", "age", "pt_subscription_network", "pt_subscription_funding", "home_x", "home_y"]]
    agents = agents.rename(columns = {"pt_subscription_network": "network", "pt_subscription_funding": "funding"}).reset_index(drop = True)
    primary = activities.loc[activities["purpose"].isin(PRIMARY), ["person_id", "purpose", "activity_index", "destination_x", "destination_y"]]
    primary = primary.assign(order = primary["purpose"].map({p: k for k, p in enumerate(PRIMARY)}))
    primary = primary.sort_values(["person_id", "order", "activity_index"]).drop_duplicates("person_id")
    agents = agents.merge(primary[["person_id", "purpose", "destination_x", "destination_y"]], on = "person_id", how = "left")
    agents["purpose"] = agents["purpose"].fillna("none")
    for column in ("home_x", "home_y", "destination_x", "destination_y"):
        agents[column] = agents[column].astype(float)
    # a destination at home (remote work): no commute
    at_home = np.hypot(agents["destination_x"] - agents["home_x"], agents["destination_y"] - agents["home_y"]) < 1.0
    agents.loc[at_home, ["destination_x", "destination_y"]] = np.nan
    agents.loc[at_home, "purpose"] = "none"
    return agents
