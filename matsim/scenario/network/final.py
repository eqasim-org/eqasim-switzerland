"""Final shared network, including directional foreign source/sink terminals."""
import csv
import hashlib
from pathlib import Path
import shutil

import pandas as pd
import shapely
from matsim.readers import read_network
from matsim.runtime import eqasim
from matsim.config import tools
from matsim.simulation import border_endpoints


def configure(context):
    context.stage("matsim.scenario.network.pt")
    context.stage("data.spatial.swiss_border")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")
    context.stage("matsim.config.config")
    context.config("include_cross_border", False)
    context.config("cross_border_boundary_endpoints", True)


def execute(context):

    # Reuse the final PT network and retain its exact core paths for road matching.

    source = context.stage("matsim.scenario.network.pt")
    core = Path(context.path()) / "core_network.xml.gz"
    eqasim.run(context, str(Path(__file__).with_name("FinalizeNetwork.java")), [source["network"], str(core)])
    result = dict(source, network=str(core), source_network=source["network"],
                  core_network=str(core), core_geometry=source["geometry"])
    result["terminals"] = pd.DataFrame()
    result["terminal_errors"] = pd.DataFrame(columns=["link_id", "direction", "reason"])
    if not context.config("include_cross_border") or not context.config("cross_border_boundary_endpoints"):
        return result
    network = read_network(core, context=context)
    links = network.links
    nodes = network.nodes.set_index("node_id")
    border = context.stage("data.spatial.swiss_border").to_crs(2056).geometry.union_all()

    # Build every valid directed terminal independently of population assignments.

    inside = pd.Series(shapely.covers(border, shapely.points(nodes.x, nodes.y)), index=nodes.index)
    car = links.loc[links.modes.str.split(",").map(lambda modes: "car" in modes)]
    candidates = car.loc[car.from_node.map(inside) != car.to_node.map(inside)]
    terminals, errors = [], []
    existing_links = set(links.link_id)
    for _, link in candidates.iterrows():
        direction = "out" if inside[link.from_node] else "in"
        try:
            terminal = border_endpoints.make_terminal(direction, link, nodes, border)
            if terminal["link_id"] in existing_links or terminal["node_id"] in nodes.index:
                raise ValueError("Network already contains boundary terminals")
            terminals.append(terminal)
        except ValueError as error:
            errors.append(dict(link_id=link.link_id, direction=direction, reason=str(error)))
    pd.DataFrame(errors, columns=["link_id", "direction", "reason"]).to_csv(Path(context.path()) / "terminal_errors.csv", index=False)

    # Validate the real road core before adding intentional one-way sources/sinks.

    config = tools.read_config(context.stage("matsim.config.config"))
    parameter = config.find("module[@name='routing']/param[@name='networkModes']")
    modes = {mode.strip() for mode in (parameter.get("value") if parameter is not None else "car").split(",") if mode.strip()}
    if links.modes.str.split(",").map(lambda values: "truck" in values).any():
        modes.add("truck")
    border_endpoints.validate_routing_core(links, modes).to_csv(
        Path(context.path()) / "terminal_connectivity.csv", index=False)
    path = Path(context.path()) / "network.xml.gz"
    geometry = Path(context.path()) / "network_geometry.csv"
    shutil.copyfile(core, path)
    shutil.copyfile(source["geometry"], geometry)
    if terminals:
        border_endpoints._append_network(path, terminals)
        with geometry.open("a", newline="") as stream:
            csv.writer(stream).writerows((row["link_id"], row["geometry"]) for row in terminals)

    # Return one consistent network/geometry/schedule contract to every consumer.

    result.update(network=str(path), geometry=str(geometry), terminals=pd.DataFrame(terminals),
                  terminal_errors=pd.DataFrame(errors, columns=["link_id", "direction", "reason"]))
    result["terminals"].to_parquet(Path(context.path()) / "terminals.parquet", index=False)
    return result


def validate(context):
    digest = hashlib.sha256(Path(border_endpoints.__file__).read_bytes())
    digest.update(Path(__file__).with_name("FinalizeNetwork.java").read_bytes())
    return digest.hexdigest()
