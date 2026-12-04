"""Run established cross-border algorithms once and expose their table results."""
from pathlib import Path
import csv
import gzip
import json
import shutil

import pandas as pd
from lxml import etree

from data.cross_border.count_assignment_inputs import assigned_reference
from matsim.config import tools, config as shared_config
from matsim.runtime import eqasim
from matsim.simulation import cross_border_links, border_endpoints, border_route_choice, gotthard_transit
from . import bridge, updates, route_export


def process(context, source):
    directory = Path(context.path())
    final = context.stage("matsim.scenario.network.final")
    core = final["core_network"]
    geometry = final["core_geometry"]
    destinations = context.stage("data.cross_border.destinations") if context.config("include_cross_border") else None
    assignments = cross_border_links.build_directional_border_link_table(
        destinations, assigned_reference(context), core,
        context.stage("data.spatial.swiss_border"), geometry_path=geometry, context=context)
    links = {} if assignments.empty else assignments.set_index("facility_id").link_id.astype(str).to_dict()
    if not assignments.empty:
        import geopandas as gpd
        assignments["link_geometry"] = gpd.GeoSeries(assignments.link_geometry, crs=2056)
        assignments.to_parquet(directory / "directional_assignments.parquet", index=False)
    population_path, facilities_path = bridge.write_inputs(context, source, directory)
    with gzip.open(population_path, "rb") as stream:
        has_people = any(True for _ in etree.iterparse(stream, events=("end",), tag="person"))
    if not has_people:
        facilities = source["facilities"].facilities.copy()
        facilities["link_id"] = facilities.facility_id.astype(str).map(links)
        from dataclasses import replace
        return dict(source, facilities=replace(source["facilities"], facilities=facilities), assignments=assignments, routes=None)

    # Assign interior activity links exactly as the previous MATSim preparation did.
    eqasim.run(context, "org.eqasim.core.scenario.preparation.RunPreparation", [
        "--input-facilities-path", str(facilities_path), "--output-facilities-path", "facilities.xml.gz",
        "--input-population-path", str(population_path), "--output-population-path", "population.xml.gz",
        "--input-network-path", core, "--output-network-path", "core_network.xml.gz",
        "--threads", context.config("threads")])
    (directory / "core_network.xml.gz").unlink()
    population_path = directory / "population.xml.gz"
    facilities_path = directory / "facilities.xml.gz"
    cross_border_links._patch_facilities_xml(facilities_path, links)
    cross_border_links._patch_population_xml(population_path, links)

    # Preserve grouped-crossing repairs and their turn-aware Java route queries.
    if context.config("cross_border_route_repair"):
        destinations = border_route_choice.repair_grouped_crossings(
            context, core, population_path, facilities_path,
            geometry, links, destinations=destinations if context.config("cross_border_boundary_endpoints") else None)

    # Apply the same endpoint/time patches, selecting prebuilt final-network terminals.
    if context.config("include_cross_border") and context.config("cross_border_boundary_endpoints"):
        selected = border_endpoints.select_visitors(destinations,
            context.stage("data.cross_border.population"),
            context.stage("data.cross_border.generate_cross_border_traffic")[0],
            context.stage("data.cross_border.through_crossings"))
        terminals = {}
        for row in final["terminals"].to_dict("records"):
            direction = "in" if row["link_id"].startswith("borderEndpoint:in:") else "out"
            terminals[direction, row["reference_link"]] = row
        errors = {(row.direction, row.link_id): row.reason for row in final["terminal_errors"].itertuples(index=False)}
        report, used = border_endpoints._patch_population(population_path, selected, terminals, errors, links)
        report.to_csv(directory / "border_endpoints_persons.csv", index=False)
        pd.DataFrame([{**row, "activity_types": ";".join(sorted(row["activity_types"]))}
                      for row in used]).to_csv(directory / "border_endpoints_links.csv", index=False)
        if used:
            border_endpoints._append_facilities(facilities_path, used)

    # Route only the relevant car plans for optional whole-journey Gotthard balancing.
    copies = {}
    if context.config("cross_border_gotthard_transit_target") is not None:
        route(context, source, directory, final, population_path, facilities_path)
        copies = balance(context, source["population"], directory, links, final["network"])
    result = updates.corrected_tables(source, population_path, facilities_path, links, copies)
    result["assignments"] = assignments
    result["routes"] = route_export.export_routes(directory, copies) if context.config("cross_border_gotthard_transit_target") is not None else None
    return result


def route(context, source, directory, final, population, facilities):
    households, vehicles = bridge.write_auxiliary(context, source, directory)
    for src, name in zip(context.stage("dmc.parameter_files"), ("dmc_parameters.yml", "cost_parameters.yml")):
        shutil.copyfile(src, directory / name)
    for src, name in zip(context.stage("data.pt_pricing.pt_pricing"),
                         ("SBB_all_distances.csv", "gtfs_zones.csv", "pricingDescription.xml")):
        shutil.copyfile(src, directory / name)
    config = directory / "routing_config.xml"
    tools.copy_config(context.stage("matsim.config.config"), config)
    shared_config.adapt_for_routing(context, config, local=True)
    tools.change_params(config, {
        "plans.inputPlansFile": str(population), "facilities.inputFacilitiesFile": str(facilities),
        "network.inputNetworkFile": final["network"], "households.inputFile": households,
        "vehicles.vehiclesFile": vehicles, "transit.transitScheduleFile": final["schedule"],
        "transit.vehiclesFile": final["vehicles"], "routing.networkRouteConsistencyCheck": "disable",
        "eqasim:alphaCalibration.activate": False, "eqasim:calibration.activate": False,
        "eqasim:calibration.runCalibration": False,
        "eqasim:networkParameters.costCalibration.version": context.config("network_calibration.disutilities_code_version"),
        "eqasim:networkParameters.costCalibration.regionsFile": context.stage("calibration.road_regions.penalty_calibration"),
        "eqasim:networkParameters.freespeedCalibration.regionsFile": context.stage("calibration.road_regions.freespeed_calibration"),
    }, create=True)
    eqasim.run(context, "org.eqasim.core.scenario.routing.RunPopulationRouting", [
        "--config-path", str(config), "--output-path", str(directory / "routed_population.xml.gz"),
        "--threads", context.config("threads"), "--modes", "car",
        "--eqasim-configurator", "org.eqasim.switzerland.ch_cmdp.SwitzerlandConfigurator"])


def balance(context, population, directory, border_links, network):
    with (directory / "border_endpoints_persons.csv").open() as stream:
        metadata = {row["person_id"]: row for row in csv.DictReader(stream)}
    points = context.stage("data.cross_border.interview_places")
    ids = points.loc[points.label.eq("road") & points.interview_place.eq(gotthard_transit.CHIASSO), "border_crossing_point_id"]
    chiasso = {str(border_links[f]) for point in ids for f in (point + "_entry", point + "_exit") if f in border_links}
    screenline = gotthard_transit.screenline(network, context=context)
    before, journeys, total, largest, chiasso_site = gotthard_transit.inventory(
        directory / "routed_population.xml.gz", metadata, screenline, chiasso)
    # Preserve the national maximum-ID reservation even though only border plans were routed.
    identifiers = population.persons.person_id.astype(str).tolist()
    for frame in (population.airport_trips, population.background_crossings):
        if frame is not None and "agent_id" in frame:
            identifiers.extend(frame.agent_id.astype(str))
    largest = max([largest] + [int(value) for value in identifiers if value.isdecimal()])
    sample = context.config("input_downsampling")
    target = context.config("cross_border_gotthard_transit_target")
    targets = context.config("cross_border_car_crossing_targets") or {}
    chiasso_target = targets.get(gotthard_transit.CHIASSO)
    goal = round(sample * target)
    chi_goal = round(sample * chiasso_target) if chiasso_target is not None else None
    deltas = gotthard_transit.balance(before, journeys, total, goal, chiasso_site, chi_goal)
    copies = gotthard_transit.person_changes(journeys, deltas, largest, context.config("random_seed"))
    after = before.copy()
    tunnel_after = total
    for (_, passes, ends), delta in deltas.items():
        tunnel_after += passes * delta
        for site in ends:
            after[site] += delta
    if tunnel_after != goal or any(abs(after[site] - (chi_goal if site == chiasso_site and chi_goal is not None
                                                   else before[site])) > 1 for site in after):
        raise ValueError("Integer Gotthard solution failed its passage controls")
    rows = [("removed", pid, pid, metadata[pid]["label"]) for pid, ids in sorted(copies.items()) if not ids]
    rows += [("added", new, pid, metadata[pid]["label"]) for pid, ids in sorted(copies.items()) for new in ids[1:]]
    pd.DataFrame(rows, columns=["action", "person_id", "source_person_id", "label"]).to_csv(directory / "gotthard_transit_people.csv", index=False)
    pd.DataFrame([dict(gateway_link=site, is_chiasso=site == chiasso_site, sample_before=before[site],
                       sample_target=chi_goal if site == chiasso_site and chi_goal is not None else before[site], sample_after=after[site])
                  for site in sorted(after)]).to_csv(directory / "gotthard_transit_gateways.csv", index=False)
    summary = dict(screenline_links=sorted(screenline), sample_fraction=sample, daily_target=target,
                   sample_before=total, sample_target=goal, sample_after=tunnel_after,
                   chiasso_sample_before=before[chiasso_site] if chiasso_site else None,
                   chiasso_sample_after=after[chiasso_site] if chiasso_site else None, chiasso_sample_target=chi_goal)
    (directory / "gotthard_transit.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Keep per-person endpoint diagnostics aligned with added/removed journeys.
    if copies:
        report = pd.read_csv(directory / "border_endpoints_persons.csv", dtype={"person_id": str})
        report = updates.replicate(report, "person_id", copies)
        report.to_csv(directory / "border_endpoints_persons.csv", index=False)
    return copies
