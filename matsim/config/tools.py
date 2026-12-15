"""Shared XML editing and MATSim configuration helpers."""
from lxml import etree
import re
import glob
from numbers import Integral, Real
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
import shutil
import tempfile
import os.path
import pandas as pd
import gzip

from utils.gtfs_router.feed import ROUTES_FILE
from utils.gtfs_router.lemanpass import JAVA_FILES as LEMANPASS_FILES
from utils.gtfs_router.od_fares import FARES_FILE as OD_FARES_FILE, STOPS_FILE as OD_STOPS_FILE


TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off", ""})
# The config module of the PT pricing (SwissPtPricingConfigGroup in eqasim-java), and its former name: read_config
# renames a ptZones module of an older config, which Java still reads with a warning
PT_PRICING_MODULE = "ptPricing"
PT_PRICING_DIRECTORY = "tPricing"
LEGACY_PT_PRICING_MODULE = "ptZones"
# The PT pricing inputs of a scenario (data.pt_pricing.pt_pricing), by their parameter of the ptPricing module: the
# fare zones of the stops, the SBB distances, the fare description and the Léman Pass tables (see
# utils.gtfs_router.lemanpass.write_java_tables), all inside the scenario tPricing folder
# The parameter of each Léman Pass table (the names of the tables are those of LEMANPASS_FILES)
LEMANPASS_PARAMETERS = {
    "products": "lemanPassProductsPath",
    "stations": "lemanPassStationsPath",
}
# The other tables for eqasim-java, by their name in the result of data.pt_pricing.pt_pricing: the stops and pairs of
# the lines priced by origin and destination (header only without them), and the routes of the feed (for the fares by
# operator and by distance). With the Léman Pass tables, the tables of the result
PRICING_TABLE_FILES = {"od_stops": OD_STOPS_FILE, "od_fares": OD_FARES_FILE, "routes": ROUTES_FILE}
PRICING_TABLE_PARAMETERS = {"od_stops": "odStopsPath", "od_fares": "odFaresPath", "routes": "ptRoutesPath"}
PRICING_TABLE_COLUMNS = {"od_stops": ["route_id", "line", "stop_id", "label"],
                         "od_fares": ["line", "from_label", "to_label", "fare_class"],
                         "routes": ["route_id", "name", "mode", "agency"]}
TABLE_FILES = {**LEMANPASS_FILES, **PRICING_TABLE_FILES}
TABLE_PARAMETERS = {**LEMANPASS_PARAMETERS, **PRICING_TABLE_PARAMETERS}
PT_PRICING_FILES = {
    "ptZonesFilePath": "gtfs_zones.csv",
    "sbbDistancesPath": "SBB_all_distances.csv",
    "pricingDescriptionPath": "pricingDescription.xml",
    **{parameter: TABLE_FILES[name] for name, parameter in TABLE_PARAMETERS.items()},
}


def compression_variants(path):
    """Return gzip, Zstandard and plain variants of one logical filename."""
    path = os.fspath(path)
    base = path[:-4] if path.endswith(".zst") else path[:-3] if path.endswith(".gz") else path
    # Preserve legacy preference when both copies are present; never count both.
    return [base + ".gz", base + ".zst", base]


def resolve_output_file(path, required=True):
    """Resolve each file independently, including mixed-compression folders."""
    for candidate in compression_variants(path):
        if Path(candidate).is_file():
            return candidate
    if required:
        raise FileNotFoundError(f"No output file found; tried {compression_variants(path)}")
    return os.fspath(path)


def glob_output_files(pattern):
    """Find compressed/uncompressed variants, once per logical output file."""
    selected = {}
    for variant in compression_variants(pattern):
        for path in sorted(glob.glob(variant, recursive=True)):
            if Path(path).is_file():
                base = compression_variants(path)[-1]
                selected.setdefault(base, path)
    return list(selected.values())


def find_simulation_output(directory, filename):
    direct = resolve_output_file(Path(directory) / filename, required=False)
    if Path(direct).is_file():
        return direct
    # output_events.xml -> ITERS/it.N/N.events.xml (not *.xml).
    base = Path(compression_variants(filename)[-1]).name.removeprefix("output_")
    candidates = glob_output_files(Path(directory) / "ITERS" / "**" / f"*.{base}")
    if not candidates:
        raise FileNotFoundError(f"No {filename} (.gz/.zst/plain) in {directory} or ITERS")
    return max(candidates, key=os.path.getmtime)


def scenario_input_parameters(directory, prefix):
    """Relative config inputs matching the files actually present in a scenario."""
    filenames = {
        "plans.inputPlansFile": "population.xml",
        "households.inputFile": "households.xml",
        "facilities.inputFacilitiesFile": "facilities.xml",
        "network.inputNetworkFile": "network.xml",
        "transit.transitScheduleFile": "transit_schedule.xml",
        "transit.vehiclesFile": "transit_vehicles.xml",
        "vehicles.vehiclesFile": "vehicles.xml",
    }
    return {parameter: Path(resolve_output_file(Path(directory) / (prefix + filename))).name
            for parameter, filename in filenames.items()}


def parse_boolean(value, option_name="value"):
    """Parse booleans without treating non-empty strings such as ``"no"`` as true."""
    if isinstance(value, bool):
        return value

    if isinstance(value, Integral):
        if value in (0, 1):
            return bool(value)

    if isinstance(value, Real):
        if value in (0.0, 1.0):
            return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in TRUE_VALUES:
            return True
        if normalized in FALSE_VALUES:
            return False

    raise ValueError(f"{option_name} must be a boolean value, got {value!r}")


def java_boolean(value, option_name="value"):
    return "true" if parse_boolean(value, option_name) else "false"



def read_config(path):
    tree = etree.parse(str(path), etree.XMLParser(load_dtd=False, no_network=True,
                                                 resolve_entities=False, remove_blank_text=True))
    rename_legacy_pt_pricing_module(tree)
    return tree


def rename_legacy_pt_pricing_module(tree):
    """Rename the ptZones module of an older config to ptPricing. If the config has both, the parameters of ptPricing
    are kept and those only in ptZones are moved into it."""
    root = tree.getroot() if hasattr(tree, "getroot") else tree
    for legacy in root.findall(f"module[@name='{LEGACY_PT_PRICING_MODULE}']"):
        module = root.find(f"module[@name='{PT_PRICING_MODULE}']")
        if module is None:
            legacy.set("name", PT_PRICING_MODULE)
            continue
        names = {param.get("name") for param in module.findall("param")}
        for param in legacy.findall("param"):
            if param.get("name") not in names:
                module.append(param)
        root.remove(legacy)


def write_config(tree, path):
    _remove_duplicate_config_elements(tree.getroot())
    etree.indent(tree, space="    ")
    tree.write(str(path), xml_declaration=True, encoding="UTF-8", pretty_print=True,
               doctype=tree.docinfo.doctype)


def get_module(tree, name):
    root = tree.getroot() if hasattr(tree, "getroot") else tree
    module = root.find(f"module[@name='{name}']")
    return module if module is not None else etree.SubElement(root, "module", name=name)


def get_param(name, parent):
    return parent.find(f"param[@name='{name}']")


def set_param(name, value, parent):
    parameter = get_param(name, parent)
    if parameter is None:
        parameter = etree.SubElement(parent, "param", name=name)
    parameter.set("value", _xml_value(value))
    return parameter


def get_parameter_set(parent, kind, match=None):
    """Upsert a parameter set by its identifying fields, retaining other sets."""
    match = match or {}
    matches = [item for item in parent.findall(f"parameterset[@type='{kind}']")
               if all((p := get_param(key, item)) is not None and p.get("value") == _xml_value(value)
                      for key, value in match.items())]
    item = matches[0] if matches else etree.SubElement(parent, "parameterset", type=kind)
    for duplicate in matches[1:]:
        parent.remove(duplicate)
    for key, value in match.items():
        set_param(key, value, item)
    return item


def copy_config(source, target, params=None, input_paths=None):
    """Copy a config, optionally resolving its inputs before moving it."""
    if input_paths:
        tree = read_config(source)
        for module_path, names in input_paths.items():
            parts = module_path.split(".")
            selector = f"module[@name='{parts[0]}']"
            selector += "".join(f"/parameterset[@type='{part}']" for part in parts[1:])
            for param in tree.findall(selector + "/param"):
                value = param.get("value", "")
                if param.get("name") in names and value and value != "null":
                    param.set("value", ";".join(urljoin(Path(source).resolve().as_uri(), item.strip())
                                               for item in value.split(";") if item.strip()))
        write_config(tree, target)
    else:
        shutil.copyfile(source, target)
    if params:
        change_params(target, params, create=True)
    return str(Path(target).resolve())


def add_SBBPT_module(config_path):
    change_params(config_path, {
        "SBBTransit.deterministicServiceModes": "rail,subway,ferry,tram,funicular,cable-car,gondola,other",
        "SBBTransit.createLinkEventsInterval": 10,
    }, create=True)


def add_pt_pricing_module(config_path, directory=None, *, local=False):
    """Point the ptPricing module to the PT pricing inputs (PT_PRICING_FILES) in directory, or inside tPricing next to the config."""
    directory = (Path(directory) if directory is not None and not local else Path()) / PT_PRICING_DIRECTORY
    change_params(config_path, {f"{PT_PRICING_MODULE}.{parameter}": str(directory / filename)
                                for parameter, filename in PT_PRICING_FILES.items()}, create=True)


def write_empty_pricing_tables(directory):
    """Writes the tables of PRICING_TABLE_FILES with only their header in directory: no lines priced by origin and
    destination, no routes (eqasim-java then uses no fares by operator or by distance)."""
    for name, filename in PRICING_TABLE_FILES.items():
        pd.DataFrame(columns=PRICING_TABLE_COLUMNS[name]).to_csv(os.path.join(directory, filename), index=False)


def pt_pricing_paths(pricing):
    """Resolve the folder contract, accepting older cached stage tuples on read."""
    if isinstance(pricing, (str, os.PathLike)):
        folder = Path(pricing)
        if (folder / PT_PRICING_DIRECTORY).is_dir():
            folder = folder / PT_PRICING_DIRECTORY
        return {parameter: folder / filename for parameter, filename in PT_PRICING_FILES.items()}
    sbb, zones, description, tables = pricing
    return {"sbbDistancesPath": Path(sbb), "ptZonesFilePath": Path(zones),
            "pricingDescriptionPath": Path(description),
            **{TABLE_PARAMETERS[name]: Path(path) for name, path in tables.items()}}


def copy_pt_pricing_files(pricing, directory):
    """Copy a complete bundle to scenario/tPricing, without editing upstream inputs."""
    destination = Path(directory) / PT_PRICING_DIRECTORY
    sources = pt_pricing_paths(pricing)
    if not isinstance(pricing, (str, os.PathLike)):
        # Fill absent keys in older cached tuples without touching supplied files.
        from utils.gtfs_router.lemanpass import write_java_tables
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temporary:
            write_empty_pricing_tables(temporary)
            write_java_tables(None, temporary)
            for name, parameter in TABLE_PARAMETERS.items():
                if parameter not in sources:
                    target = destination / TABLE_FILES[name]
                    shutil.copyfile(Path(temporary) / TABLE_FILES[name], target)
                    sources[parameter] = target
    missing = [str(sources.get(parameter, filename)) for parameter, filename in PT_PRICING_FILES.items()
               if parameter not in sources or not sources[parameter].is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete PT pricing bundle: {missing}")
    source = next(iter(sources.values())).parent
    if isinstance(pricing, (str, os.PathLike)) and source.name == PT_PRICING_DIRECTORY:
        if source.resolve() != destination.resolve():
            shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        destination.mkdir(parents=True, exist_ok=True)
        for parameter, filename in PT_PRICING_FILES.items():
            if sources[parameter].resolve() != (destination / filename).resolve():
                shutil.copyfile(sources[parameter], destination / filename)
    return destination


def scenario_pt_pricing_sources(config_path, base=None):
    """Resolve every configured file without modifying the scenario or its cache."""
    config_path = Path(config_path).resolve()
    base = Path(base) if base is not None else config_path.parent
    module = read_config(config_path).find(f"module[@name='{PT_PRICING_MODULE}']")
    values = {} if module is None else {p.get('name'): p.get('value') for p in module.findall('param')}
    sources = {}
    for parameter, filename in PT_PRICING_FILES.items():
        value = values.get(parameter)
        candidates = []
        if value and value != 'null':
            parsed = urlparse(value)
            path = Path(unquote(parsed.path)) if parsed.scheme == 'file' else Path(value)
            candidates.append(path if path.is_absolute() else config_path.parent / path)
            if not path.is_absolute():
                candidates.append(base / path)
        candidates += [base / PT_PRICING_DIRECTORY / filename, base / filename]
        source = next((p for p in candidates if p.is_file()), None)
        if source is None and (value not in (None, '', 'null') or filename not in TABLE_FILES.values()):
            raise FileNotFoundError(f"Missing PT pricing input {parameter}: {candidates}")
        sources[parameter] = source
    return sources


def copy_scenario_pt_pricing(config_path, directory, base=None):
    """Collect every configured pricing input, including legacy flat scenarios.

    Explicit missing inputs fail; only tables absent from older configs receive
    header-only defaults. All paths in new configs point to the copied bundle.
    """
    sources = scenario_pt_pricing_sources(config_path, base)
    folders = {source.parent.resolve() for source in sources.values() if source is not None}
    if len(folders) == 1 and next(iter(folders)).name == PT_PRICING_DIRECTORY and all(source is not None and source.name == PT_PRICING_FILES[parameter]
                                  for parameter, source in sources.items()):
        return copy_pt_pricing_files(next(iter(folders)), directory)
    destination = Path(directory) / PT_PRICING_DIRECTORY
    destination.mkdir(parents=True, exist_ok=True)
    # Legacy configs predate the optional fare tables. Generate only missing defaults.
    from utils.gtfs_router.lemanpass import write_java_tables
    with tempfile.TemporaryDirectory() as temporary:
        write_empty_pricing_tables(temporary)
        write_java_tables(None, temporary)
        for parameter, filename in PT_PRICING_FILES.items():
            source = sources[parameter] or Path(temporary) / filename
            target = destination / filename
            if source.resolve() != target.resolve():
                shutil.copyfile(source, target)
    return destination


def adjust_pt_routing_parameters(config_path, parameters):
    tree = read_config(config_path)
    raptor = get_module(tree, "eqasim:raptor")
    for name, value in parameters.items():
        if not name.startswith("raptorPenalties:"):
            set_param(name, round(value, 3), raptor)
    swiss_raptor = get_module(tree, "swissRailRaptor")
    modes = ["bus", "rail", "subway", "ferry", "tram", "funicular", "cable-car", "gondola", "other"]
    for origin in modes:
        for destination in modes:
            kind = "rail" if origin == destination == "rail" else "intermodal" if "rail" in (origin, destination) else "other"
            item = get_parameter_set(swiss_raptor, "modeToModeTransferPenalty",
                                     {"fromMode": origin, "toMode": destination})
            set_param("transferPenalty", round(parameters[f"raptorPenalties:transfer_{kind}"], 3), item)
    write_config(tree, config_path)


def add_airport_population(config_path):
    """Keep airport replanning fixed while sharing the default scoring settings."""

    tree = read_config(config_path)
    replanning = get_module(tree, "replanning")
    for item in list(replanning):
        param = get_param("subpopulation", item)
        if param is not None and param.get("value") == "airport":
            replanning.remove(item)
    for strategy, weight in [("ReRoute", 0.05), ("KeepLastSelected", 0.95)]:
        item = get_parameter_set(replanning, "strategysettings", {
            "subpopulation": "airport", "strategyName": strategy,
        })
        set_param("weight", weight, item)

    # Airport travellers use the default scoring parameters. Remove stale
    # airport-specific sets when updating a config generated by earlier code.
    scoring = get_module(tree, "scoring")
    for item in list(scoring.findall("parameterset[@type='scoringParameters']")):
        param = get_param("subpopulation", item)
        if param is not None and param.get("value") == "airport":
            scoring.remove(item)
    write_config(tree, config_path)


def disable_population_inputs(config_path):
    change_params(config_path, {
        "facilities.inputFacilitiesFile": None, "households.inputFile": None,
        "plans.inputPlansFile": None, "vehicles.vehiclesFile": None,
        "DiscreteModeChoice.modeAvailability": "SwissModeAvailability",
    }, create=True)
    # Routing-only consumers have no freight or airport population.
    tree = read_config(config_path)
    for module in tree.findall("module[@name='replanning']"):
        for item in list(module):
            if (p := get_param("subpopulation", item)) is not None and p.get("value") in {"freight", "airport"}:
                module.remove(item)
    write_config(tree, config_path)


_PATH_SEGMENT = re.compile(r"^(?P<name>.+?)(?:\[(?P<index>\d+)\])?$")
_DEDUPLICATED_TAGS = {"module", "parameterset", "param"}

############### changing the config #####################
def change_params(config_path, params, output_path=None, create=False):
    """Change parameters in a MATSim XML configuration file.

    ``params`` is an iterable of ``(path, value)`` pairs (a dictionary is also
    accepted). Paths are dot-separated and may contain any number of nested
    modules or parameter sets, for example::

        controller.lastIteration
        DiscreteModeChoice.selector:MultinomialLogit.maximumUtility
        parentModule.childModule.someParameterSet.parameterName

    A path component matches either ``<module name="...">`` or
    ``<parameterset type="...">``. If several sibling containers have the
    same name/type, all are changed by default. Append a zero-based index to
    select one of them, e.g. ``transitRouter.penalty[2].transferPenalty``.

    Values are converted to strings. Booleans and ``None`` use MATSim's usual
    XML spellings: ``true``/``false`` and ``null``.

    Before saving, semantically identical sibling modules, parameter sets, and
    parameters are collapsed to their first occurrence. Parameter sets of the
    same type that contain different values are preserved.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"MATSim config file does not exist: {config_path}")

    if output_path is None:
        output_path = config_path

    tree = read_config(config_path)
    changes = params.items() if hasattr(params, "items") else params

    for param in changes:
        change_param(tree, param, create=create)

    write_config(tree, output_path)


def change_param(tree, param, create=False):
    """Apply one ``(path, value)`` parameter change to a tree or element."""
    try:
        param_path, param_value = param
    except (TypeError, ValueError) as error:
        raise ValueError("A parameter change must be a (path, value) pair") from error

    if not isinstance(param_path, str):
        raise TypeError("The parameter path must be a string")

    path = param_path.split(".")
    if len(path) < 2 or any(not component for component in path):
        raise ValueError(
            "The parameter path must contain at least a module and parameter "
            "name, separated by dots"
        )

    root = tree.getroot() if hasattr(tree, "getroot") else tree
    containers = [root]

    for depth, component in enumerate(path[:-1]):
        name, index = _parse_path_component(component, param_path)
        next_containers = []

        for container in containers:
            matches = [
                child for child in container if _container_name(child) == name
            ]

            if not matches and create and index in (None, 0):
                matches = [etree.SubElement(container, "module" if depth == 0 else "parameterset",
                                           **{"name" if depth == 0 else "type": name})]
            if index is None:
                next_containers.extend(matches)
            elif index < len(matches):
                next_containers.append(matches[index])

        if not next_containers:
            raise ValueError(
                f"Could not find module or parameter set {component!r} "
                f"while resolving parameter path {param_path!r}"
            )

        containers = next_containers

    param_name, param_index = _parse_path_component(path[-1], param_path)
    matching_params = []
    for container in containers:
        matches = [
            child
            for child in container
            if _local_name(child) == "param" and child.get("name") == param_name
        ]

        if not matches and create and param_index in (None, 0):
            matches = [etree.SubElement(container, "param", name=param_name)]
        if param_index is None:
            matching_params.extend(matches)
        elif param_index < len(matches):
            matching_params.append(matches[param_index])

    if not matching_params:
        raise ValueError(f"Could not find parameter {param_path!r}")

    value = _xml_value(param_value)
    for element in matching_params:
        element.set("value", value)

    return len(matching_params)


def _parse_path_component(component, full_path):
    match = _PATH_SEGMENT.fullmatch(component)
    if match is None:
        raise ValueError(
            f"Invalid component {component!r} in parameter path {full_path!r}"
        )

    index = match.group("index")
    return match.group("name"), None if index is None else int(index)


def _container_name(element):
    tag = _local_name(element)
    if tag == "module":
        return element.get("name")
    if tag == "parameterset":
        return element.get("type")
    return None


def _local_name(element):
    """Return an element's local tag name, also for namespaced XML."""
    if not isinstance(element.tag, str):
        return None
    return etree.QName(element).localname


def _xml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _remove_duplicate_config_elements(parent):
    """Recursively remove equivalent sibling MATSim configuration elements."""
    removed = 0

    # Work from the leaves upwards. Removing duplicates inside a container may
    # reveal that the complete container is itself a duplicate of a sibling.
    for child in parent:
        if isinstance(child.tag, str):
            removed += _remove_duplicate_config_elements(child)

    seen = set()
    for child in list(parent):
        if _local_name(child) not in _DEDUPLICATED_TAGS:
            continue

        signature = _semantic_element_signature(child)
        if signature in seen:
            parent.remove(child)
            removed += 1
        else:
            seen.add(signature)

    return removed


def _semantic_element_signature(element):
    """Return a hashable XML signature that ignores comments and indentation."""
    text = element.text
    if text is not None and not text.strip():
        text = None

    children = tuple(
        _semantic_element_signature(child)
        for child in element
        if isinstance(child.tag, str)
    )

    return (
        element.tag,
        tuple(sorted(element.attrib.items())),
        text,
        children,
    )



def modify_PCEs(transit_vehicles_input_path, transit_vehicles_output_path, scaling_factor):
    assert os.path.exists(transit_vehicles_input_path)

    parser = etree.XMLParser(remove_blank_text = True)
    tree   = etree.parse(transit_vehicles_input_path, parser)
    root   = tree.getroot()

    ns_uri = "{http://www.matsim.org/files/dtd}"

    for vt in root.findall(f".//{ns_uri}vehicleType"):        
        nm = vt.find(f"{ns_uri}networkMode")
        if nm is not None:
            
            pce_elem = vt.find(f"{ns_uri}passengerCarEquivalents")
            current_pce = float(pce_elem.get("pce", "1.0")) if pce_elem is not None else 1.0
            new_pce = round(scaling_factor * current_pce, 4)
            
            if pce_elem is None:
                pce_elem = etree.SubElement(vt, f"{ns_uri}passengerCarEquivalents")
            
            pce_elem.set("pce", str(new_pce))

    xml_bytes = etree.tostring(root, pretty_print=True, xml_declaration=True, encoding="UTF-8")
    with gzip.open(transit_vehicles_output_path, "wb") as f:
        f.write(xml_bytes)


def mode_shares_calibration_parameters(context, *, local=False):
    if parse_boolean(context.config("calibrate_betas_in_matsim"), "calibrate_betas_in_matsim"):
        return {
            "eqasim:calibration.activate": True,
            "eqasim:calibration.runCalibration": True,
            "eqasim:calibration.optimizer": "cmaes",
            "eqasim:calibration.metric": "mse",
            "eqasim:calibration.betaMomentum": 0.4,
            "eqasim:calibration.eqasimCachePath": (
                os.path.relpath(context.working_directory, context.path()) if local else context.working_directory),
            "eqasim:calibration.bounds": "car.alpha_u:5.0,walk.alpha_u:5.0,bike.alpha_u:5.0,cp.alpha_u:5.0,cp.travelTimeExponent:0.3,walk.travelTimeExponent:0.3,car.betaTravelTime_u_min:0.3",
            "eqasim:calibration.distanceBins": "0,451,995,1513,2400,3853,5026,6674,9261,13788,22976,1000000",
            "eqasim:calibration.maxEval": 4000,
            "eqasim:calibration.repoCommit": "7b1bf4d4c8c1fddc9d3479a96513d5c5d3268294",
            "eqasim:calibration.optimizerPath": "optimizer",
            "eqasim:termination.threshold": 0.0000001,
        }
    if not parse_boolean(context.config("calibrate_alphas_in_matsim"), "calibrate_alphas_in_matsim"):
        return {}
    if local:
        prefix = context.config("output_prefix")
        global_shares = Path(context.path()) / f"{prefix}global_mode_shares.csv"
        cantonal_shares = f"{prefix}cantonal_mode_shares.csv"
    else:
        global_shares, cantonal_shares = context.stage("data.microcensus.shares")
    shares = pd.read_csv(global_shares).set_index("mode")
    params = {
        "eqasim:alphaCalibration.activate": True,
        "eqasim:alphaCalibration.beta": 0.2,
        "eqasim:alphaCalibration.calibratedModes": "car,pt,walk,bike,car_passenger",
        "eqasim:alphaCalibration.level": context.config("alphaCalibration.level"),
        "eqasim:alphaCalibration.filePath": cantonal_shares,
        "eqasim:termination.threshold": 0.0000001,
    }
    for mode, name in (("car", "car"), ("pt", "pt"), ("walk", "walk"),
                       ("bike", "bike"), ("car_passenger", "carPassenger")):
        params[f"eqasim:alphaCalibration.{name}ModeShare"] = shares.loc[mode, "mode_share"]
    return params


def delay_parameters(context):
    traffic_lights = parse_boolean(context.config("activate_traffic_light_delays"), "activate_traffic_light_delays")
    unsignalized = parse_boolean(context.config("activate_unsignalized_intersections_delays"),
                                "activate_unsignalized_intersections_delays")
    params = {"eqasim:flow.writeFlowInterval": 1000,
              "eqasim:intersectionDelays.writeDelayInterval": 1000}
    if traffic_lights or unsignalized:
        params.update({"eqasim:intersectionDelays.activate": True,
                       "eqasim:intersectionDelays.activateTl": traffic_lights,
                       "eqasim:intersectionDelays.activateUnsignalized": unsignalized})
    return params


def regional_alpha_calibration_parameters(context):
    """Preserve the cut input plans' home-canton shares during regional runs."""
    from matsim.cutter.cantons import regional_calibration_cantons

    cantons = regional_calibration_cantons(context)
    return {
        "eqasim:alphaCalibration.activate": True,
        "eqasim:alphaCalibration.level": "keep_canton:" + ";".join(cantons),
        "eqasim:alphaCalibration.calibratedModes": "car,pt,walk,bike,car_passenger",
        "eqasim:alphaCalibration.beta": 0.2,
        "eqasim:alphaCalibration.filePath": "",
    }


def get_network_cal_config_as_bool(context):
    calibrate_network = parse_boolean(
            context.config("network_calibration.activate"), "network_calibration.activate")
    calibrate_disutilities = parse_boolean(
        context.config("network_calibration.calibrate_disutilities"),
        "network_calibration.calibrate_disutilities",
    )
    calibrate_freespeed = parse_boolean(
        context.config("network_calibration.calibrate_freespeed"),
        "network_calibration.calibrate_freespeed",
    )
    calibrate_agent_acs = parse_boolean(
        context.config("network_calibration.calibrate_agents_ascs"),
        "network_calibration.calibrate_agents_ascs",
    )
    calibrate_subpopulations = parse_boolean(
            context.config("network_calibration.calibrate_subpopulations"),
            "network_calibration.calibrate_subpopulations",
        )
    return calibrate_network, calibrate_disutilities, calibrate_freespeed, calibrate_agent_acs, calibrate_subpopulations


def get_network_calibration_objectives(context):
    calibrate_network, calibrate_disutilities, calibrate_freespeed, calibrate_agent_acs, calibrate_subpopulations = get_network_cal_config_as_bool(context)
    objective = ["penalty", "freespeed"] # Always apply stored network parameters.
    if calibrate_network and calibrate_agent_acs: objective.append("agent")
    if calibrate_network and calibrate_subpopulations: objective.append("subpopulations")
    return ",".join(objective)

def get_network_calibration_calibrate(context, ignore=None):
    calibrate_network, calibrate_disutilities, calibrate_freespeed, calibrate_agent_acs, calibrate_subpopulations = get_network_cal_config_as_bool(context)
    calibrate = []
    ignore = set(ignore) if ignore is not None else set()
    if calibrate_network and calibrate_disutilities and "penalty" not in ignore: calibrate.append("penalty")
    if calibrate_network and calibrate_freespeed and "freespeed" not in ignore: calibrate.append("freespeed")
    if calibrate_network and calibrate_agent_acs and "agent" not in ignore: calibrate.append("agent")
    if calibrate_network and calibrate_subpopulations and "subpopulations" not in ignore: calibrate.append("subpopulations")
    return ",".join(calibrate)


def network_calibration_settings(context):
    active, disutilities, freespeed, agent_ascs, subpopulations = get_network_cal_config_as_bool(context)
    if active and not (disutilities or freespeed or agent_ascs or subpopulations):
        raise ValueError("Network calibration is active but no calibration component is enabled")
    # Keep the module enabled to apply speed/penalty factors even without optimization.
    return {
        "eqasim:networkParameters.activate": True,
        "eqasim:networkParameters.correctCapacities": parse_boolean(context.config("correct_links_capacity")),
        "eqasim:networkParameters.minSpeed": context.config("minimum_speed"),
        "eqasim:networkParameters.objective": get_network_calibration_objectives(context),
        "eqasim:networkParameters.calibrate": get_network_calibration_calibrate(context),
    }


def need_counts_file(context):
    calibrate_network, calibrate_disutilities, calibrate_freespeed, calibrate_agent_acs, calibrate_subpopulations = get_network_cal_config_as_bool(context)
    return calibrate_network and (calibrate_disutilities or calibrate_agent_acs or calibrate_subpopulations)

def network_calibration_parameters(context):
    active, disutilities, freespeed, _, _ = get_network_cal_config_as_bool(context)
    params = {
        "eqasim:networkParameters.costCalibration.regionsFile": context.stage("calibration.road_regions.penalty_calibration"),
        "eqasim:networkParameters.freespeedCalibration.regionsFile": context.stage("calibration.road_regions.freespeed_calibration"),
    }
    if active and need_counts_file(context):
        params["eqasim:networkParameters.countsFile"] = context.stage("analysis.counts.target")
    if active and freespeed:
        params["eqasim:networkParameters.freespeedCalibration.observedTripsFile"] = context.stage("analysis.travel_times.APIs.target")
    return params


def mode_choice_parameter_paths(context, *, local=False):
    directory = Path() if local else Path(context.path())
    return {
        "eqasim.costParametersPath": str(directory / "cost_parameters.yml"),
        "eqasim.modeParametersPath": str(directory / "dmc_parameters.yml"),
    }


def simulation_parameters(context, *, local=False):
    """Simulation settings; local mode also copies calibration inputs beside the config."""
    vdf = parse_boolean(context.config("use_vdf"), "use_vdf")
    last_iteration = context.config("last_iteration")
    interval = max(int(last_iteration / 2), 1)
    params = {
        **mode_choice_parameter_paths(context, local=local),
        "controller.outputDirectory": "simulation_output",
        "controller.lastIteration": last_iteration,
        "controller.writeEventsInterval": interval,
        "controller.writePlansInterval": interval,
        "qsim.numberOfThreads": min(context.config("threads"), 16 if vdf else 12),
        "linkStats.writeLinkStatsInterval": last_iteration if vdf else interval,
        "linkStats.averageLinkStatsOverIterations": 8,
        "controller.writeTripsInterval": last_iteration if vdf else interval,
        # The VDF Java runner always uses schedule-based public transport.
        "eqasim.useScheduleBasedTransport": vdf or parse_boolean(context.config("useScheduleBasedTransport")),
    }
    if not vdf:
        params["scoring.writeExperiencedPlans"] = parse_boolean(context.config("writeexperiencedplans"))
    params.update(pt_analysis_parameters(context))
    params.update(mode_shares_calibration_parameters(context, local=local))
    params.update(delay_parameters(context))
    params.update(network_calibration_settings(context))
    params.update(copy_network_calibration_files(context) if local else network_calibration_parameters(context))
    return params


def pt_analysis_parameters(context):
    """When Java writes pt_passenger_counts.csv.gz and pt_link_volumes.csv.gz (ptAnalysis module).

    Each interval writes the iterations divisible by it (0: none); the counts are also written at the midpoint and
    both outputs at the last iteration, as in the Java defaults."""
    return {
        "ptAnalysis.passengerCountsInterval": int(context.config("pt_passenger_counts_interval")),
        "ptAnalysis.passengerCountsAtMidpoint": True,
        "ptAnalysis.passengerCountsAtLastIteration": True,
        "ptAnalysis.linkVolumesInterval": int(context.config("pt_link_volumes_interval")),
        "ptAnalysis.linkVolumesAtMidpoint": False,
        "ptAnalysis.linkVolumesAtLastIteration": True,
    }


def get_regions_path(path, kind="freespeed", subfolder="network_calibration_files"):
    """Find the single portable input table in an exported/prepared scenario."""
    stem = "penalties" if kind == "penalty" else "freespeed"
    relative = Path(subfolder) / f"{stem}_regions.gpkg"
    return relative.as_posix() if (Path(path) / relative).is_file() else ""


def adapt_existing_scenario(config_path, sample_size, prefix, use_freight,*,storageCapExponent=1.0):
    """Apply local sampling/input changes to an already adapted external scenario."""
    change_params(config_path, {
        "qsim.flowCapacityFactor": sample_size,
        "qsim.storageCapacityFactor": sample_size ** storageCapExponent,
        "network.inputNetworkFile": prefix + "network.xml.gz",
        "plans.inputPlansFile": prefix + "population.xml.gz",
        "facilities.inputFacilitiesFile": prefix + "facilities.xml.gz",
        "households.inputFile": prefix + "households.xml.gz",
        "transit.transitScheduleFile": prefix + "transit_schedule.xml.gz",
        "transit.vehiclesFile": prefix + "transit_vehicles.xml.gz",
        "vehicles.vehiclesFile": prefix + "vehicles.xml.gz",
    }, create=True)
    tree = read_config(config_path)
    replanning = get_module(tree, "replanning")
    for item in list(replanning):
        if (p := get_param("subpopulation", item)) is not None and p.get("value") == "freight":
            replanning.remove(item)
    groups = ["crossborder", "null"]
    if parse_boolean(use_freight):
        groups.append("freight")
    dmc_weight = sum(float(p.get("value"))
                     for item in replanning.findall("parameterset")
                     if (name := get_param("strategyName", item)) is not None and name.get("value") == "DiscreteModeChoice"
                     if (p := get_param("weight", item)) is not None)
    for group in groups:
        for strategy, weight in (("ReRoute", 0.05),
                                 ("KeepLastSelected", 0.95 - (dmc_weight if group == "null" else 0))):
            item = get_parameter_set(replanning, "strategysettings",
                                     {"subpopulation": group, "strategyName": strategy})
            set_param("weight", weight, item)
    write_config(tree, config_path)

def copy_network_calibration_files(context):
    """Copy shared tables and observations beside the config, retaining formats."""
    names = {
        "eqasim:networkParameters.countsFile": "target_counts.csv",
        "eqasim:networkParameters.freespeedCalibration.observedTripsFile": "target_travel_times.csv",
        "eqasim:networkParameters.costCalibration.regionsFile": "penalties_regions.gpkg",
        "eqasim:networkParameters.freespeedCalibration.regionsFile": "freespeed_regions.gpkg",
    }
    local = {}
    for parameter, source in network_calibration_parameters(context).items():
        relative = Path("network_calibration_files") / names[parameter]
        destination = Path(context.path()) / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        local[parameter] = relative.as_posix()
    return local
