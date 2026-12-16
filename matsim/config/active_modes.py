"""Active-mode strategy options and portable precomputed routing inputs."""
from pathlib import Path
import shutil
from urllib.parse import unquote, urlparse

from matsim.config import tools

STAGE = "synthesis.prepared.modes_variables"
DIRECTORY = "static_modes_routing"
MODULES = {"walk": "swissWalking", "bike": "swissCycling"}
STRATEGIES = {"walk": ("mobis", "teleportation", "precomputed"),
              "bike": ("network", "teleportation", "precomputed")}


def configure(context, mode):
    context.config(f"{mode}_routing", "precomputed")
    return strategy(context, mode)


def strategy(context, mode):
    name = f"{mode}_routing"
    value = context.config(name)
    if value not in STRATEGIES[mode]:
        raise ValueError(f"{name} must be one of {', '.join(STRATEGIES[mode])}")
    return value


def prepare(context, config_path):
    """Select the final strategies on the local config and copy the supplied tables."""
    selected = {mode: strategy(context, mode) for mode in MODULES}
    params = {f"{MODULES[mode]}.type": value for mode, value in selected.items()}
    if "precomputed" in selected.values():
        files = context.stage(STAGE)
        enabled = {mode: files[mode] for mode in MODULES if selected[mode] == "precomputed"}
        params.update(copy_scenario_files(enabled, Path(config_path).parent))
    if selected["bike"] == "precomputed":
        params["swissCycling.precomputed.routed"] = tools.parse_boolean(context.config("route_bike"), "route_bike")
    tools.change_params(config_path, params, create=True)


def file_parameters(files):
    return {f"{MODULES[mode]}.precomputed.file": str(path) for mode, path in files.items()}


def read_inputs(config_path, *fallback_directories, allow_remote=False):
    """Resolve enabled routing tables relative to the config that names them."""
    config_path = Path(config_path).resolve()
    tree = tools.read_config(config_path)
    paths = {}
    for mode, name in MODULES.items():
        module = tree.find(f"module[@name='{name}']")
        field = None if module is None else tools.get_param("type", module)
        if field is None or field.get("value") != "precomputed":
            continue
        file = module.find("parameterset[@type='precomputed']/param[@name='file']")
        value = "" if file is None else file.get("value", "").strip()
        if value in ("", "null"):
            raise ValueError(f"{name} requires a precomputed file in {config_path}")
        uri = urlparse(value)
        if uri.scheme not in ("", "file") or uri.netloc not in ("", "localhost"):
            if allow_remote:
                continue
            raise ValueError(f"Cannot copy non-local {name} routing file {value}")
        source = Path(unquote(uri.path)) if uri.scheme else Path(value)
        path = (config_path.parent / source).resolve()
        if not source.is_absolute() and not path.is_file():
            for directory in fallback_directories:
                fallback = Path(directory) / source
                if fallback.is_file():
                    path = fallback.resolve()
                    break
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} routing file {path} from {config_path}")
        paths[mode] = path
    return paths


def copy_scenario_files(selected, directory):
    """Copy the routing directory and return relative config paths for enabled modes."""
    if not selected:
        return {}
    directory = Path(directory).resolve()
    target_directory = directory / DIRECTORY
    files = scenario_files(selected)
    folders = bundle_directories(files)
    for source_directory in folders:
        if source_directory != target_directory:
            shutil.copytree(source_directory, target_directory, dirs_exist_ok=True)

    local = {}
    for mode, path in files.items():
        source = Path(path).resolve()
        # Preserve compression for files from older or separately supplied scenarios.
        suffix = source.suffix if source.suffix in (".gz", ".zst") else ""
        target = target_directory / f"{mode}.csv{suffix}"
        local[mode] = target.relative_to(directory)
        if source == target or (folders == (source.parent,) and source.name == target.name):
            continue
        target_directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return file_parameters({mode: local[mode] for mode in selected})


def scenario_files(selected):
    sources = dict(selected)
    for mode in MODULES:
        if mode in sources:
            continue
        for path in selected.values():
            companion = Path(path).with_name(f"{mode}.csv.gz")
            if companion.is_file():
                sources[mode] = companion
                break
    return sources


def bundle_directories(files):
    parents = (Path(path).resolve().parent for path in files.values())
    return tuple(dict.fromkeys(parent for parent in parents if parent.name == DIRECTORY))


def scenario_input_paths(selected):
    """List external inputs whose changes should invalidate a copied routing bundle."""
    files = scenario_files(selected)
    paths = {Path(path).resolve() for path in files.values()}
    for folder in bundle_directories(files):
        paths.update(path for path in folder.rglob("*") if path.is_file())
    return sorted(paths)
