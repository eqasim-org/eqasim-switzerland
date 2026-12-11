"""Active-mode strategy options and portable precomputed routing inputs."""
from pathlib import Path
import shutil
from urllib.parse import unquote, urlparse

from matsim.config import tools

STAGE = "synthesis.prepared.modes_variables"
MODULES = {"walk": "swissWalking", "bike": "swissCycling"}
STRATEGIES = {"walk": ("mobis", "teleportation", "precomputed"),
              "bike": ("network", "teleportation", "precomputed")}
INPUT_PATHS = {f"{module}.precomputed": ("file",) for module in MODULES.values()}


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
        local = copy_files(context.stage(STAGE), Path(config_path).parent)
        params.update(file_parameters({mode: local[mode].name for mode in MODULES
                                       if selected[mode] == "precomputed"}))
    if selected["bike"] == "precomputed":
        params["swissCycling.precomputed.routed"] = tools.parse_boolean(context.config("route_bike"), "route_bike")
    tools.change_params(config_path, params, create=True)


def file_parameters(files):
    return {f"{MODULES[mode]}.precomputed.file": str(path) for mode, path in files.items()}


def read_inputs(config_path, fallback_directory=None):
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
            raise ValueError(f"Cannot copy non-local {name} routing file {value}")
        source = Path(unquote(uri.path)) if uri.scheme else Path(value)
        path = (config_path.parent / source).resolve()
        if not source.is_absolute() and fallback_directory is not None and not path.is_file():
            fallback = Path(fallback_directory) / source
            if fallback.is_file():
                path = fallback.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} routing file {path} from {config_path}")
        paths[mode] = path
    return paths


def copy_scenario_files(selected, directory):
    """Carry both generated tables when available and return local references for enabled modes."""
    local = copy_files(scenario_files(selected), directory)
    return file_parameters({mode: local[mode].name for mode in selected})


def scenario_files(selected):
    sources = dict(selected)
    for mode in MODULES:
        if mode in sources:
            continue
        for path in selected.values():
            companion = path.with_name(f"{mode}.csv.gz")
            if companion.is_file():
                sources[mode] = companion
                break
    return sources


def copy_files(files, directory):
    local = {}
    for mode, path in files.items():
        source = Path(path)
        # Preserve compression when copying a separately supplied scenario.
        suffix = source.suffix if source.suffix in (".gz", ".zst") else ""
        target = Path(directory) / f"{mode}.csv{suffix}"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        local[mode] = target
    return local
