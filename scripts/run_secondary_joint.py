"""Run a focused NN experiment with explicitly frozen, read-only cached inputs."""

import argparse
from contextlib import contextmanager
import importlib
import logging
from pathlib import Path
import sys
import yaml
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cached_configure(context):
    """A frozen boundary has no dependencies to invalidate or regenerate."""


@contextmanager
def frozen_inputs(names):
    original = {}
    try:
        for name in names:
            module = importlib.import_module(name)
            original[module] = module.configure
            module.configure = cached_configure
        yield
    finally:
        for module, configure in original.items():
            module.configure = configure


def check_registry(registry, requested):
    graph = nx.DiGraph()
    graph.add_nodes_from(registry)
    for key, stage in registry.items():
        graph.add_edges_from((dependency, key) for dependency in stage["dependencies"])
    executing = {key for key, stage in registry.items() if "required-index" in stage}
    for key in list(executing):
        executing.update(nx.descendants(graph, key))
    names = {registry[key]["wrapper"].name for key in executing}
    if names != set(requested):
        raise ValueError(
            "Unexpected focused-run closure: "
            + repr(sorted(names.symmetric_difference(requested)))
        )


def main():
    from synpp.pipeline import Synpp, process_stages

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    logging.basicConfig(level=logging.INFO)
    if not settings.get("debug") or not settings.get("secondary_nn_frozen_inputs"):
        raise ValueError(
            "This runner requires an explicit frozen-input experiment manifest"
        )
    with frozen_inputs(settings["secondary_nn_frozen_inputs"]):
        pipeline = Synpp.build_from_yml(str(args.config))
        registry = process_stages(pipeline.definitions, pipeline.config)
        check_registry(registry, settings["run"])
        if args.check:
            print("Verified focused graph:", ", ".join(settings["run"]))
        else:
            pipeline.run_pipeline(flowchart_path=pipeline.flowchart_path)


if __name__ == "__main__":
    main()
