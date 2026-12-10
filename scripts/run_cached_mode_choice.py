"""Run mode_choice.run on explicitly pinned, read-only completed stage artifacts.

This replay does not alter Synpp metadata or mark upstream stages complete. It
executes the production input-preparation and mode-choice stage functions in a
new directory, building only the current native adapters. Use a normal Synpp run
when the scenario, departures, population or network inputs need rebuilding.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import pickle
import subprocess
from time import perf_counter

import yaml


class SavedContext:
    """Load explicit fulfilled dependencies; never discover a newer cached stage."""

    def __init__(self, settings, manifest, root):
        self.pipeline_config = dict(settings)
        self.sources = manifest['stage_results']
        self.root = Path(root).resolve()
        self.working_directory = str(self.root)
        self.current = 'mode_choice.run'
        self.configuring = False
        self.loaded, self.produced = {}, {}

    def config(self, name, *default, **kwargs):
        if name not in self.pipeline_config:
            if not default and 'default' not in kwargs:
                raise KeyError(f'Missing saved-run setting: {name}')
            self.pipeline_config[name] = default[0] if default else kwargs['default']
        return self.pipeline_config[name]

    def stage(self, name, **kwargs):
        if self.configuring:
            return None
        if name in self.produced:
            return self.produced[name]
        if name not in self.loaded:
            if name not in self.sources:
                raise ValueError(f'Missing pinned dependency {name}; no upstream stage will be executed')
            with Path(self.sources[name]).open('rb') as stream:
                self.loaded[name] = pickle.load(stream)
        return self.loaded[name]

    def path(self, name=None):
        if name is None:
            result = self.root / (self.current + '__replay.cache')
            result.mkdir(parents=True, exist_ok=True)
            return str(result)
        if name in self.sources:
            return str(Path(self.sources[name]).with_suffix('.cache'))
        return str(self.root / (name + '__replay.cache'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    manifest = json.loads(args.inputs.read_text())
    for item in manifest['input_versions']:
        stat = Path(item['path']).stat()
        if stat.st_size != item['size'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError(f'Pinned input changed: {item["path"]}')
    context = SavedContext(settings['config'], manifest, settings['working_directory'])
    from mode_choice import run
    from mode_choice.calibration.network_calibration.rerouting import inputs
    context.configuring = True
    run.configure(context)
    inputs.configure(context)
    if context.config('mode_choice_routing_calibration_enabled'):
        from mode_choice.routing.native import features
        from mode_choice.calibration.routing_calibration import preprocessing
        features.configure(context)
        preprocessing.configure(context)
    context.configuring = False
    if args.check:
        print(f'Validated {len(manifest["stage_results"])} pinned stage results; no upstream execution')
        return
    if (Path(context.path()) / 'calibration.json').exists():
        raise FileExistsError('This replay already contains a completed fit; use a fresh working_directory')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(name)s:%(message)s', force=True)
    logger = logging.getLogger(__name__)
    started = perf_counter()
    context.root.mkdir(parents=True, exist_ok=True)
    summary = {'job_id': os.environ.get('SLURM_JOB_ID'), 'status': 'running', 'config': str(args.config)}
    try:
        # Compile fresh adapters against the fulfilled, immutable RoutingKit library.
        binary = context.root / 'road_assignment'
        library = Path(manifest['routingkit'])
        source = Path(run.__file__).parent / 'routing/native/cpp/main.cpp'
        with (context.root / 'native_build.log').open('w') as log:
            subprocess.run(['g++', '-std=c++17', '-O3', '-DNDEBUG', '-fopenmp', '-I'+str(library/'include'),
                            str(source), str(library/'lib/libroutingkit.a'), '-lz', '-lpthread', '-o', str(binary)],
                           check=True, stdout=log, stderr=log)
            from mode_choice.routing.native.runtime import build_memory
            build_memory(library, binary.with_suffix('.so'), log=log)
            from mode_choice.calibration.network_calibration.runtime import build
            kernel = build(context.root / 'tour_moments.so', log=log)
        context.produced['mode_choice.routing.native.runtime'] = str(binary)
        context.produced['mode_choice.calibration.network_calibration.runtime'] = str(kernel)

        # Prepare static attributes once, then release the large fulfilled input frames.
        context.current = 'mode_choice.calibration.network_calibration.rerouting.inputs'
        context.produced[context.current] = inputs.execute(context)
        context.loaded.clear()
        if context.config('mode_choice_routing_calibration_enabled'):
            # Build static routing features/count indices once from the pinned scenario.
            for name, stage in (
                    ('mode_choice.routing.native.features', features),
                    ('mode_choice.calibration.routing_calibration.preprocessing', preprocessing)):
                context.current = name
                context.produced[name] = stage.execute(context)
                context.loaded.clear()
        context.current = 'mode_choice.run'
        logger.info('Executing mode_choice.run with %d threads; cached routing warm start, debug=false', context.config('threads'))
        result = run.execute(context)
        del result
        root = Path(context.path())
        pointer = json.loads((root / 'network_routing.json').read_text())
        (root / 'analysis_manifest.json').write_text(json.dumps({
            'schema_version': 1, 'batches': pointer['batches'], 'stage_results': manifest['stage_results'],
            'settings': {'include_external_population': context.config('include_external_population'),
                         'group_income_classes_in_analysis': context.pipeline_config.get('group_income_classes_in_analysis', False)}}, indent=2)+'\n')
        report = json.loads((root / 'calibration.json').read_text())
        summary.update(status='completed', directory=str(root), network=report['network']['realized_diagnostics'])
        logger.info('Completed probability-based network rerouting: %s', summary)
    except BaseException as error:
        summary.update(status='failed', error_type=type(error).__name__, error=str(error))
        logger.exception('Saved-input mode choice failed')
        raise
    finally:
        summary['seconds'] = perf_counter() - started
        (context.root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
