"""Locate one explicit mode-choice result and its exact prepared tour batches."""
import json
from pathlib import Path
import pickle


def configure(context):
    context.config('analysis.mode_choice.result_path', '')
    if not context.config('analysis.mode_choice.result_path'):
        context.stage('mode_choice.run')
        context.stage('mode_choice.tours.batches')


def execute(context):

    # Resolve an existing run explicitly, or consume the configured pipeline run.

    configured = context.config('analysis.mode_choice.result_path')
    root = Path(configured).expanduser().resolve() if configured else Path(context.path('mode_choice.run')).resolve()
    files = {name: root / name for name in ('choices.parquet', 'calibration.json')}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f'Completed mode-choice result required: {path}')

    # External runs use their recorded dependency, never the newest unrelated cache.

    snapshot = root / 'analysis_manifest.json'
    if snapshot.is_file():
        manifest = json.loads(snapshot.read_text())
        if manifest.get('schema_version') != 1:
            raise ValueError(f'Unsupported mode-choice analysis manifest: {snapshot}')
        batches = [resolve_path(root, path) for path in manifest['batches']]
        stages = {name: resolve_path(root, path) for name, path in manifest.get('stage_results', {}).items()}
        settings = manifest.get('settings', {})
        for version in manifest.get('input_versions', []):
            path = Path(resolve_path(root, version['path']))
            stat = path.stat()
            if stat.st_size != version['size'] or stat.st_mtime_ns != version['mtime_ns']:
                raise ValueError(f'Recorded mode-choice analysis input changed: {path}')
    else:
        batches, stages, settings = recorded_inputs(root)
    if not batches or any(not Path(path).is_file() for path in batches):
        raise FileNotFoundError('The exact tour batches recorded for this result must remain available')
    return {'directory': str(root), 'choices': str(files['choices.parquet']),
            'calibration': str(files['calibration.json']), 'batches': list(map(str, batches)),
            'stage_results': stages, 'settings': settings}


def validate(context):
    root = context.config('analysis.mode_choice.result_path')
    if root:
        root = Path(root).expanduser().resolve()
        paths = [root / name for name in ('choices.parquet', 'calibration.json', 'network_flows.parquet',
                                        'network_person_ascs.parquet', 'network_tour_ascs.parquet', 'analysis_manifest.json')]
        manifest = root / 'analysis_manifest.json'
        if manifest.is_file():
            saved = json.loads(manifest.read_text())
            paths.extend(Path(resolve_path(root, path)) for path in saved.get('stage_results', {}).values())
            paths.extend(Path(resolve_path(root, version['path'])) for version in saved.get('input_versions', []))
        paths.append(root.parent / 'pipeline.json')
        return [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in paths if path.is_file()]


def resolve_path(root, value):
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else root / path)


def recorded_inputs(root):
    """Resolve inputs through one recorded dependency tree, without newest-cache guesses."""
    cache = root.parent
    metadata = json.loads((cache / 'pipeline.json').read_text())
    anchor = root.name.removesuffix('.cache')
    if anchor not in metadata:
        raise ValueError('This result has no completed Synpp record; provide analysis_manifest.json with its exact inputs')
    stages = recorded_stages(cache, metadata, anchor)
    batch_file = stages['mode_choice.tours.batches']
    with Path(batch_file).open('rb') as stream:
        batches = pickle.load(stream)
    settings = {}
    for name, option in [('mode_choice.data.prepare', 'include_external_population'),
                         ('analysis.mode_shares.target', 'group_income_classes_in_analysis')]:
        if name in stages:
            key = Path(stages[name]).name.removesuffix('.p')
            if option in metadata[key].get('config', {}):
                settings[option] = metadata[key]['config'][option]
    return batches, stages, settings


def recorded_stages(cache, metadata, anchor):
    """Keep one explicit artifact per stage in the result's ancestry."""
    pending, seen, selected = [anchor], set(), {}
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        record = metadata[key]
        name = key.split('__')[0]
        if name in selected and selected[name] != key:
            raise ValueError(f'Ambiguous recorded analysis input: {name}')
        selected[name] = key
        pending.extend(record.get('dependencies', {}))
    # Survey plots are a sibling of mode choice. Accept only a uniquely compatible
    # result whose shared dependencies match this population's recorded inputs.
    name = 'analysis.mode_shares.target'
    if name not in selected:
        candidates = []
        for key, record in metadata.items():
            if key.split('__')[0] != name or not (cache / (key + '.p')).is_file():
                continue
            shared = [dependency for dependency in record.get('dependencies', {})
                      if dependency.split('__')[0] in selected]
            if shared and all(selected[dependency.split('__')[0]] == dependency for dependency in shared):
                candidates.append(key)
        if len(candidates) == 1:
            selected[name] = candidates[0]
    return {name: str(cache / (key + '.p')) for name, key in selected.items()}
