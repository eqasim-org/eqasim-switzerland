"""Replay the final network calibration without re-estimating or rerouting."""

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from dmc.parameters import Parameters
from mode_choice.calibration.network_calibration.native_kernel import NativeMoments
from mode_choice.calibration.routing_calibration.calibration import asc_offsets
from mode_choice.defaults import Defaults, CALIBRATION_DEFAULTS, MODES, RUN_DEFAULTS
from mode_choice.selection.expectations import TourExpectations
from mode_choice.selection.mode_choice import ModeChoice
from mode_choice.selection.sampler import TourSampler
from scripts.monitoring import monitored

SAMPLER_OPTIONS = dict(method='sampling_method', group_size='sampling_group_size',
                       backend='sampling_backend', random_cache_max_values='random_cache_max_values',
                       random_strategy='random_strategy', max_trips='max_trips_per_tour')


def configure(context):
    for key, required in [('mode_choice_calibrate_alphas', True), ('mode_choice_calibration_level', 'network')]:
        if context.config(key, CALIBRATION_DEFAULTS[key]) != required:
            raise ValueError(f'Probability replay requires {key}={required}')
    context.stage('mode_choice.run')
    context.stage('mode_choice.tours.batches')
    context.stage('mode_choice.calibration.network_calibration.runtime')
    context.stage('dmc.parameter_files')
    context.config('random_seed')
    context.config('threads', volatile=True)
    for key in SAMPLER_OPTIONS.values():
        context.config('mode_choice_' + key, RUN_DEFAULTS['mode_choice_' + key])
    draws = context.config('mode_choice_plan_draws', Defaults.mode_choice_plan_draws)
    if type(draws) is not int or draws < 1:
        raise ValueError('mode_choice_plan_draws must be a positive integer')


@monitored
def execute(context):

    # Read the exact utility checkpoint and personal offsets from the retained fit.

    root = Path(context.path('mode_choice.run'))
    pointer = root / 'network_routing.json'
    paths = (json.loads(pointer.read_text())['batches'] if pointer.exists()
             else context.stage('mode_choice.tours.batches'))
    report = json.loads((root / 'calibration.json').read_text())['network']
    name = report.get('personal_asc_file', 'network_person_ascs.parquet')
    if not (root / name).is_file():
        raise ValueError('Plan probabilities require network-level mode-choice calibration')
    offsets = pl.read_parquet(root / name).with_columns(pl.col('person_id').cast(pl.Int64)).sort('person_id')
    choices = pl.read_parquet(root / 'choices.parquet')

    # Reuse native tour marginals and the original constrained sampler with independent draws.

    sampler = TourSampler(**{name: context.config('mode_choice_' + key)
                             for name, key in SAMPLER_OPTIONS.items()})
    native = NativeMoments(context.stage('mode_choice.calibration.network_calibration.runtime'),
                           context.config('threads'))
    engine = TourExpectations(sampler, native)
    output = []
    with ModeChoice(paths, context.config('random_seed'), sampler, cache_prepared=False) as model:
        asc_offsets(model, Parameters.from_context(context), Parameters.from_yaml(root / 'calibrated_parameters.yml'))
        for i, (path, batch) in enumerate(model.prepared_batches()):
            rows = replay(batch, path, offsets, engine, context.config('mode_choice_plan_draws'))
            target = Path(context.path()) / f'plans_{i}.parquet'
            rows.write_parquet(target)
            output.append(str(target))
            logging.getLogger('synpp').info('Plan probabilities: batch %d/%d', i + 1, len(paths))

    # Refuse stale utility files or inconsistent mode codes before publishing probabilities.

    baseline = pl.scan_parquet(output).select('trip_id', 'draw_0').collect()
    check = baseline.join(choices, on='trip_id', how='inner', validate='1:1')
    if (check.height != choices.height or check.height != baseline.height or
            not np.array_equal(np.asarray(MODES)[check['draw_0'].to_numpy()], check['mode'].to_numpy())):
        raise ValueError('Mode-choice replay differs from saved choices. Check calibration inputs and seed.')
    return output


def replay(batch, path, offsets, engine, draws):
    keys = pl.read_parquet(path, columns=['trip_id', 'person_id', 'tour_index'])
    if not keys['trip_id'].equals(batch.trip_ids['trip_id']):
        raise ValueError('Replayed utility batch changed trip order')
    # Narrow the national ASC table to the batch before the trip-level join.
    left = offsets['person_id'].search_sorted(keys['person_id'].min())
    right = offsets['person_id'].search_sorted(keys['person_id'].max(), side='right')
    local = offsets[left:right]
    personal = keys.join(local, on=[k for k in local.columns if k != 'carASC'],
                         how='left', validate='m:1', maintain_order='left')['carASC'].to_numpy()
    probabilities, _ = engine.evaluate(batch, personal)
    car = probabilities[:, MODES.index('car')]
    if not np.isfinite(car).all() or (car < -1e-10).any() or (car > 1 + 1e-10).any():
        raise ValueError('Invalid probability for driving')
    return keys.with_columns(
        pl.Series('canton', np.asarray(batch.canton_names)[batch.canton_codes]),
        pl.Series('p_car', car.clip(0, 1)),
        *[pl.Series(f'draw_{i}', batch.sample_codes(draw_index=i, car_offsets=personal))
          for i in range(draws + 1)])


def validate(context):
    import hashlib
    from mode_choice.calibration.routing_calibration import calibration
    from mode_choice.selection import expectations, mode_choice, sampler
    from mode_choice.tours import prepared
    return [hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (expectations, mode_choice, sampler, prepared, calibration)]
