"""Resolve supplied, estimated or bundled production mode-choice parameters."""
import os
from pathlib import Path

from dmc.parameters import Parameters, _round_export_parameters

_CALIBRATED_MODES = ('car', 'cp', 'bike', 'walk')
_CANTON_MODES = ('car', 'pt', 'bike', 'walk', 'cp')


def configure(context):
    context.config('estimate_dmc', default=True)
    context.config('dmc_estimator', default='jax')
    context.config('dmc_mode_parameters_path', default='')
    context.config('dmc_cost_parameters_path', default='')
    mode_path = context.config('dmc_mode_parameters_path')
    cost_path = context.config('dmc_cost_parameters_path')
    if bool(mode_path) != bool(cost_path):
        raise ValueError('Provide both dmc_mode_parameters_path and dmc_cost_parameters_path')
    context.stage('dmc.static_parameters')
    if mode_path:
        return
    context.stage('calibration.dmc.default')
    if context.config('estimate_dmc'):
        estimator = str(context.config('dmc_estimator')).strip().lower()
        if estimator not in ('biogeme', 'jax'):
            raise ValueError("dmc_estimator must be either 'biogeme' or 'jax'")
        context.stage(f'dmc.models.model_{estimator}', alias='dmc_model')


def execute(context):

    # Resolve supplied artifacts, fitted exports or the bundled defaults.

    if context.config('dmc_mode_parameters_path'):
        paths = (context.config('dmc_mode_parameters_path'), context.config('dmc_cost_parameters_path'))
    elif context.config('estimate_dmc'):
        _, _, paths, _, _ = context.stage('dmc_model')
        default_mode, _ = context.stage('calibration.dmc.default')
        paths = (_apply_calibration(context, paths[0], default_mode), paths[1])
    else:
        paths = context.stage('calibration.dmc.default')

    # Validate the baseline format without changing the upstream artifacts.

    parameters = Parameters.from_yaml(*paths)
    if parameters.get('utilityModelVersion') != 2:
        raise ValueError('DMC parameter files must use the current baseline; re-estimate or provide current fitted artifacts')

    # Overlay the resolved static settings in local copies for every source.

    static = context.stage('dmc.static_parameters')
    mode = Parameters.from_yaml(paths[0])
    mode.update(static.mode_parameters)
    destination = str(Path(context.path()) / 'mode_parameters.yml')
    Parameters(_round_export_parameters(mode.to_dict())).to_yaml(destination)
    return destination, static.cost_path


def _apply_calibration(context, estimated_path, default_path):
    """Keep fitted utilities and costs, with the bundled ASCs and canton maps."""
    estimated = Parameters.from_yaml(estimated_path)
    defaults = Parameters.from_yaml(default_path)
    if estimated.get('utilityModelVersion') != 2 or defaults.get('utilityModelVersion') != 2:
        raise ValueError('DMC calibration requires parameter files for the current baseline')
    for mode in _CALIBRATED_MODES:
        key = f'{mode}.alpha_u'
        estimated[key] = defaults[key]
    for mode in _CANTON_MODES:
        key = f'swissCanton.{mode}'
        estimated[key] = defaults[key]
    destination = Path(context.path()) / 'mode_parameters.yml'
    Parameters(_round_export_parameters(estimated.to_dict())).to_yaml(destination)
    return str(destination)


def validate(context):
    """Track changes to explicitly supplied fitted artifacts without estimating."""
    paths = [context.config('dmc_mode_parameters_path'), context.config('dmc_cost_parameters_path')]
    for path in filter(None, paths):
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Fitted DMC parameter file does not exist: {path}')
    return [os.stat(path).st_mtime_ns for path in paths if path]
