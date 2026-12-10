"""Reuse the MATSim-style renderer on an explicit saved mode-choice population."""
from pathlib import Path
import pickle
from shutil import rmtree

import polars as pl

from analysis.mode_shares.inputs import mode_choice_trips
from analysis.mode_shares.utils import ModeShareAnalyzer, figures_directory
from analysis.mode_shares.simulated import summarize
from analysis.mode_shares import run, trip_distributions
from data.external_population.constants import ExternalPopulationConstants

REPORT_INPUTS = ('mode_choice.data.prepare', 'analysis.mode_shares.target',
                 'data.spatial.swiss_border', 'data.spatial.cantons',
                 'data.spatial.municipalities', 'data.external_population.constants')


def configure(context):
    context.stage('analysis.mode_choice.inputs')
    context.config('analysis.mode_choice.result_path', '')
    if not context.config('analysis.mode_choice.result_path'):
        for name in REPORT_INPUTS:
            context.stage(name)


def execute(context):

    # Load exactly the attributes and survey reference recorded for this population.

    inputs = context.stage('analysis.mode_choice.inputs')
    saved = SavedContext(inputs, context.path())
    if not context.config('analysis.mode_choice.result_path'):
        saved.loaded.update({name: context.stage(name) for name in REPORT_INPUTS})
    features = saved.stage('mode_choice.data.prepare')
    features = features if isinstance(features, pl.DataFrame) else pl.from_pandas(features)
    trips = mode_choice_trips(features, pl.read_parquet(inputs['choices']))
    saved.loaded.pop('mode_choice.data.prepare', None)
    del features

    # Restrict every report panel to Swiss residents, without changing the fit.

    trips = trips.loc[trips.canton_id.ne(ExternalPopulationConstants.canton_id)].copy()
    saved.loaded['analysis.mode_shares.target'] = domestic_targets(saved.stage('analysis.mode_shares.target'))
    rmtree(figures_directory(saved) / 'french', ignore_errors=True)

    # Apply the production cohort definitions, bins and survey comparisons.

    analyzer = ModeShareAnalyzer(saved, source='eqasim', trips=trips,
        group_income_classes=saved.config('group_income_classes_in_analysis'))
    population = summarize(analyzer, saved)
    population.update(trips=analyzer.trips, source='eqasim')
    saved.loaded['mode_share_results'] = population
    saved.loaded['analysis.mode_shares.eqasim'] = population
    saved.loaded['analysis.mode_shares.trip_distributions'] = trip_distributions.execute(saved)
    result = run.execute(saved)

    # Return the same reusable figure contract as mode_choice.mode_shares.

    directory = Path(result['path'])
    return {'directory': str(directory), 'report': result['report'],
            'figures': sorted(str(path) for path in directory.rglob('*.png')), 'source': 'eqasim'}


class SavedContext:
    """Supply fulfilled read-only dependencies to the existing analysis functions.

    This adapter cannot execute pipeline stages. Every reference is an explicit
    recorded artifact; a missing source fails instead of rebuilding a scenario.
    """
    def __init__(self, inputs, output):
        self.sources = inputs.get('stage_results', {})
        self.loaded = {}
        self.settings = {
            'include_external_population': True, 'group_income_classes_in_analysis': False,
            **inputs.get('settings', {}),
            'include_external_population': False,
            'output_path': str(output), 'output_id': 'population',
            'analysis.mode_shares.from_eqasim': True,
            'mode_shares.use_confidence_intervals': False,
            'analysis.counts.simulation_path': '', 'simulation_directory': 'simulation_output',
            'analysis.mode_shares.travel_time_bin_min': 1.,
            'analysis.mode_shares.distance_bin_km': 1.,
        }
        for name in ('include_external_population', 'group_income_classes_in_analysis'):
            if not isinstance(self.settings[name], bool):
                raise ValueError(f'Recorded {name} must be true or false')

    def config(self, name):
        return self.settings[name]

    def stage(self, name):
        if name not in self.loaded:
            if name not in self.sources:
                raise ValueError(f'Missing recorded analysis input {name}; include it in analysis_manifest.json')
            with Path(self.sources[name]).open('rb') as stream:
                self.loaded[name] = pickle.load(stream)
        return self.loaded[name]


def domestic_targets(targets):
    """Copy Swiss canton targets without altering the recorded survey artifact."""
    result = {name: value for name, value in targets.items() if name != 'french'}
    for name in ('canton', 'mode_canton'):
        if name in result:
            frame = result[name]
            result[name] = frame.loc[frame.index != ExternalPopulationConstants.canton_id].copy()
    return result


def validate(context):
    from analysis.mode_choice.report import implementation_token
    from analysis.mode_shares import inputs, utils, simulated, spatial
    return implementation_token(__file__, inputs.__file__, utils.__file__, simulated.__file__,
                                run.__file__, trip_distributions.__file__, spatial.__file__,
                                Path(spatial.__file__).with_name('spatial.js'),
                                Path(spatial.__file__).with_name('spatial_worker.js'),
                                Path(spatial.__file__).with_name('spatial.html.template'))
