"""One entry point for population mode shares and calibrated link counts."""
from pathlib import Path
from shutil import rmtree

from analysis.mode_choice.report import configure_output, destination, write_index
from analysis.mode_shares.export import export_mode_shares


def configure(context):
    context.config('analysis.mode_choice.result_path', '')
    context.stage('analysis.mode_choice.population_mode_shares', alias='population_mode_shares')
    context.stage('analysis.mode_choice.mode_shares')
    context.stage('analysis.mode_choice.counts')
    context.stage('analysis.mode_choice.agent_ascs')
    configure_output(context)


def execute(context):

    # Collect completed analyses and publish a portable report.

    shares = context.stage('analysis.mode_choice.mode_shares')
    counts = context.stage('analysis.mode_choice.counts')
    ascs = context.stage('analysis.mode_choice.agent_ascs')
    root = destination(context)
    rmtree(root / 'population_mode_shares' / 'french', ignore_errors=True)
    population = export_mode_shares(context.stage('population_mode_shares'), root / 'population_mode_shares')
    figures = [str(Path(path).relative_to(root)) for result in (population, shares, counts, ascs) for path in result['figures']]
    report = write_index(root, 'Population mode-choice analysis',
                         ['Population comparisons reuse the production MATSim-style mode-share renderer with eqasim choices.',
                          'Mode shares and personal ASC distributions exclude French residents. Traffic counts retain all vehicles passing the observed links.',
                          'Calibration mode shares and routed vehicle counts use the recorded completed mode-choice run; no traffic simulator is executed.'],
                         figures, [('Population mode shares', str(Path(population['report']).relative_to(root))),
                                   ('Calibration mode shares', 'mode_shares/index.html'),
                                   ('Traffic counts and metrics', 'counts/index.html'),
                                   ('Personal car ASCs', 'agent_ascs/index.html')])
    return {'directory': str(root), 'report': report, 'population_mode_shares': population['report'],
            'mode_shares': shares['report'], 'counts': counts['report'], 'agent_ascs': ascs['report']}


def validate(context):
    from analysis.mode_choice import report
    from analysis.mode_shares import export
    return report.implementation_token(__file__, report.__file__, export.__file__)
