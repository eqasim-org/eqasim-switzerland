"""Try optional signal estimation on an existing regional export, without rerouting."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sumo.functions.signals.tools import DEFAULTS, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', required=True)
    parser.add_argument('--routes', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--runtime-home', required=True)
    parser.add_argument('--runtime-python', required=True)
    parser.add_argument('--periods', nargs='+', type=float)
    parser.add_argument('--no-coordination', action='store_true')
    args = parser.parse_args()
    settings = dict(DEFAULTS, sumo_estimate_signals=True, sumo_signal_coordinate=not args.no_coordination)
    if args.periods is not None:
        settings['sumo_signal_periods'] = args.periods
    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    runtime = {'home': args.runtime_home, 'python': args.runtime_python}
    context = SimpleNamespace(path=lambda: str(directory), config=lambda key: settings[key], stage=lambda _: runtime)
    report = estimate(context, Path(args.network).resolve(), Path(args.routes).resolve())
    print(f"Signal programs: {report['additional']}")
    for period in report['periods']:
        print(f"Hour {period['begin']/3600:g}: {period['estimated']} estimated; {period['coordinated']} coordinated")


if __name__ == '__main__':
    main()
