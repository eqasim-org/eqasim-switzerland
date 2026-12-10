"""Compare native routing with immediate turns enabled/disabled on pinned demand.

Run inside an allocation. Inputs and completed scenario caches remain read-only;
all compilation, preprocessing, paths and timings belong to --output.
"""
import argparse
import csv
import gc
import hashlib
import json
import logging
from pathlib import Path
import pickle
import shutil
import statistics
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from matsim.readers import read_network
from mode_choice.routing.native.runtime import build_memory
from mode_choice.routing.native.memory import RoutingEngine
from mode_choice.routing.native.turns import write_restrictions
from mode_choice.calibration.routing_calibration.settings import PARAMETERS

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='Pinned input manifest from the original run')
    parser.add_argument('--result', type=Path, required=True, help='Completed mode_choice.run directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error('threads and repeats must be positive')
    if args.output.exists():
        raise FileExistsError('Use a fresh output directory for each benchmark')
    args.output.mkdir(parents=True)
    started = perf_counter()
    manifest = json.loads(args.inputs.read_text())
    for entry in manifest['input_versions']:
        stat = Path(entry['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (entry['size'], entry['mtime_ns']):
            raise ValueError('Pinned benchmark input changed: ' + entry['path'])
    sources = manifest['stage_results']

    def stage(name):
        with Path(sources[name]).open('rb') as stream:
            return pickle.load(stream)

    graph = stage('mode_choice.routing.native.network')
    demand = Path(stage('mode_choice.routing.native.demand'))
    warmup = stage('mode_choice.routing.native.run')
    retained = json.loads((args.result/'network_routing.json').read_text())
    state = Path(retained['travel_times'])
    settings = dict(line.split() for line in (Path(warmup['routes']).parent/'settings.txt').read_text().splitlines())
    settings.update(threads=str(args.threads), max_iterations='0')
    setting_path = args.output/'settings.txt'
    setting_path.write_text(''.join(f'{key} {value}\n' for key,value in settings.items()))
    report = {'status':'running', 'threads':args.threads, 'repeats':args.repeats,
              'input_manifest':str(args.inputs), 'completed_result':str(args.result),
              'demand':str(demand), 'hourly_state':str(state),
              'semantics':'All demand routed at frozen identical hourly times, including zero-flow probes; no congestion feedback in frozen timings',
              'refresh_parameters':dict(zip(PARAMETERS, [float(settings['distance_utility']), 0., 0., 0.])),
              'refresh_semantics':'Production two-pass refresh uses the original initial routing preferences and demand weights in both variants',
              'variants':{}}

    def publish():
        report['elapsed_seconds'] = perf_counter()-started
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

    try:
        # Compile both variants from identical production sources and one pinned RoutingKit library.
        repository = Path(__file__).resolve().parents[1]
        native = repository/'mode_choice/routing/native/cpp'
        routingkit = Path(manifest['routingkit'])
        binary, frozen = args.output/'road_assignment', args.output/'frozen_queries'
        with (args.output/'build.log').open('w') as log:
            for source,target in [(native/'main.cpp',binary),(repository/'scripts/native/benchmark_turns.cpp',frozen)]:
                subprocess.run(['g++','-std=c++17','-O3','-DNDEBUG','-fopenmp','-I'+str(routingkit/'include'),
                    '-I'+str(native),str(source),str(routingkit/'lib/libroutingkit.a'),'-lz','-lpthread','-o',str(target)],
                    check=True,stdout=log,stderr=log)
            build_memory(routingkit,binary.with_suffix('.so'),log=log)
        report['source_sha256'] = {str(path.relative_to(repository)):hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in [*native.glob('*'),Path(__file__),repository/'scripts/native/benchmark_turns.cpp'] if path.is_file()}

        # Copy exact physical graphs; extract immediate restrictions without changing any link index.
        links = pl.read_parquet(Path(graph['directory'])/'links.parquet')
        prepared = {}
        for name in ('unrestricted','restricted'):
            target = args.output/name
            shutil.copytree(graph['directory'],target)
            for path in [*target.glob('turn_*.bin'),*target.glob('routing_*.bin'),
                         target/'turn_restrictions.json',target/'routing_topology.json']:
                path.unlink(missing_ok=True)
            prepared[name] = target
        stamp = perf_counter()
        network = read_network(graph['network'],context=SimpleNamespace(working_directory=str(args.output/'reader')))
        report['network_read_seconds'] = perf_counter()-stamp
        stamp = perf_counter()
        report['restriction_preprocessing'] = write_restrictions(links,network.link_attrs,prepared['restricted'])
        report['restriction_extraction_seconds'] = perf_counter()-stamp
        del network
        gc.collect()
        for name,target in prepared.items():
            stamp = perf_counter()
            with (target/'preparation.log').open('w') as log:
                subprocess.run([str(binary),'prepare',str(target)],check=True,stdout=log,stderr=log)
            report['variants'][name] = {'topology_preparation_seconds':perf_counter()-stamp,'frozen':{},'refresh':[]}
            logger.info('%s topology prepared in %.3fs',name,report['variants'][name]['topology_preparation_seconds'])
            publish()

        # Apply the same fitted distance/hierarchy/city preferences in both routers.
        fitted = json.loads((args.result/'calibration.json').read_text())['routing']['parameters']
        features_path = args.result.parent/'mode_choice.routing.native.features__replay.cache'
        feature_links = pl.read_parquet(features_path/'features.parquet',columns=['link_id'])
        if not links['link_id'].equals(feature_links['link_id']):
            raise ValueError('Fitted routing features do not match the physical graph order')
        features = np.load(features_path/'features.npy')
        features.tofile(args.output/'features.bin')
        # Historical results retain the feature ordering under which they were fitted.
        feature_names = json.loads((features_path/'summary.json').read_text())['parameters']
        np.array([fitted[key] for key in ['distance', *feature_names]],dtype=np.float64).tofile(args.output/'coefficients.bin')
        report['parameters'] = fitted
        report['physical_links'] = links.height
        del links,features,feature_links
        gc.collect()

        # Audit every computed path; audit time is excluded from CCH query timings.
        for case in ('freeflow','congested'):
            order = ('unrestricted','restricted') if case=='freeflow' else ('restricted','unrestricted')
            for name in order:
                output = prepared[name]/(case+'.csv')
                with (prepared[name]/(case+'.log')).open('w') as log:
                    subprocess.run([str(frozen),str(prepared[name]),str(demand),str(setting_path),
                        '-' if case=='freeflow' else str(state),str(prepared['restricted']),str(output),
                        str(args.output/'features.bin'),str(args.output/'coefficients.bin'),str(args.repeats),
                        str(prepared[name]/(case+'_construction.json'))],check=True,stdout=log,stderr=log)
                with output.open() as stream:
                    rows = list(csv.DictReader(stream))
                if len({row['checksum'] for row in rows})!=1:
                    raise ValueError('Frozen query paths changed between identical repetitions')
                values = [float(row['query_seconds']) for row in rows]
                result = {'median_query_seconds':statistics.median(values),'min_query_seconds':min(values),
                          'max_query_seconds':max(values),'runs':rows,
                          **json.loads((prepared[name]/(case+'_construction.json')).read_text())}
                report['variants'][name]['frozen'][case] = result
                logger.info('%s %s: %d trips, median query %.3fs; illegal trips %s',name,case,int(rows[0]['trips']),
                            result['median_query_seconds'],rows[0]['violating_trips'])
                publish()

        # Time the production two-pass congestion refresh separately, from the same warm state.
        weights = np.fromfile(demand/'weight.bin',dtype=np.float64)
        for repetition in range(args.repeats):
            order = ('unrestricted','restricted') if repetition%2==0 else ('restricted','unrestricted')
            for name in order:
                stamp = perf_counter()
                with RoutingEngine(binary.with_suffix('.so'),prepared[name],demand,setting_path,
                                   np.fromfile(state,dtype=np.float64).reshape(24,-1)) as engine:
                    construction = perf_counter()-stamp
                    stamp = perf_counter();engine.refresh(weights);elapsed = perf_counter()-stamp
                    timings = engine.statistics.sum(axis=0)
                    report['variants'][name]['refresh'].append({'repeat':repetition,'construction_seconds':construction,
                        'total_seconds':elapsed,'first_query_seconds':float(timings[0]),'vdf_seconds':float(timings[1]),
                        'second_query_seconds':float(timings[2]),'packing_seconds':float(timings[3]),
                        'retained_path_state_bytes':engine.size(4)})
                gc.collect()
                publish()
        report['status'] = 'completed'
        logger.info('Turn-restriction benchmark completed in %.1fs',perf_counter()-started)
    except BaseException as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        publish()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s:%(name)s:%(message)s')
    main()
