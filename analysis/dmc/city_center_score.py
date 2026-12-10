"""Cached-data experiment: add one unrestricted PT destination-centre score beta.

Run with --config and --baseline (a completed city-dummy experiment directory).
Inference is an exploratory person-cluster sandwich Wald test conditional on
active coefficient bounds and the sample VOT restrictions, not a survey-design
or bootstrap significance claim. No production DMC modules are edited.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle
from types import SimpleNamespace

import geopandas as gpd
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.stats import norm
import shapely
import yaml

from data.spatial import city_centers
from dmc.models import model_jax as model
from dmc.models.data import prepare_sequences
from dmc.models.declarations import Parameter
from dmc.parameters import NAMES_CONVERSION
from dmc.vot.constraints import create_vot_function

NAME = 'beta_pt_destination_center_score'
FEATURE = 'destination_center_score'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--centers', type=Path, help='Reuse an already generated city-centre layer')
    parser.add_argument('--resume', type=Path, help='Compute uncertainty for a completed experiment without refitting')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    settings = yaml.safe_load(args.config.read_text())
    cache = Path(settings['working_directory'])
    metadata = json.loads((cache/'pipeline.json').read_text())
    provenance = json.loads((args.baseline/'provenance.json').read_text())
    training_key = provenance['training_cache']
    def read(key):
        with (cache/(key+'.p')).open('rb') as stream:
            return pickle.load(stream)
    def dependency(key, name):
        return next(k for k in metadata[key]['dependencies'] if k.startswith(name+'__'))
    def latest(name):
        return max((k for k in metadata if k.startswith(name+'__') and (cache/(k+'.p')).exists()),
                   key=lambda k: metadata[k]['updated'])
    output = args.resume or cache/'experiments'/('dmc_center_score_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output.mkdir(parents=True,exist_ok=bool(args.resume))
    Path('/tmp/dmc_center_score_output').write_text(str(output))
    values = {**settings['config'], **provenance['estimation_config']}
    config = lambda name, default=None, **kwargs: values.setdefault(name, default)

    # Use a completed centre layer or execute only that stage on cached inputs.

    centers_keys = [k for k in metadata if k.startswith('data.spatial.city_centers__') and (cache/(k+'.p')).exists()]
    sources = {'training': training_key}
    if args.centers:
        centers_path = args.centers
    elif args.resume and (output/'centers/city_centers.gpkg').exists():
        centers_path = output/'centers/city_centers.gpkg'
    elif centers_keys:
        key = max(centers_keys, key=lambda k: metadata[k]['updated'])
        centers_path = Path(read(key)); sources['centers'] = key
    else:
        center_directory = output/'centers'; center_directory.mkdir()
        center_inputs = {}
        for name in ('data.statpop.persons', 'data.statent.statent', 'data.spatial.municipalities'):
            key = latest(name); sources[name] = key
            logging.info('Loading cached city-centre input %s', key)
            center_inputs[name] = read(key)
        context = SimpleNamespace(config=config, stage=lambda name: center_inputs[name], path=lambda: str(center_directory))
        city_centers.configure(context)
        centers_path = Path(city_centers.execute(context))
        del center_inputs, context
    centers = gpd.read_file(centers_path, layer='city_centers').to_crs(2056)

    # Join prepared survey coordinates by exact trip keys, retaining training order.

    training = read(training_key)
    survey_key = dependency(training_key, 'dmc.data.prepare_survey_data'); sources['survey'] = survey_key
    coordinates = read(survey_key)[['person_id', 'trip_id', 'destination_x', 'destination_y']]
    aligned = training[['person_id', 'trip_id']].merge(coordinates, on=['person_id', 'trip_id'], how='left', validate='1:1', sort=False)
    assert np.isfinite(aligned[['destination_x', 'destination_y']].to_numpy()).all()
    points = shapely.points(aligned.destination_x.to_numpy(), aligned.destination_y.to_numpy())
    scores = np.zeros(len(training))
    if len(centers):
        point_index, polygon_index = shapely.STRtree(centers.geometry.to_numpy()).query(points, predicate='covered_by')
        np.maximum.at(scores, point_index, centers.score.to_numpy()[polygon_index])
    training = training.assign(**{FEATURE: scores})
    aligned[FEATURE] = scores; aligned.to_parquet(output/'destination_scores.parquet', index=False)
    with (args.baseline/'estimation_result.p').open('rb') as stream: baseline = pickle.load(stream)
    with (args.baseline/'static_result.p').open('rb') as stream: static = pickle.load(stream)
    stages = {'dmc.data.training_data': training, 'dmc.static_parameters': static}
    context = SimpleNamespace(config=config, stage=lambda name: stages[name], path=lambda: str(output))
    model.configure(context)
    frame, modes = model.preprocess_data(training, config('ignore_car_passenger'))
    pd.testing.assert_frame_equal(frame.drop(columns=FEATURE), baseline[1], check_exact=True)

    # Extend the equations within this process; the production source stays intact.

    original_define = model.define_parameters
    original_build = model.build_shared_utilities
    def define(*args, **kwargs):
        declarations = original_define(*args, **kwargs)
        old = baseline[0].optimization.parameter_comparison.set_index('parameter')['unconstrained'].to_dict()
        declarations = {k: replace(p, init_value=old[k]) if not p.fixed and k in old else p for k, p in declarations.items()}
        declarations[NAME] = Parameter(NAME, 0.)
        return declarations
    def build(context, arrays, beta, modes, **kwargs):
        utilities = original_build(context, arrays, beta, modes, **kwargs)
        utilities['pt'] += beta[NAME]*arrays[FEATURE]
        return utilities
    model.define_parameters = define
    model.build_shared_utilities = build
    NAMES_CONVERSION[NAME] = 'pt.betaDestinationCenterScore_u'
    logging.info('Fitting PT centre score on %d trips; score counts %s', len(frame), frame[FEATURE].value_counts().to_dict())
    if args.resume:
        with (output/'estimation_result.p').open('rb') as stream: fitted = pickle.load(stream)
    else:
        fitted = model.execute(context)
    with (output/'estimation_result.p').open('wb') as stream: pickle.dump(fitted, stream)
    declarations = define(config('ignore_car_passenger'), config('use_exponents'), config('use_income_in_dmc'),
        income_reference=float(np.average(frame.income, weights=frame.person_weight)),
        transfer_peak_km=static.parameters['pt.transferPeak_km'],
        passenger_long_distance_threshold_km=static.parameters['cp.longDistanceThreshold_km'],
        distance_interaction=config('distance_cost_interaction'), income_interaction=config('income_cost_interaction'))

    # Compute a cluster-robust local covariance in the feasible tangent space.

    inference = uncertainty(context, frame, training, declarations, modes, fitted[0])
    weights = frame.person_weight.to_numpy()
    summary = {'sources': sources, 'centers_path': str(centers_path), 'baseline': str(args.baseline),
        'training_trips': len(frame), 'score_counts': {str(k): int(v) for k, v in frame[FEATURE].value_counts().items()},
        'weighted_fraction_in_centers': float(np.average(frame[FEATURE]>0, weights=weights)),
        'baseline_log_likelihood': float(-baseline[0].optimization.fun),
        'new_log_likelihood': float(-fitted[0].optimization.fun),
        'log_likelihood_gain': float(baseline[0].optimization.fun-fitted[0].optimization.fun),
        'converged': bool(fitted[0].optimization.success and fitted[0].optimization.gradient_converged),
        **inference}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    logging.info('RESULT %s', json.dumps(summary))


def uncertainty(context, frame, training, declarations, modes, result):
    free = [p for p in declarations.values() if not p.fixed]
    arrays = model.dataframe_to_arrays(frame)
    x = np.array([result.get_beta_values()[p.name] for p in free])
    free_index = {p.name:i for i,p in enumerate(free)}
    def losses(x, data):
        beta = {k:x[free_index[k]] if k in free_index else p.init_value for k,p in declarations.items()}
        utilities,available = model.build_utilities(context,data,beta,modes,False)
        logp = jax.nn.log_softmax(jnp.where(available>0,utilities,-jnp.inf),axis=1)
        return -data['person_weight']*jnp.take_along_axis(logp,data['mode'].astype(int)[:,None],axis=1)[:,0]
    gradient = jax.jit(jax.grad(lambda z:jnp.sum(losses(z,arrays))))
    hvp = jax.jit(lambda v: jax.jvp(gradient, (jnp.asarray(x),), (v,))[1])
    identity = np.eye(len(free))
    hessian = np.column_stack([np.asarray(hvp(v)) for v in identity])
    g = create_vot_function(context, frame, declarations, modes, free)
    constraint_gradient = np.asarray(jax.jacrev(g)(jnp.asarray(x))) if context.config('dmc_vot_constraints') else np.empty((0,len(free)))
    active = [i for i,p in enumerate(free) if (p.lower_bound is not None and x[i]-p.lower_bound<1e-7)
              or (p.upper_bound is not None and p.upper_bound-x[i]<1e-7)]
    interior = np.array([i for i in range(len(free)) if i not in active])
    if len(constraint_gradient):
        multipliers = np.linalg.lstsq(constraint_gradient[:,interior].T, np.asarray(gradient(jnp.asarray(x)))[interior], rcond=None)[0]
        curvature = jax.jit(jax.hessian(lambda z: jnp.dot(jnp.asarray(multipliers), g(z))))
        hessian -= np.asarray(curvature(jnp.asarray(x)))
    tangent = null_space(np.vstack([constraint_gradient, identity[active]]))
    reduced = tangent.T@((hessian+hessian.T)/2)@tangent
    eig = np.linalg.eigvalsh(reduced)
    if eig[0]<=0:
        raise ValueError(f'Indefinite tangent Hessian: {eig[0]}; cannot claim a Wald significance result')
    bread = tangent@np.linalg.inv(reduced)@tangent.T
    jacobian = jax.jit(jax.jacfwd(losses,argnums=0))
    keys = prepare_sequences(training, context.config('ignore_car_passenger'))
    people, labels = pd.factorize(keys.person_id)
    clusters = np.zeros((len(labels),len(free)))
    batch_size = 1024
    logging.info('Computing person-cluster score covariance for %d people',len(labels))
    for start in range(0,len(frame),batch_size):
        stop=min(start+batch_size,len(frame))
        batch={k:jnp.asarray(v[start:stop]) for k,v in arrays.items()}
        score=np.asarray(jacobian(jnp.asarray(x),batch))
        np.add.at(clusters,people[start:stop],score)
    clusters -= clusters.mean(axis=0)
    covariance=bread@(clusters.T@clusters)@bread*(len(labels)/(len(labels)-1))
    index=free_index[NAME]
    se=float(np.sqrt(max(covariance[index,index],0.)))
    beta=float(x[index]);z=beta/se;p=float(2*norm.sf(abs(z)))
    return {'beta':beta,'person_cluster_standard_error':se,'z':z,'approximate_two_sided_p':p,
        'approximate_95_percent_interval':[beta-1.96*se,beta+1.96*se],
        'odds_multiplier_per_score_point':float(np.exp(beta)), 'people':len(labels),
        'active_bounds':len(active), 'tangent_hessian_min_eigenvalue':float(eig[0]),
        'inference_note':'Exploratory person-cluster Wald test, conditional on active bounds and sample VOT constraints; not survey-design inference or out-of-sample validation.'}


if __name__=='__main__':
    main()
