"""Rank-weighted, regularized archive initialization for bounded CMA-ES."""
import json

import cma
import numpy as np


def archive_distribution(evaluator, active, lower, width, sigma, root):
    """Use every unique feasible, current-objective training point.

    Restarts and differing populations cannot provide one coherent evolution path.
    Fit a local second moment around the best point instead. Lower-ranked points
    retain positive weight, while clipping limits distant exploration's influence.
    """
    records = sorted(evaluator.history, key=lambda r:r['objective'])
    unique = {}
    for record in records:
        key = evaluator.key(record['parameters'])
        unique.setdefault(key, record)
    records = list(unique.values())
    dimension = len(active)
    if len(records) < dimension+1:
        raise ValueError('Too few unique archived evaluations to estimate a full covariance')
    points = np.array([[r['parameters'][k] for k in active] for r in records])
    points = (points-lower)/width
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError('Archive covariance points must be finite and within current bounds')
    # CMA's bounds transform is nonlinear near a boundary. Fit in its actual
    # unbounded sampling coordinates, not directly in repaired coefficients.
    bounds = cma.boundary_handler.BoundTransform([0.,1.])
    sampling_points = np.array([bounds.inverse(p) for p in points])
    center = sampling_points[0]
    delta = sampling_points-center
    clip_radius = 4*sigma*np.sqrt(dimension)
    lengths = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1., clip_radius/np.maximum(lengths, 1e-15))[:,None]
    weights = np.exp(-np.log(1000.)*np.arange(len(records))/max(1,len(records)-1))
    weights /= weights.sum()
    covariance = (delta.T*weights)@delta
    variance = float(np.trace(covariance)/dimension)
    learned_sigma = float(np.clip(np.sqrt(variance), .1*sigma, sigma))
    if variance > 1e-20:
        shape = .8*covariance/variance + .2*np.eye(dimension)
    else:
        shape = np.eye(dimension)
    values, vectors = np.linalg.eigh(shape)
    values = np.clip(values, .1, 10.)
    shape = (vectors*values)@vectors.T
    shape /= np.trace(shape)/dimension
    info = dict(method='rank-weighted local archive second moment; 20% isotropic shrinkage',
                archive_points=len(records), effective_sample_size=float(1/np.square(weights).sum()),
                active_parameters=active, mean_parameters=records[0]['parameters'],
                normalized_mean=points[0].tolist(), sampling_coordinate_mean=center.tolist(),
                sigma=learned_sigma, configured_sigma_cap=sigma,
                normalized_covariance_shape=shape.tolist(), sampling_covariance=(learned_sigma**2*shape).tolist(),
                covariance_eigenvalues=np.linalg.eigvalsh(shape).tolist(),
                condition_number=float(np.linalg.cond(shape)),
                evolution_paths='Initialized fresh; archived runs do not form one valid CMA trajectory',
                weights=[dict(evaluation=r['evaluation'],objective=r['objective'],weight=float(w))
                         for r,w in zip(records,weights)])
    (root/'covariance_warm_start.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    return points[0], learned_sigma, shape


def gaussian_sampler(shape, random_normal):
    """Initialize full covariance through CMA's public sampler update API."""
    dimension = len(shape)
    sampler = cma.sampler.GaussFullSampler(np.ones(dimension), randn=random_normal)
    vectors = np.sqrt(dimension)*np.linalg.cholesky(shape).T
    sampler.update(vectors, np.full(dimension,1/dimension))
    sampler.update_now(-1)
    return sampler
