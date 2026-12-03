"""Certified optimistic lower bound using a convex independent-trip relaxation."""
import numpy as np
from scipy.optimize import minimize_scalar


class FlowRelaxation:
    """Frank-Wolfe primal/dual bounds without a dense network/person matrix.

    Relaxed car probabilities lie in [0,1] independently for every trip. Dropping
    tour continuity, canton constraints and nonnegative priors gives a valid
    lower bound, NEVER a replacement for actual agent choices or ASCs.
    """

    def __init__(self, store, paths, objective):
        self.store, self.paths, self.objective = store, paths, objective

    def solve(self, iterations, tolerance):
        objective = self.objective
        probabilities = {}
        daily = objective.background.copy()
        maximum = objective.background.copy()
        for path in self.paths:
            a = self.store.read(path)
            q = a['available'].astype(float)*.5
            probabilities[path] = q
            daily += np.bincount(a['links'], weights=a['passages']*q[a['rows']], minlength=len(daily))
            maximum += np.bincount(a['links'], weights=a['passages'], minlength=len(daily))
        report = objective.envelope(maximum)
        lower = report['independent_link_lower_bound']
        history = []
        for iteration in range(iterations):
            loss, gradient, _ = objective.count(daily)
            direction = np.zeros_like(daily)
            vertices = {}
            for path in self.paths:
                a = self.store.read(path)
                derivative = np.bincount(a['rows'], weights=a['passages']*gradient[a['links']], minlength=len(probabilities[path]))
                vertex = (derivative < 0) & a['available']
                vertices[path] = vertex
                direction += np.bincount(a['links'], weights=a['passages']*(vertex[a['rows']]-probabilities[path][a['rows']]),
                                         minlength=len(daily))
            gap = max(0., -float(gradient @ direction))
            lower = max(lower, loss-gap)
            history.append({'iteration': iteration+1, 'primal': loss, 'lower_bound': lower, 'duality_gap': gap})
            if gap <= tolerance:
                break
            result = minimize_scalar(lambda step: objective.count(daily+step*direction)[0], bounds=(0., 1.),
                                     method='bounded', options={'xatol': 1e-8})
            # Include endpoints explicitly: bounded minimization never evaluates them.
            step = min([0., float(result.x), 1.], key=lambda value: objective.count(daily+value*direction)[0])
            for path, q in probabilities.items():
                q += step*(vertices[path]-q)
            daily += step*direction
        final_loss = objective.count(daily)[0]
        report.update(lower_bound=max(0., lower), relaxed_primal=final_loss, iterations=len(history), history=history,
                      relaxation='independent trip probabilities; fixed routes; no tour/canton constraints or ASC priors',
                      globally_solved=bool(history and final_loss-lower <= tolerance))
        return report
