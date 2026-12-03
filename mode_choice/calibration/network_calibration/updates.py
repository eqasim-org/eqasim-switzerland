"""Sparse route-response updates and phase-dependent count weights."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr


class RouteUpdate:
    """Approximate the response of counted flows to shared personal car ASCs.

    ``influence = B @ P`` combines link/person exposure B (including a tour-logit
    car-leg scale) and each person's daily OD composition P. Regional car shares
    estimate p(1-p). The resulting Jacobian is an approximation to the tour
    choice response, not a derivative of the fixed seeded discrete draws.

    Solve a regularized log-flow problem with a column preconditioner and sparse
    products only. Person-level corrections use a row-sum Hessian majorizer:
    travellers sharing one counter cannot all claim its entire missing demand.
    No dense person/link or OD/OD normal matrix is constructed.
    """

    def __init__(self, influence, targets, reliability, settings, *, daily_targets=None):
        self.matrix = influence.tocsr()
        self.transpose = self.matrix.T
        self.squared_transpose = self.matrix.multiply(self.matrix).T
        self.targets, self.reliability, self.settings = targets, reliability, settings
        self.daily_targets = targets if daily_targets is None else daily_targets

    def solve(self, residual, flow, selected, available, confidence, progress):

        # Stabilize sparse groups and allow positive feedback from zero drivers.

        global_share = float(selected.sum() / max(available.sum(), 1.))
        denominator = available + self.settings.probability_prior
        probability = np.divide(selected + self.settings.probability_prior * global_share, denominator,
                                 out=np.full_like(available, global_share), where=denominator > 0)
        probability = np.clip(probability, self.settings.min_car_probability, 1 - self.settings.min_car_probability)
        response = probability * (1 - probability)

        # Emphasize high-volume corridors early; final weights are reliability only.

        weights = self.link_weights(progress)
        scale = 1. / (flow + self.settings.epsilon)
        row_scale = np.sqrt(weights) * scale
        precision = np.sqrt(self.settings.solver_ridge) / np.maximum(confidence, 1e-6)
        norm_squared = response ** 2 * np.asarray(self.squared_transpose @ (row_scale ** 2))
        preconditioner = 1. / np.sqrt(norm_squared + precision ** 2)
        rows, columns = self.matrix.shape

        # The augmented system keeps the ridge prior correct after preconditioning.

        def multiply(values):
            change = preconditioner * values
            return np.r_[row_scale * (self.matrix @ (response * change)), precision * change]

        def transpose(values):
            return preconditioner * (response * (self.transpose @ (row_scale * values[:rows]))
                                      + precision * values[rows:])

        operator = LinearOperator((rows + columns, columns), matvec=multiply, rmatvec=transpose, dtype=np.float64)
        solution = lsmr(operator, np.r_[np.sqrt(weights) * residual, np.zeros(columns)],
                        atol=1e-5, btol=1e-5, maxiter=self.settings.solver_max_iterations)
        regional = preconditioner * solution[0]

        # These two link vectors produce normalized direct route corrections
        # with cached person/link contributions, without another model evaluation.

        total_response = np.asarray(self.matrix @ response)
        gradient = weights * residual * scale
        curvature = weights * total_response * scale ** 2
        return regional, gradient, curvature, {
            'linear_solver_iterations': int(solution[2]), 'linear_solver_stop_code': int(solution[1]),
            'volume_weight_exponent': self.settings.coarse_volume_exponent * (1 - progress),
        }

    def link_weights(self, progress):
        weights = self.reliability.copy()
        exponent = self.settings.coarse_volume_exponent * (1 - progress)
        if exponent:
            volume = np.maximum(self.daily_targets, 1.)
            average = float(np.dot(weights, volume) / weights.sum())
            weights *= (volume / average) ** exponent
            weights *= self.reliability.sum() / weights.sum()
        return weights
