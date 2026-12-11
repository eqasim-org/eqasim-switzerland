"""French force-field chain relaxation, adapted to Swiss destination assignment.

Adapted from eqasim-org/eqasim-france commit
7d219a070917919625c795e5b9fd0071184f6b67, GPL-2.0.
The final Swiss discretization/objective remains responsible for feasibility.
"""
import numpy as np
import numpy.linalg as la
from numba import njit, types
from numba.typed import List
from ..rda import UniformRandomStream
from .errand_centres import CENTRE_KEYS, adjust_field
from . import facility_density

class ForceField:
    def __init__(self, grid_params, force_field, mean = 1.0, ceiling = 10.0):
        self.xmin = grid_params["xmin"]
        self.ymin = grid_params["ymin"]

        self.nx = grid_params["nx"]
        self.ny = grid_params["ny"]

        self.cell_size = grid_params["cell_size"]

        # A symmetric/empty field can be zero everywhere; it must remain finite.
        magnitude = la.norm(force_field, axis=-1).mean()
        self.field = (force_field / magnitude * mean if magnitude > 0
                      else np.zeros_like(force_field, dtype=float))

        norm = la.norm(self.field, axis = -1)
        self.field[norm > ceiling] = self.field[norm > ceiling] / norm[norm > ceiling, np.newaxis] * ceiling

    def calculate_force(self, x, y):
        xi = int(np.floor((x - self.xmin) / self.cell_size))
        yi = int(np.floor((y - self.ymin) / self.cell_size))

        if xi < 0 or xi + 1 >= self.nx or yi < 0 or yi + 1 >= self.ny:
            return np.array([0, 0])
        
        tx = (x - (self.xmin + xi * self.cell_size)) / self.cell_size
        ty = (y - (self.ymin + yi * self.cell_size)) / self.cell_size
        
        # Standard bilinear weights: a grid node returns that node's force.
        return (1 - tx) * (1 - ty) * self.field[xi, yi, :] \
            + (1 - tx) * ty * self.field[xi, yi + 1, :] \
            + tx * (1 - ty) * self.field[xi + 1, yi, :] \
            + tx * ty * self.field[xi + 1, yi + 1, :]

class ForceFieldChainSolver:
    def __init__(self, grid_parameters, force_fields, random, alpha = 0.3, ff_mean = 30., ff_ceiling = 60., maximum_iterations = 1000):
        self.maximum_iterations = maximum_iterations
        self.eps = 250. # Should be cell size
        self.eps_iter = 50 # Must be chosen so that ff_mean * eps_iter >> eps
        self.alpha = alpha
        self.random = random
        self.force_fields = {}

        for activity_type in force_fields:
            self.force_fields[activity_type] = ForceField(
                grid_parameters, force_fields[activity_type], mean = ff_mean, ceiling = ff_ceiling)
        for purpose, key in CENTRE_KEYS.items():
            centres = grid_parameters.get(key, ())
            if centres:
                field = self.force_fields[purpose]
                field.field = adjust_field(field.field, grid_parameters, centres, ff_ceiling)
        facility_density.apply_pulls(self.force_fields, grid_parameters, ff_ceiling)

        # Keep references to the adjusted grids; do not duplicate them per chain.
        self._fields = List.empty_list(types.float64[:, :, ::1])
        self._purpose_indices = {}
        for purpose, field in self.force_fields.items():
            self._purpose_indices[purpose] = len(self._fields)
            self._fields.append(np.ascontiguousarray(field.field, dtype=float))
        self._grid = (float(grid_parameters["xmin"]), float(grid_parameters["ymin"]),
                      float(grid_parameters["cell_size"]))
        self._stream = UniformRandomStream(random)

    def solve(self, problem, distances):
        origin, destination = problem["origin"], problem["destination"]

        if origin is None or destination is None:
            raise RuntimeError("Invalid chain for ForceFieldChainSolver")

        direct_distance = la.norm(destination - origin)
        locations = np.zeros((problem["size"], 2))

        if direct_distance < 1e-12:
            locations = np.tile(origin, (problem["size"], 1))
        else:
            direction = (destination - origin) / direct_distance

            if np.sum(distances) < 1e-12:
                locations = origin + direction * np.linspace(0, direct_distance, problem["size"], endpoint = False)[:, np.newaxis]
            else:
                shares = np.cumsum(distances[:-1]) / np.sum(distances)
                locations = origin + direction * shares[:, np.newaxis] * direct_distance

        if np.sum(distances) < direct_distance:
            return dict(valid = False, locations = locations, iterations = None)

        purposes = np.array([self._purpose_indices.get(purpose, -1)
                             for purpose in problem["purposes"]], dtype=np.int64)
        with self._stream.synchronized() as random:
            locations, k = _relax_force_chain(
                locations, origin.reshape(2), destination.reshape(2),
                np.asarray(distances, dtype=float), purposes, self._fields,
                *self._grid, random, self.alpha, self.maximum_iterations, self.eps, self.eps_iter)
        return dict(valid=True, locations=locations, iterations=k)


@njit(cache=True)
def _interpolate_force(field, x, y, xmin, ymin, cell):
    xi = int(np.floor((x - xmin) / cell))
    yi = int(np.floor((y - ymin) / cell))
    if xi < 0 or xi + 1 >= field.shape[0] or yi < 0 or yi + 1 >= field.shape[1]:
        return 0., 0.
    tx = (x - (xmin + xi * cell)) / cell
    ty = (y - (ymin + yi * cell)) / cell
    fx = ((1 - tx) * (1 - ty) * field[xi, yi, 0]
          + (1 - tx) * ty * field[xi, yi + 1, 0]
          + tx * (1 - ty) * field[xi + 1, yi, 0]
          + tx * ty * field[xi + 1, yi + 1, 0])
    fy = ((1 - tx) * (1 - ty) * field[xi, yi, 1]
          + (1 - tx) * ty * field[xi, yi + 1, 1]
          + tx * (1 - ty) * field[xi + 1, yi, 1]
          + tx * ty * field[xi + 1, yi + 1, 1])
    return fx, fy


@njit(cache=True)
def _relax_force_chain(locations, origin, destination, distances, purposes, fields,
                       xmin, ymin, cell, random, alpha, maximum_iterations, eps, eps_iter):
    """Spring relaxation and bilinear attraction, with the original stopping rule.

    Scratch arrays are reused. All segment directions are computed before any
    point is moved; no fastmath or nested worker threads change arithmetic order.
    """
    size = len(locations)
    stored_locations = np.zeros((eps_iter, size, 2))
    current_distances = np.empty(size + 1)
    directions = np.empty((size + 1, 2))
    k = -1
    for k in range(maximum_iterations):
        stored_locations[k % eps_iter, :, :] = locations
        for i in range(size + 1):
            if i == 0:
                dx, dy = locations[0, 0] - origin[0], locations[0, 1] - origin[1]
            elif i == size:
                dx, dy = destination[0] - locations[-1, 0], destination[1] - locations[-1, 1]
            else:
                dx, dy = locations[i, 0] - locations[i - 1, 0], locations[i, 1] - locations[i - 1, 1]
            length = np.sqrt(dx * dx + dy * dy)
            if not np.isfinite(length):
                raise RuntimeError("NaN value")
            current_distances[i] = length
            directions[i, 0], directions[i, 1] = dx, dy

        # Consume every original draw, even when a nonzero segment sets its direction.
        angles = random.random(size + 1) * np.pi * 2.0
        for i in range(size + 1):
            if current_distances[i] > 0.:
                directions[i, 0] /= current_distances[i]
                directions[i, 1] /= current_distances[i]
            else:
                directions[i, 0] = np.cos(angles[i])
                directions[i, 1] = np.sin(angles[i])

        for i in range(size):
            fx, fy = 0., 0.
            if purposes[i] >= 0:
                fx, fy = _interpolate_force(fields[purposes[i]], locations[i, 0], locations[i, 1], xmin, ymin, cell)
            for c in range(2):
                pull = (.5 * alpha * (directions[i, c] * (distances[i] - current_distances[i]))
                        * (2. if i == 0 else 1.))
                push = (.5 * alpha * (directions[i + 1, c] * (current_distances[i + 1] - distances[i + 1]))
                        * (2. if i == size - 1 else 1.))
                locations[i, c] += (pull + push) + (fx if c == 0 else fy)

        if k >= eps_iter:
            converged = True
            for i in range(size):
                dx = locations[i, 0] - stored_locations[(k + 1) % eps_iter, i, 0]
                dy = locations[i, 1] - stored_locations[(k + 1) % eps_iter, i, 1]
                if not np.sqrt(dx * dx + dy * dy) < eps:
                    converged = False
            if converged:
                break
    return locations, k
