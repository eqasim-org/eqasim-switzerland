import numpy as np
import numpy.linalg as la
from numba import njit
import logging
from contextlib import contextmanager

logger = logging.getLogger("synpp")


class UniformRandomStream:
    """Let compiled kernels draw from the existing RandomState's MT19937 stream.

    Synchronize at kernel boundaries, preserving cached normal draws as well as
    the exact number of uniforms consumed before an early exit. Each worker owns
    its stream; no global Numba random state or extra seed is used.
    """

    def __init__(self, random):
        self.random = random
        self.generator = np.random.Generator(np.random.MT19937(0))

    @contextmanager
    def synchronized(self):
        name, key, position, has_gauss, cached_gaussian = self.random.get_state()
        self.generator.bit_generator.state = {
            "bit_generator": name, "state": {"key": key, "pos": position}}
        try:
            yield self.generator
        finally:
            state = self.generator.bit_generator.state["state"]
            self.random.set_state((name, state["key"], state["pos"], has_gauss, cached_gaussian))

def check_feasibility(distances, direct_distance, consider_total_distance=True):
    return calculate_feasibility(distances, direct_distance, consider_total_distance) == 0.0

def calculate_feasibility(distances, direct_distance, consider_total_distance=True):
    total_distance = np.sum(distances)

    remaining_distance = total_distance - distances
    delta = float(np.max(distances - direct_distance - remaining_distance))

    if consider_total_distance:
        delta = max(delta, direct_distance - total_distance)

    return float(max(delta, 0.0))

class DiscretizationSolver:
    def solve(self, problem, locations):
        raise NotImplementedError()

class RelaxationSolver:
    def solve(self, problem, distances):
        raise NotImplementedError()

class DistanceSampler:
    def sample(self, problem):
        raise NotImplementedError()

class AssignmentObjective:
    def evaluate(self, problem, distance_result, relaxation_result, discretization_result):
        raise NotImplementedError()

class AssignmentSolver:
    def __init__(self, distance_sampler, relaxation_solver, discretization_solver, objective,
                 maximum_iterations=1000, proposal_acceptance=None, fallback_repair=None):
        self.maximum_iterations    = maximum_iterations
        self.relaxation_solver     = relaxation_solver
        self.distance_sampler      = distance_sampler
        self.discretization_solver = discretization_solver
        self.objective             = objective
        self.proposal_acceptance   = proposal_acceptance
        self.fallback_repair       = fallback_repair

    def solve(self, problem):
        best_result = None
        valid_candidates = 0
        rejected_candidates = 0
        accepted = False

        for assignment_iteration in range(self.maximum_iterations):
            distance_result = self.distance_sampler.sample(problem)

            relaxation_result     = self.relaxation_solver.solve(problem, distance_result["distances"])
            discretization_result = self.discretization_solver.solve(problem, relaxation_result["locations"])

            assignment_result = self.objective.evaluate(problem, distance_result, relaxation_result, discretization_result)
            assignment_result.update(
                distance=distance_result, relaxation=relaxation_result,
                discretization=discretization_result, iterations=assignment_iteration
            )

            is_better = False
            if best_result is None:
                is_better = True
            elif assignment_result["valid"] and not best_result["valid"]:
                # Always prefer a valid solution over an invalid one.
                is_better = True
            elif assignment_result["valid"] == best_result["valid"] and assignment_result["objective"] < best_result["objective"]:
                is_better = True

            if is_better:
                best_result = assignment_result

            # Country preference is checked only after physical feasibility.
            # A rejection repeats the whole proposal, including distance sampling.
            if assignment_result["valid"]:
                valid_candidates += 1
                if self.proposal_acceptance is None or self.proposal_acceptance.accept(
                        self.proposal_acceptance.probability(problem, discretization_result)):
                    best_result = assignment_result
                    accepted = True
                    break
                rejected_candidates += 1

        # At the attempt limit, preserve the best physical solution and expose
        # whether the country preference or geometric feasibility was unmet.
        probability = (1.0 if self.proposal_acceptance is None else
                       self.proposal_acceptance.probability(problem, best_result["discretization"]))
        repair_diagnostics = dict(repair_attempted=False, repair_trials=0,
                                  repair_success=False, repair_status="not_attempted")
        original_valid, original_probability = bool(best_result["valid"]), probability
        if not accepted and probability < 1 and self.fallback_repair is not None:
            best_result, repair_diagnostics = self.fallback_repair.repair(problem, best_result)
            probability = self.proposal_acceptance.probability(problem, best_result["discretization"])
            if repair_diagnostics["repair_success"]:
                assert best_result["valid"] and probability == 1
                accepted = True
        best_result.update(
            attempts=assignment_iteration + 1,
            valid_candidates=valid_candidates,
            rejected_valid_candidates=rejected_candidates,
            preference_accepted=accepted,
            preference_probability=probability,
            preference_fallback=bool(not accepted and best_result["valid"] and probability < 1),
            preference_invalid_fallback=bool(not best_result["valid"] and probability < 1),
            pre_repair_valid=original_valid, pre_repair_probability=original_probability,
            **repair_diagnostics
        )

        return best_result
    

class GeneralRelaxationSolver(RelaxationSolver):
    def __init__(self, chain_solver, tail_solver = None, free_solver = None):
        self.chain_solver = chain_solver
        self.tail_solver = tail_solver
        self.free_solver = free_solver

    def solve(self, problem, distances):
        if problem["origin"] is None and problem["destination"] is None:
            return self.free_solver.solve(problem, distances)

        elif problem["origin"] is None or problem["destination"] is None:
            return self.tail_solver.solve(problem, distances)

        else:
            return self.chain_solver.solve(problem, distances)
        

def sample_tail(random, anchor, distances):
    angles = random.random_sample(len(distances)) * 2.0 * np.pi
    offsets = np.vstack([np.cos(angles), np.sin(angles)]).T * distances[:, np.newaxis]

    locations = [anchor]

    for k in range(len(distances)):
        locations.append(locations[-1] + offsets[k])

    return np.vstack(locations[1:])



class ChainTailRelaxationSolver(RelaxationSolver):
    def __init__(self, chain_solver, tail_solver):
        self.chain_solver = chain_solver
        self.tail_solver = tail_solver

    def solve(self, problem, distances):
        if problem["origin"] is None and problem["destination"] is None:
            raise RuntimeError("Both origin and destination are not available")

        elif problem["origin"] is None or problem["destination"] is None:
            return self.tail_solver.solve(problem, distances)

        else:
            return self.chain_solver.solve(problem, distances)


class AngularTailSolver(RelaxationSolver):
    def __init__(self, random):
        self.random = random

    def solve(self, problem, distances):
        anchor, reverse = None, None

        if problem["origin"] is None:
            anchor = problem["destination"]
            reverse = False

        elif problem["destination"] is None:
            anchor = problem["origin"]
            reverse = True

        else:
            raise RuntimeError("Invalid chain for AngularTailSolver")

        locations = sample_tail(self.random, anchor, distances)
        if reverse: locations = locations[::-1,:]

        assert len(locations) == len(distances)
        return dict(valid = True, locations = locations)


# ---------------------------
# Optimized GravityChainSolver using Numba for the simulation loop
# ---------------------------
@njit(cache=True)
def _gravity_simulation_loop(locations, distances, alpha, eps, maximum_iterations, origin_weights, destination_weights):
    # locations: shape (N,2), distances: shape (L,) where L = N-1.
    N = locations.shape[0]
    L = distances.shape[0]
    valid = False
    # Reuse scratch space instead of allocating four arrays every iteration.
    diff = np.empty((L, 2))
    lengths = np.empty(L)
    offset = np.empty(L)
    unit_dirs = np.empty((L, 2))
    for k in range(maximum_iterations):
        # Compute differences and lengths for each consecutive pair.
        for i in range(L):
            diff[i, 0] = locations[i, 0] - locations[i+1, 0]
            diff[i, 1] = locations[i, 1] - locations[i+1, 1]
            lengths[i] = np.sqrt(diff[i, 0] * diff[i, 0] + diff[i, 1] * diff[i, 1])
        # Compute offsets and unit directions.
        for i in range(L):
            offset[i] = distances[i] - lengths[i]
            safe_length = lengths[i] if lengths[i] >= 1.0 else 1.0
            unit_dirs[i, 0] = diff[i, 0] / safe_length
            unit_dirs[i, 1] = diff[i, 1] / safe_length

        # Check convergence: all abs(offset) < eps.
        converged = True
        for i in range(L):
            if np.abs(offset[i]) >= eps:
                converged = False
                break
        if converged:
            valid = True
            return locations, k, valid

        # Apply adjustments for intermediate points: points 1 to N-2.
        for i in range(1, N-1):
            # For point i, adjustment is based on segment i-1 and segment i.
            # Note: origin_weights and destination_weights are arrays with shape (L,2).
            # We compute each coordinate separately.
            adj0 = (-0.5 * alpha * offset[i-1] * unit_dirs[i-1, 0] * origin_weights[i-1, 0] +
                    0.5 * alpha * offset[i]   * unit_dirs[i, 0]   * destination_weights[i, 0])
            adj1 = (-0.5 * alpha * offset[i-1] * unit_dirs[i-1, 1] * origin_weights[i-1, 1] +
                    0.5 * alpha * offset[i]   * unit_dirs[i, 1]   * destination_weights[i, 1])
            locations[i, 0] += adj0
            locations[i, 1] += adj1
    return locations, maximum_iterations, valid


class GravityChainSolver:
    def __init__(self, random, alpha=0.3, eps=1e-2, maximum_iterations=1000, lateral_deviation=None):
        self.alpha = alpha
        self.eps   = eps
        self.maximum_iterations = maximum_iterations
        self.random = random
        self.lateral_deviation = lateral_deviation

    def solve_two_points(self, problem, origin, destination, distances, direction, direct_distance):
        if direct_distance == 0.0:
            location = origin + direction * distances[0]

            return dict(
                valid=(distances[0] == distances[1]),
                locations=location.reshape(-1, 2),
                iterations=None
            )
        
        elif direct_distance > np.sum(distances):
            ratio = 1.0

            if distances[0] > 0.0 or distances[1] > 0.0:
                ratio = distances[0] / np.sum(distances)

            location = origin + direction * ratio * direct_distance

            return dict(
                valid = False, locations = location.reshape(-1, 2), iterations = None
            )
        
        elif direct_distance < np.abs(distances[0] - distances[1]):
            ratio = 1.0

            if distances[0] > 0.0 or distances[1] > 0.0:
                ratio = distances[0] / np.sum(distances)

            maximum_distance = max(distances)
            location = origin + direction * ratio * maximum_distance

            return dict(
                valid = False, locations = location.reshape(-1, 2), iterations = None
            )
        
        else:
            A = 0.5 * (distances[0]**2 - distances[1]**2 + direct_distance**2) / direct_distance
            H = np.sqrt(max(0, distances[0]**2 - A**2))
            r = self.random.random_sample()

            center = origin + direction * A
            offset = direction * H
            offset = np.array([offset[0, 1], -offset[0, 0]])

            location = center + (1.0 if r < 0.5 else -1.0) * offset

            return dict(
                valid=True,
                locations=location.reshape(-1, 2),
                iterations=None
            )

    def solve(self, problem, distances):
        origin, destination = problem["origin"], problem["destination"]

        if origin is None or destination is None:
            logger.error("Invalid chain for GravityChainSolver: %s", problem)
            raise RuntimeError("Invalid chain for GravityChainSolver")

        direct_distance = float(la.norm(destination - origin))

        if direct_distance < 1e-12: # We have a zero direct distance, choose a direction randomly
            angle = self.random.random() * 2.0 * np.pi
            direction = np.array([
                np.cos(angle), np.sin(angle)
            ]).reshape((1, 2))

        else:
            direction = (destination - origin) / direct_distance

        normal = np.array([direction[0, 1], -direction[0, 0]])

        if problem["size"] == 1:
            return self.solve_two_points(problem, origin, destination, distances, direction, direct_distance)

        # Prepare initial locations.
        if np.sum(distances) < 1e-12:
            shares = np.linspace(0, 1, len(distances) - 1)
        else:
            shares = np.cumsum(distances[:-1]) / np.sum(distances)

        initial_points = origin + direction * shares[:, np.newaxis] * direct_distance
        locations      = np.vstack([origin, initial_points, destination])

        if not check_feasibility(distances, direct_distance):
            return dict(valid=False, locations=locations[1:-1], iterations=None)

        lateral_deviation = self.lateral_deviation if self.lateral_deviation is not None else max(direct_distance, 1.0)
        noise = self.random.normal(size=(len(distances)-1, 1)) - 0.5
        locations[1:-1] += normal * 2.0 * lateral_deviation * noise

        nseg = len(distances)  # number of segments = len(locations)-1
        origin_weights = np.ones((nseg, 2))
        origin_weights[0, :] = 2.0
        destination_weights = np.ones((nseg, 2))
        destination_weights[-1, :] = 2.0

        # Call the optimized gravity simulation loop.
        optimized_locations, iterations, valid = _gravity_simulation_loop(
            locations.copy(), distances, self.alpha, self.eps, self.maximum_iterations,
            origin_weights, destination_weights
        )
        # Return only the intermediate (adjusted) locations.
        return dict(valid=valid, locations=optimized_locations[1:-1], iterations=iterations)


class FeasibleDistanceSampler(DistanceSampler):
    def __init__(self, random, maximum_iterations=1000):
        self.maximum_iterations = maximum_iterations
        self.random = random

    def sample_distances(self, problem):
        # Return distance chains per row
        raise NotImplementedError()

    def sample(self, problem):
        origin, destination = problem["origin"], problem["destination"]

        if origin is None and destination is None:
            distances = self.sample_distances(problem)
            return dict(valid = True, distances = distances, iterations = None)

        elif origin is None: # This is a left tail
            distances = self.sample_distances(problem)
            return dict(valid = True, distances = distances, iterations = None)

        elif destination is None: # This is a right tail
            distances = self.sample_distances(problem)
            return dict(valid = True, distances = distances, iterations = None)

        direct_distance = float(la.norm(destination - origin))

        # One point and two trips
        if direct_distance < 1e-3 and problem["size"] == 1:
            distances = self.sample_distances(problem)
            distances = np.array([distances[0], distances[0]])

            return dict(valid=True, distances=distances, iterations=None)

        # This is the general case
        best_distances = None
        best_delta = None

        for k in range(self.maximum_iterations):
            distances = self.sample_distances(problem)
            delta = calculate_feasibility(distances, direct_distance)

            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_distances = distances

                if delta == 0.0:
                    break

        return dict(
            valid=best_delta == 0.0,
            distances=best_distances,
            iterations=k
        )


class DiscretizationErrorObjective(AssignmentObjective):
    def __init__(self, thresholds, random, detour_factor=None):
        self.thresholds = thresholds
        self.detour_factor = detour_factor
        self.random = random
        self.use_detour_factor = detour_factor is not None
        self.detour_objective_weight = float(self.thresholds.get("detour_objective_weight", 1.0))
        self.detour_objective_epsilon = float(self.thresholds.get("detour_objective_epsilon", 200.0))
        if self.use_detour_factor:
            logger.info(
                "Using detour factor with threshold: %s, objective weight: %s, epsilon: %s",
                self.thresholds["detour_factor"],
                self.detour_objective_weight,
                self.detour_objective_epsilon,
            )

    def evaluate(self, problem, distance_result, relaxation_result, discretization_result):
        sampled_distances = distance_result["distances"]

        discretized_locations = []
        if not problem["origin"] is None: discretized_locations.append(problem["origin"])
        discretized_locations.append(discretization_result["locations"])
        if not problem["destination"] is None: discretized_locations.append(problem["destination"])
        discretized_locations = np.vstack(discretized_locations)

        discretized_distances = la.norm(discretized_locations[:-1] - discretized_locations[1:], axis=1)
        discretization_error = np.abs(sampled_distances - discretized_distances)

        objective = 0.0
        for error, mode in zip(discretization_error, problem["modes"]):
            target_error = self.thresholds[mode]
            excess_error = max(0.0, error - target_error)
            objective = max(objective, excess_error)

        valid = objective == 0.0
        valid &= distance_result["valid"]
        valid &= relaxation_result["valid"]
        valid &= discretization_result["valid"]

        # Check detour factor validity if applicable
        detour_factor_validity, detour_factor_objective =  self.check_detour_factor(problem, discretized_locations)
        valid &= detour_factor_validity
        objective += detour_factor_objective

        return dict(valid=valid, objective=objective)

    def check_detour_factor(self, problem, discretized_locations):
        if not self.use_detour_factor:
            return True, 0.0

        if discretized_locations.shape[0] < 2:
            return True, 0.0

        origin_x = discretized_locations[:-1, 0]
        origin_y = discretized_locations[:-1, 1]
        destination_x = discretized_locations[1:, 0]
        destination_y = discretized_locations[1:, 1]

        detour_factors = np.asarray(self.detour_factor.get_detour_factor(
            origin_x, origin_y, destination_x, destination_y
        ), dtype=float)

        # Treat invalid routed factors as very high detours.
        threshold = self.thresholds["detour_factor"]
        detour_factors = np.where(np.isfinite(detour_factors), detour_factors, threshold + 5.0)

        euclidean_distances = la.norm(discretized_locations[:-1] - discretized_locations[1:], axis=1)
        excess_detour = np.maximum(0.0, detour_factors - threshold)
        per_leg_penalty = excess_detour * (euclidean_distances + self.detour_objective_epsilon)

        probs = np.array(
            [self.probability_to_unvalid_based_on_detour_factor(v) for v in detour_factors],
            dtype=float
        )

        activity_durations = np.asarray(problem.get("activity_durations", np.zeros_like(probs)), dtype=float)
        if len(activity_durations) != len(probs):
            activity_durations = np.resize(activity_durations, len(probs))
        long_activity_mask = np.isfinite(activity_durations) & (activity_durations >= 3.0 * 3600.0)

        # Allow high detour legs ending at long-duration activities.
        probs[long_activity_mask] = 0.0
        per_leg_penalty[long_activity_mask] = 0.0

        high_idx = np.where(probs > 0.0)[0]
        if len(high_idx) == 0:
            return True, 0.0

        same_anchor = False
        if (problem.get("origin") is not None) and (problem.get("destination") is not None):
            same_anchor = bool(la.norm(problem["destination"] - problem["origin"]) < 1e-6)

        # Rule 1 (and tails): if same anchors, invalidate stochastically when high detours are present.
        if same_anchor or (problem.get("origin") is None) or (problem.get("destination") is None):
            p_invalid = 1.0 - np.prod(1.0 - probs[high_idx])
            objective_penalty = self.detour_objective_weight * float(np.max(per_leg_penalty[high_idx]))
            return self.random.random_sample() >= p_invalid, objective_penalty

        # Rule 2: for different anchors, allow one high-detour leg, penalize only additional ones.
        if len(high_idx) <= 1:
            return True, 0.0

        sorted_by_prob = high_idx[np.argsort(probs[high_idx])[::-1]]
        extra_idx = sorted_by_prob[1:]
        extra_probs = probs[extra_idx]
        p_invalid = 1.0 - np.prod(1.0 - extra_probs)
        objective_penalty = self.detour_objective_weight * float(np.max(per_leg_penalty[extra_idx]))
        return self.random.random_sample() >= p_invalid, objective_penalty

    def probability_to_unvalid_based_on_detour_factor(self, detour_factor):
        threshold = self.thresholds["detour_factor"]
        if detour_factor<threshold:
            return 0.0
        elif detour_factor<threshold+0.5:
            return 0.8
        elif detour_factor<threshold+1:
            return 0.95
        elif detour_factor<threshold+2:
            return 0.99
        else:
            return 1.0
