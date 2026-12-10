"""Immutable batch inputs and reusable grouping for repeated tour choice."""
import numpy as np
import polars as pl
from data.external_population.constants import ExternalPopulationConstants

from mode_choice.defaults import MODES, CALIBRATION_MIN_DISTANCE_KM, PASSENGER_HISTORY_COLUMNS, TOUR_PATTERN_COLUMN, SAMPLING_WORKSPACE_BYTES, CALIBRATION_CANTON_COLUMN
from mode_choice.selection.random import generate
from mode_choice.selection.grouped import sample_group
from mode_choice.tours.build import assign_tours
from mode_choice.tours.patterns import tour_boundaries, prepare_plans


class PreparedBatch:
    """Prepare grouping, geometry, splits, count masks and random slices once.

    The retained arrays contain no sampled choices or utility-dependent weights.
    Every selection applies new alpha differences to the original base utilities.
    Use as a context manager to release the reserved random-buffer budget.
    """

    def __init__(self, trips, seed, sampler, *, assume_sorted=False, patterns=None):
        if "tour_index" not in trips.columns:
            trips = assign_tours(trips)
        elif not assume_sorted:
            trips = trips.sort("person_id", "trip_index")
        self.sampler, self.seed = sampler, seed
        self.keys = trips.select("person_id", "trip_index")
        self.trip_ids = trips.select('trip_id') if 'trip_id' in trips.columns else None
        self.base = trips.select([f"utility_{mode}" for mode in MODES]).to_numpy(order="c")
        if np.isnan(self.base).any() or np.isposinf(self.base).any():
            raise ValueError("Expected finite mode utilities or -inf for unavailable modes")
        self.base.flags.writeable = False
        persons, tours = trips["person_id"].to_numpy(), trips["tour_index"].to_numpy()
        self.boundaries = tour_boundaries(persons, tours)
        history = (0., 0.)
        present = set(PASSENGER_HISTORY_COLUMNS) & set(trips.columns)
        if present:
            if present != set(PASSENGER_HISTORY_COLUMNS):
                raise ValueError("Both passenger-history coefficients are required")
            coefficients = trips.select(PASSENGER_HISTORY_COLUMNS).unique()
            if coefficients.height != 1:
                raise ValueError("Passenger-history coefficients must be constant within a batch")
            history = coefficients.row(0)
        self.plans = []
        starts = self.boundaries[:-1]
        self.random_keys = [(seed, int(persons[start]), int(tours[start])) for start in starts]
        if patterns is not None:
            self.plans = prepare_plans(trips, self.boundaries, patterns, sampler, history)
        else:
            if TOUR_PATTERN_COLUMN in trips.columns:
                raise ValueError('Tour patterns are missing from the batch metadata')
            origins = trips.select("origin_x", "origin_y").to_numpy()
            destinations = trips.select("destination_x", "destination_y").to_numpy()
            purposes = trips["preceding_purpose"].to_numpy()
            for key, start, end in zip(self.random_keys, starts, self.boundaries[1:]):
                try:
                    self.plans.append(sampler.prepare(origins[start:end], destinations[start:end], purposes[start:end], passenger_history=history))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Mode choice failed for person {key[1]}, tour {key[2]}: {exc}") from exc
        groups = {}
        for i, plan in enumerate(self.plans):
            groups.setdefault(plan, []).append(i)
        self.groups = [(plan, np.asarray(indices)) for plan, indices in groups.items()]
        self.eligible = None
        if "euclidean_distance_km" in trips.columns:
            distances = trips["euclidean_distance_km"].to_numpy()
            self.eligible = np.flatnonzero(np.isfinite(distances) & (distances > CALIBRATION_MIN_DISTANCE_KM))
        self.canton_names = []
        if CALIBRATION_CANTON_COLUMN in trips.columns:
            self.canton_names = trips[CALIBRATION_CANTON_COLUMN].unique().sort().to_list()
            self.canton_codes = (np.zeros(trips.height, dtype=np.int32) if len(self.canton_names) == 1 else
                trips[CALIBRATION_CANTON_COLUMN].replace_strict(
                    {canton: i for i, canton in enumerate(self.canton_names)}, return_dtype=pl.Int32).to_numpy())
            self.tour_canton_codes = self.canton_codes[starts]
        self.global_eligible = None
        if self.eligible is not None and self.canton_names:
            external = ExternalPopulationConstants.canton_name
            self.global_eligible = self.eligible
            if external in self.canton_names:
                self.global_eligible = self.eligible[
                    self.canton_codes[self.eligible] != self.canton_names.index(external)]
        sizes = np.array([plan.gumbel_values if sampler.method == "gumbel" else plan.num_trips + (len(plan.final_targets) > 1)
                          for plan in self.plans], dtype=np.int64)
        self.noise_offsets = np.r_[0, sizes.cumsum()]
        if sampler.random_pool is not None:
            self.circular_offsets = sampler.random_pool.offsets(persons[starts], tours[starts])
            self.cached_tours, self.reserved_values = 0, 0
            self.noise, self.closed = None, False
        else:
            self.cached_tours, self.reserved_values = sampler.random_budget.reserve(self.noise_offsets[1:])
            self.closed = False
            try:
                self.noise = np.empty(self.reserved_values)
                for i in range(self.cached_tours):
                    start, end = self.noise_offsets[i:i+2]
                    self.noise[start:end] = generate(self.random_keys[i], sampler.method, int(end-start))
                self.noise.flags.writeable = False
            except BaseException:
                sampler.random_budget.release(self.reserved_values)
                raise

    def sample_codes(self, delta=None, *, draw_index=0, canton_deltas=None, car_offsets=None):
        """Return int8 mode codes; retain grouping across all calibration passes."""
        if self.closed:
            raise RuntimeError("Prepared batch is closed")
        if isinstance(draw_index, bool) or not isinstance(draw_index, (int, np.integer)) or draw_index < 0:
            raise ValueError("draw_index must be a nonnegative integer")
        if car_offsets is not None:
            car_offsets = np.asarray(car_offsets, dtype=float)
            if car_offsets.shape != (self.keys.height,) or not np.isfinite(car_offsets).all():
                raise ValueError('Expected one finite personal car ASC per trip')
        if delta is None:
            values = self.base
        else:
            delta = np.asarray(delta, dtype=float)
            if delta.shape != (len(MODES),) or not np.isfinite(delta).all():
                raise ValueError("Expected one finite alpha adjustment per mode")
            values = self.base + delta
        adjustments, active = None, None
        if canton_deltas is not None:
            if not self.canton_names:
                raise ValueError('Canton calibration requires residence attributes in the batch')
            adjustments = np.zeros((len(self.canton_names), len(MODES)))
            active = np.zeros(len(self.canton_names), dtype=bool)
            for i, canton in enumerate(self.canton_names):
                if canton in canton_deltas:
                    vector = np.asarray(canton_deltas[canton], dtype=float)
                    if vector.shape != (len(MODES),) or not np.isfinite(vector).all():
                        raise ValueError('Expected one finite alpha adjustment per mode and canton')
                    adjustments[i], active[i] = vector, True
        result = np.full(self.keys.height, -1, dtype=np.int8)
        for plan, group in self.groups:
            if active is not None:
                group = group[active[self.tour_canton_codes[group]]]
            noise_size = plan.gumbel_values if self.sampler.method == 'gumbel' else plan.num_trips + (len(plan.final_targets) > 1)
            # A strided view allocates no tour-by-draw index matrix. Selecting
            # its rows gathers retained tapes in native code instead of making
            # one Python call and one temporary array view per tour.
            circular = self.sampler.random_pool
            if circular is not None:
                windows = circular.windows(self.seed, draw_index, noise_size)
            else:
                windows = (np.lib.stride_tricks.sliding_window_view(self.noise, noise_size)
                           if draw_index == 0 and self.reserved_values >= noise_size else None)
            group_size = max(1, min(self.sampler.group_size, SAMPLING_WORKSPACE_BYTES // max(1, 8 * noise_size)))
            for left in range(0, len(group), group_size):
                indices = group[left:left + group_size]
                rows = self.boundaries[indices, None] + np.arange(plan.num_trips)
                if circular is not None:
                    noise = windows[self.circular_offsets[indices]]
                elif windows is not None and np.all(indices < self.cached_tours):
                    noise = windows[self.noise_offsets[indices]]
                else:
                    noise = np.stack([self._noise(i, draw_index) for i in indices])
                try:
                    utilities = values[rows]
                    if car_offsets is not None:
                        utilities[:, :, MODES.index('car')] += car_offsets[rows]
                    if adjustments is not None:
                        utilities += adjustments[self.tour_canton_codes[indices]][:, None, :]
                    result[rows] = sample_group(self.sampler, utilities, plan, noise)
                except (ValueError, TypeError) as exc:
                    key = self.random_keys[indices[0]]
                    raise ValueError(f"Mode choice failed in group starting with person {key[1]}, tour {key[2]}: {exc}") from exc
        return result

    def _noise(self, i, draw_index):
        left, right = self.noise_offsets[i:i+2]
        return (self.noise[left:right] if i < self.cached_tours and draw_index == 0 else
                generate(self.random_keys[i], self.sampler.method, int(right-left), draw_index))

    def counts(self, codes, *, swiss_only=False):
        """Count eligible legs; national survey comparisons exclude French residents."""
        if self.eligible is None:
            raise ValueError("Trip distances are required for calibration shares")
        eligible = self.global_eligible if swiss_only else self.eligible
        if eligible is None:
            raise ValueError('Global calibration requires residence cantons to exclude French residents')
        selected = codes[eligible]
        return np.bincount(selected[selected >= 0], minlength=len(MODES))

    def canton_counts(self, codes):
        """Count eligible trips per canton without materializing any choice tables."""
        if self.eligible is None:
            raise ValueError('Trip distances are required for calibration shares')
        eligible = self.eligible[codes[self.eligible] >= 0]
        counts = np.bincount(self.canton_codes[eligible] * len(MODES) + codes[eligible],
                             minlength=len(self.canton_names) * len(MODES)).reshape(-1, len(MODES))
        return dict(zip(self.canton_names, counts))

    def canton_results(self, codes):
        """Materialize active cantons and count eligible trips without resampling."""
        counts = self.canton_counts(codes)
        result = {}
        for i, canton in enumerate(self.canton_names):
            selected = (self.canton_codes == i) & (codes >= 0)
            if selected.any():
                choices = self.trip_ids.filter(pl.Series(selected)).with_columns(
                    pl.Series('mode', np.asarray(MODES)[codes[selected]]))
                result[canton] = (counts[canton], choices)
        return result

    def materialize(self, codes):
        return self.keys.with_columns(pl.Series("mode", np.asarray(MODES)[codes]))

    def close(self):
        if not self.closed:
            self.sampler.random_budget.release(self.reserved_values)
            self.noise = None
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
