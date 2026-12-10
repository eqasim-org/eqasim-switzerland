"""Reusable file-based mode choice, shared by ordinary runs and calibration."""
from pathlib import Path
import numpy as np
import polars as pl

from mode_choice.defaults import MODES, CALIBRATION_CANTON_COLUMN, RUN_DEFAULTS, SELECTION_BATCH_COLUMNS
from mode_choice.tours.prepared import PreparedBatch
from mode_choice.selection.sampler import TourSampler
from mode_choice.tours.files import file_token, read_info, residence_cantons


class ModeChoice:
    """Select modes from person-batch Parquet files.

    Each run streams the relevant canton files in order. Optional in-memory caching
    reuses unchanged arrays without rereading files between evaluations; no
    routing, costs or base utilities are recomputed here. ``delta`` adjusts the
    five ASCs in MODES order; ``canton`` restricts an independent canton fit.
    ``canton_deltas`` evaluates requested cantons together in one pass and keeps
    separate counts and choices for their independent calibration states.
    ``last_counts`` includes all eligible residents; ``last_global_counts``
    excludes French residents for comparison with Swiss national survey targets.
    Optional ``batch_adjustments`` supplies personal car offsets and observes
    selected codes in place; static utilities and tour topology stay reusable.
    """

    def __init__(self, batch_paths, seed, sampler=None, *,
                 cache_prepared=RUN_DEFAULTS["mode_choice_cache_prepared_batches"]):
        self.paths = tuple(Path(path) for path in batch_paths)
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Duplicate tour batch paths")
        self.seed = seed
        self.sampler = sampler if sampler is not None else TourSampler()
        self.cache_prepared = cache_prepared
        self._prepared = {}
        self._batch_info = {}
        self._asc_offsets = ()
        self._utility_overrides = {}
        self.expectation_engine = None
        self.last_counts = np.zeros(len(MODES), dtype=np.int64)
        self.last_global_counts = np.zeros(len(MODES), dtype=np.int64)
        self.last_canton_counts = {}
        self.last_canton_choices = {}

    def run(self, delta=None, *, canton=None, draw_index=0, canton_deltas=None, batch_adjustments=None,
            collect_canton_counts=False):
        """Return a Polars table with exactly trip_id and mode."""
        outputs = []
        self.last_counts = np.zeros(len(MODES), dtype=np.int64)
        self.last_global_counts = np.zeros(len(MODES), dtype=np.int64)
        self.last_canton_counts, self.last_canton_choices = {}, {}
        canton_outputs = {}
        if canton is not None and canton_deltas is not None:
            raise ValueError('Choose either a single canton or canton-specific adjustments')
        if batch_adjustments is not None and canton is not None:
            raise ValueError('Network adjustments require a full-population evaluation')
        try:
            if canton_deltas is not None:
                paths = self._selected_paths(set(canton_deltas))
            else:
                paths = self.paths if canton is None else self._canton_paths(canton)
            for path in paths:
                info = self._info(path)
                token = info.token
                key = (path, canton)
                cached = self._prepared.get(key)
                if cached is not None and cached[0] != token:
                    cached[1].close()
                    del self._prepared[key]
                    cached = None
                if cached is None:
                    prepared = self._prepare(path, canton, info)
                    if prepared is None:
                        continue
                else:
                    prepared = cached[1]
                if self.cache_prepared and cached is None:
                    self._prepared[key] = (token, prepared)
                try:
                    car_offsets = (batch_adjustments.car_offsets(path, prepared.keys.height)
                                   if batch_adjustments is not None else None)
                    codes = prepared.sample_codes(delta, draw_index=draw_index, canton_deltas=canton_deltas,
                                                  car_offsets=car_offsets)
                    if batch_adjustments is not None:
                        batch_adjustments.observe(path, codes)
                    counts = prepared.counts(codes)
                    self.last_counts += counts
                    if prepared.global_eligible is None:
                        self.last_global_counts = None
                    elif self.last_global_counts is not None:
                        self.last_global_counts += (counts if prepared.global_eligible is prepared.eligible
                                                    else prepared.counts(codes, swiss_only=True))
                    if batch_adjustments is not None or (collect_canton_counts and canton_deltas is None):
                        for name, counts in prepared.canton_counts(codes).items():
                            self.last_canton_counts.setdefault(name, np.zeros(len(MODES), dtype=np.int64))
                            self.last_canton_counts[name] += counts
                    if canton_deltas is None or batch_adjustments is not None:
                        outputs.append(prepared.trip_ids.with_columns(pl.Series("mode", np.asarray(MODES)[codes])))
                    else:
                        for name, (counts, choices) in prepared.canton_results(codes).items():
                            self.last_canton_counts.setdefault(name, np.zeros(len(MODES), dtype=np.int64))
                            self.last_canton_counts[name] += counts
                            canton_outputs.setdefault(name, []).append(choices)
                            outputs.append(choices)
                finally:
                    if not self.cache_prepared:
                        prepared.close()
                        del prepared
            self.last_canton_choices = {name: pl.concat(tables) for name, tables in canton_outputs.items()}
            result = pl.concat(outputs) if outputs else pl.DataFrame(schema={"trip_id": pl.String, "mode": pl.String})
            if result["trip_id"].n_unique() != result.height:
                raise ValueError("Trip IDs occur in multiple tour batches")
            return result
        except BaseException:
            self.clear_cache()
            raise

    def _prepare(self, path, canton, info):
        columns = SELECTION_BATCH_COLUMNS if info.patterns is not None else None
        trips = pl.read_parquet(path, columns=columns)
        if path in self._utility_overrides:
            values = self._utility_overrides[path]
            if not trips['trip_id'].equals(values['trip_id']):
                raise ValueError('In-memory utility updates changed trip ordering')
            trips = trips.with_columns(values.drop('trip_id').get_columns())
        if canton is not None and info.cantons != (canton,):
            trips = trips.filter(pl.col(CALIBRATION_CANTON_COLUMN) == canton)
        if trips.is_empty():
            return None
        inputs = trips.with_columns(self._asc_offsets) if self._asc_offsets else trips
        return PreparedBatch(inputs, self.seed, self.sampler, assume_sorted=True, patterns=info.patterns)

    def prepared_batches(self, paths=None):
        """Stream immutable whole-person inputs for exact expected-choice fitting."""
        for path in self.paths if paths is None else paths:
            token = self._info(path).token
            key = (path, None)
            cached = self._prepared.get(key)
            if cached is not None and cached[0] != token:
                cached[1].close()
                del self._prepared[key]
                cached = None
            prepared = cached[1] if cached is not None else self._prepare(path, None, self._info(path))
            if prepared is None:
                raise ValueError('Expected calibration cannot drop an empty prepared batch')
            if self.cache_prepared and cached is None:
                self._prepared[key] = (token, prepared)
            try:
                yield path, prepared
            finally:
                if not self.cache_prepared:
                    prepared.close()

    def count_expected(self, delta=None, *, canton=None, canton_deltas=None, collect_canton_counts=False):
        """Sum exact tour marginals without sampling or creating trip-choice tables."""
        from mode_choice.selection.expectations import TourExpectations

        if canton is not None and canton_deltas is not None:
            raise ValueError('Choose either a single canton or canton-specific adjustments')
        if self.expectation_engine is None:
            self.expectation_engine = TourExpectations(self.sampler)
        delta = np.asarray(np.zeros(len(MODES)) if delta is None else delta, dtype=float)
        if delta.shape != (len(MODES),) or not np.isfinite(delta).all():
            raise ValueError('Expected five finite global ASC adjustments')
        selected = set(canton_deltas) if canton_deltas is not None else ({canton} if canton is not None else None)
        paths = self.paths if selected is None else self._selected_paths(selected)
        self.last_counts, self.last_global_counts = np.zeros(len(MODES)), np.zeros(len(MODES))
        self.last_canton_counts, self.last_canton_choices = {}, {}
        trips = 0
        for _, prepared in self.prepared_batches(paths):
            if prepared.eligible is None or not prepared.canton_names:
                raise ValueError('Expected share calibration requires trip distances and residence cantons')
            adjustments = np.tile(delta, (len(prepared.canton_names), 1))
            if canton_deltas is not None:
                for index, name in enumerate(prepared.canton_names):
                    if name in canton_deltas:
                        vector = np.asarray(canton_deltas[name], dtype=float)
                        if vector.shape != delta.shape or not np.isfinite(vector).all():
                            raise ValueError('Expected five finite ASC adjustments per canton')
                        adjustments[index] += vector
            probabilities, _ = self.expectation_engine.evaluate(prepared, np.zeros(prepared.keys.height),
                                                               canton_offsets=adjustments)
            eligible = prepared.eligible
            if selected is not None:
                active = np.array([name in selected for name in prepared.canton_names])
                eligible = eligible[active[prepared.canton_codes[eligible]]]
                trips += int(active[prepared.canton_codes].sum())
            else:
                trips += prepared.keys.height
            counts = probabilities[eligible].sum(axis=0)
            self.last_counts += counts
            global_rows = prepared.global_eligible
            if global_rows is None:
                self.last_global_counts = None
            elif self.last_global_counts is not None:
                if selected is not None:
                    global_rows = global_rows[active[prepared.canton_codes[global_rows]]]
                self.last_global_counts += (counts if global_rows is eligible
                                            else probabilities[global_rows].sum(axis=0))
            for index, name in enumerate(prepared.canton_names):
                if selected is None or name in selected:
                    self.last_canton_counts.setdefault(name, np.zeros(len(MODES)))
                    if len(prepared.canton_names) == 1:
                        self.last_canton_counts[name] += counts
                    else:
                        rows = eligible[prepared.canton_codes[eligible] == index]
                        self.last_canton_counts[name] += probabilities[rows].sum(axis=0)
        return trips

    def set_asc_offsets(self, global_delta=None, *, canton_deltas=None):
        """Rebase cached utilities in memory for a calibration phase.

        Deltas are relative to the original batch files, never to a previous
        rebase. Clear prepared arrays when the baseline changes, retaining the
        sampler's topology cache. Calling without arguments restores the files'
        original utilities. Subsequent runs reuse the adjusted arrays.
        """
        def vector(values):
            result = np.asarray(values, dtype=float)
            if result.shape != (len(MODES),) or not np.isfinite(result).all():
                raise ValueError("Expected one finite ASC offset per mode")
            return result

        global_delta = vector(global_delta if global_delta is not None else np.zeros(len(MODES)))
        canton_deltas = {canton: vector(values) for canton, values in (canton_deltas or {}).items()}
        offsets = []
        for i, mode in enumerate(MODES):
            value = pl.lit(float(global_delta[i]))
            cantons = {canton: float(values[i]) for canton, values in canton_deltas.items() if values[i] != 0.}
            if cantons:
                value += pl.col(CALIBRATION_CANTON_COLUMN).replace_strict(cantons, default=0.0, return_dtype=pl.Float64)
            if global_delta[i] != 0. or cantons:
                name = f"utility_{mode}"
                offsets.append((pl.col(name) + value).alias(name))
        self.clear_cache()
        self._asc_offsets = tuple(offsets)

    def update_utilities(self, path, values):
        """Replace raw utility columns without writing batches or rebuilding tours."""
        path = Path(path)
        columns = [name for name in values.columns if name != 'trip_id']
        if path not in self.paths or not columns or set(columns) - {f'utility_{mode}' for mode in MODES}:
            raise ValueError('Expected an existing batch and named utility columns')
        whole = self._prepared.get((path, None))
        keys = whole[1].trip_ids if whole is not None else pl.read_parquet(path, columns=['trip_id'])
        if not keys['trip_id'].equals(values['trip_id']):
            raise ValueError('In-memory utility updates must preserve trip identifiers and order')
        for name in columns:
            if values[name].null_count() or values[name].is_nan().any() or (values[name] == float('inf')).any():
                raise ValueError('In-memory routing produced invalid utilities')
        for (cached_path, canton), (_, prepared) in self._prepared.items():
            if cached_path != path:
                continue
            frame = (values if canton is None else
                     values.filter(pl.col('trip_id').is_in(prepared.trip_ids['trip_id'].implode())))
            offsets = [expr for expr in self._asc_offsets if expr.meta.output_name() in columns]
            if offsets:
                if prepared.canton_names:
                    frame = frame.with_columns(pl.Series(CALIBRATION_CANTON_COLUMN,
                                np.asarray(prepared.canton_names)[prepared.canton_codes]))
                frame = frame.with_columns(offsets)
            base = prepared.base.copy()
            for name in columns:
                base[:, MODES.index(name.removeprefix('utility_'))] = frame[name].to_numpy()
            if np.isnan(base).any() or np.isposinf(base).any():
                raise ValueError('In-memory routing produced invalid utilities')
            base.flags.writeable = False
            prepared.base = base
        self._utility_overrides[path] = values

    def checkpoint_batches(self, directory):
        """Persist raw routed utilities once for reproducible final-result replay."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        result = []
        for i, path in enumerate(self.paths):
            frame = pl.read_parquet(path)
            if path in self._utility_overrides:
                frame = frame.with_columns(self._utility_overrides[path].drop('trip_id').get_columns())
            target = directory / f'batch_{i}.parquet'
            frame.write_parquet(target, metadata=pl.read_parquet_metadata(path))
            result.append(target)
        return tuple(result)

    def replace_batches(self, paths):
        """Replace only routed utilities, retaining cached tour graphs and noise."""
        paths = tuple(Path(path) for path in paths)
        if len(paths) != len(self.paths) or len(set(paths)) != len(paths):
            raise ValueError('Routing updates must preserve the complete batch set')
        replacements = dict(zip(self.paths, paths))
        cached = {}
        try:
            for (old, canton), (_, prepared) in self._prepared.items():
                path = replacements[old]
                frame = pl.read_parquet(path)
                if canton is not None:
                    frame = frame.filter(pl.col(CALIBRATION_CANTON_COLUMN) == canton)
                if not frame.select('person_id', 'trip_index').equals(prepared.keys):
                    raise ValueError('Routing update changed person/trip ordering')
                frame = frame.with_columns(self._asc_offsets) if self._asc_offsets else frame
                base = frame.select([f'utility_{mode}' for mode in MODES]).to_numpy(order='c')
                if np.isnan(base).any() or np.isposinf(base).any():
                    raise ValueError('Routing update produced invalid utilities')
                base.flags.writeable = False
                prepared.base = base
                token = file_token(path)
                cached[(path, canton)] = (token, prepared)
                self._batch_info[path] = read_info(path, token)
            self._prepared = cached
            self.paths = paths
        except BaseException:
            self.clear_cache()
            raise

    def cantons(self):
        """Read small footer metadata; scan legacy residence columns only once."""
        return sorted({canton for path in self.paths for canton in self._info(path, require_cantons=True).cantons})

    def _info(self, path, *, require_cantons=False):
        token = file_token(path)
        info = self._batch_info.get(path)
        if info is None or info.token != token:
            if info is not None:
                for key in [key for key in self._prepared if key[0] == path]:
                    self._prepared.pop(key)[1].close()
            info = self._batch_info[path] = read_info(path, token)
        if require_cantons and info.cantons is None:
            info.cantons = residence_cantons(path)
        return info

    def _canton_paths(self, canton):
        return self._selected_paths({canton})

    def _selected_paths(self, cantons):
        paths = []
        for path in self.paths:
            if cantons.intersection(self._info(path, require_cantons=True).cantons):
                paths.append(path)
        return paths

    def clear_cache(self):
        for _, batch in self._prepared.values():
            batch.close()
        self._prepared.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.clear_cache()
        if self.sampler.random_pool is not None:
            self.sampler.random_pool.clear()
