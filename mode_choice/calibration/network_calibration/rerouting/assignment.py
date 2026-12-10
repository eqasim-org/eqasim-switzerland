"""Native hourly congestion refresh from exact whole-tour car probabilities."""
from pathlib import Path
import logging

import numpy as np
import polars as pl
from mode_choice.defaults import MODES
from mode_choice.routing.native.run import run_assignment

logger = logging.getLogger(__name__)


class AssignmentFeedback:
    """Keep fixed demand weights, trip indices and the latest hourly network state."""

    def __init__(self, inputs, executable, directory, threads):
        self.inputs, self.executable = inputs, str(executable)
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.weights = np.fromfile(Path(inputs['demand']) / 'weight.bin', dtype='<f8')
        self.indices = []
        seen = []
        for i, path in enumerate(inputs['paths']):
            features = pl.read_parquet(sorted((Path(inputs['features']) / f'_batch={i}').glob('*.parquet')),
                                      columns=['trip_id', '_demand'])
            ordered = pl.read_parquet(path, columns=['trip_id']).join(features, on='trip_id',
                                        validate='1:1', maintain_order='left')
            if ordered['_demand'].null_count():
                raise ValueError('Native demand does not cover every selectable trip')
            index = ordered['_demand'].to_numpy().astype(np.int64)
            self.indices.append(index)
            seen.append(index)
        indices = np.concatenate(seen)
        if len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= len(self.weights)).any():
            raise ValueError('Duplicate or invalid selectable native demand indices')
        self.settings = dict(line.split() for line in Path(inputs['settings']).read_text().splitlines() if line.strip())
        self.settings.update(threads=threads, max_iterations=0)
        self.state = self._warm_state()

    def _warm_state(self):
        existing = self.inputs['warmup'].get('travel_times')
        free = np.fromfile(Path(self.inputs['graph']) / 'free_time.bin', dtype='<f8')
        if existing and Path(existing).is_file():
            if Path(existing).stat().st_size != 24 * len(free) * 8:
                raise ValueError('Warmup network state has incompatible arc/hour dimensions')
            return Path(existing)
        # Legacy cached runs exported sparse positive-flow states. Other arcs
        # start at free flow; all subsequent states are persisted densely.
        target = self.root / 'warmup_travel_times.bin'
        state = np.memmap(target, dtype='<f8', mode='w+', shape=(24, len(free)))
        state[:] = free
        rows = pl.read_csv(self.inputs['warmup']['states'], columns=['hour', 'arc', 'travel_time'])
        if rows.height:
            hours, arcs, times = (rows[name].to_numpy() for name in rows.columns)
            if (rows.unique(['hour', 'arc']).height != rows.height or (hours < 0).any() or (hours >= 24).any()
                    or (arcs < 0).any() or (arcs >= len(free)).any() or not np.isfinite(times).all()
                    or (times < free[arcs]).any()):
                raise ValueError('Invalid legacy warmup link states')
            state[hours, arcs] = times
        state.flush()
        del state
        logger.info('Loaded legacy warmup hourly states; unrecorded arcs use free flow')
        return target

    def refresh(self, calibration, directory):
        """Compute probabilities once per batch, then leave flow/VDF/routing to C++."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.update_weights(calibration)
        weight_file = root / 'probabilities.bin'
        self.weights.astype('<f8', copy=False).tofile(weight_file)
        settings = root / 'settings.txt'
        settings.write_text(''.join(f'{name} {value}\n' for name, value in self.settings.items()))
        command = [self.executable, 'refresh', self.inputs['graph'], self.inputs['demand'], str(root),
                   str(settings), str(self.state), str(weight_file)]
        run_assignment(command, root / 'assignment.log')
        self.state = root / 'travel_times.bin'
        iterations = pl.read_csv(root / 'iterations.csv')
        self.last_change = float(iterations['bpr_residual'].max() or 0.)
        return root / 'car_routes.csv'

    def update_weights(self, calibration):
        """Use the accepted working state's tour marginals and preserve fixed fleet demand."""
        population = calibration.population
        state = getattr(calibration, 'accepted', None) or calibration.best
        theta, cantons = state['theta'], state['canton']
        change, trips = 0., 0
        for i, (path, prepared, arrays, offsets) in enumerate(population._batches(theta)):
            local = np.asarray([cantons[population.canton_index[name]] for name in prepared.canton_names])
            probabilities, _ = population.engine.evaluate(prepared, offsets, canton_offsets=local)
            car = probabilities[:, MODES.index('car')]
            if len(car) != len(self.indices[i]) or not np.isfinite(car).all() or (car < -1e-12).any() or (car > 1+1e-12).any():
                raise ValueError('Expected one finite car probability per selectable trip')
            change += float(np.abs(self.weights[self.indices[i]] - car).sum())
            trips += len(car)
            self.weights[self.indices[i]] = np.clip(car, 0., 1.)
        self.last_probability_change = change / max(1, trips)


class MemoryAssignmentFeedback(AssignmentFeedback):
    """Retain graph, packed routes and hourly states in a persistent C++ engine."""

    def __init__(self, inputs, executable, directory, threads):
        from mode_choice.routing.native.memory import RoutingEngine
        super().__init__(inputs, executable, directory, threads)
        settings = self.root / 'settings.txt'
        settings.write_text(''.join(f'{name} {value}\n' for name, value in self.settings.items()))
        self.engine = RoutingEngine(Path(executable).with_suffix('.so'), inputs['graph'], inputs['demand'], settings, self.state)
        self.state = None

    def _warm_state(self):
        free = np.fromfile(Path(self.inputs['graph']) / 'free_time.bin', dtype='<f8')
        existing = self.inputs['warmup'].get('travel_times')
        if existing and Path(existing).is_file():
            state = np.fromfile(existing, dtype='<f8')
            if state.size != 24 * len(free):
                raise ValueError('Warmup network state has incompatible arc/hour dimensions')
            return state.reshape(24, -1)
        state = np.broadcast_to(free, (24, len(free))).copy()
        rows = pl.read_csv(self.inputs['warmup']['states'], columns=['hour', 'arc', 'travel_time'])
        if rows.height:
            hour, arc, time = (rows[name].to_numpy() for name in rows.columns)
            if ((hour < 0).any() or (hour >= 24).any() or (arc < 0).any() or (arc >= len(free)).any()
                    or not np.isfinite(time).all() or (time < free[arc]).any()
                    or rows.unique(['hour', 'arc']).height != rows.height):
                raise ValueError('Invalid legacy warmup link states')
            state[hour, arc] = time
        return state

    def refresh(self, calibration, directory):
        self.update_weights(calibration)
        self.engine.refresh(self.weights)
        self.last_change = float(self.engine.statistics[:, 4].max())
        logger.info('Persistent CCH retained %.3f GiB of route/state buffers; deterministic minimum-cost paths, '
                    'no route sampling or intermediate text export',
                    self.engine.size(4) / 2**30)

    def close(self):
        self.engine.close()
