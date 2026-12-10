"""Refresh road utility terms while keeping tour topology and other modes fixed."""
from pathlib import Path

import polars as pl
from dmc.parameters import Parameters
from mode_choice.model.utilities import expressions
from mode_choice.routing.native.run import read_variables
from mode_choice.routing.results import complete_routes
from mode_choice.defaults import UNROUTABLE_TIME_MIN


def refresh_batches(inputs, sources, destinations, routes):
    parameters = Parameters.from_yaml(inputs['parameters'])
    utility = [expr for expr in expressions(parameters, **inputs['utility_options'])
               if expr.meta.output_name() in ('utility_car', 'utility_car_passenger')]
    variables = read_variables(routes)
    for i, (source, destination) in enumerate(zip(sources, destinations)):
        batch = pl.read_parquet(source)
        features = pl.read_parquet(sorted((Path(inputs['features']) / f'_batch={i}').glob('*.parquet'))).drop('_batch', strict=False)
        features = batch.select('trip_id').join(features, on='trip_id', validate='1:1', maintain_order='left')
        road = variables.join(batch.select('trip_id'), on='trip_id', how='semi')
        values = road_utilities(batch, features, road, utility)
        updated = batch.with_columns(values.drop('trip_id').get_columns())
        metadata = pl.read_parquet_metadata(source)
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp.parquet')
        updated.write_parquet(temporary, metadata=metadata)
        temporary.replace(target)


def road_utilities(batch, features, road, utility):
    """Update route time/distance; keep initial driving and parking terms fixed."""
    road = complete_routes(batch, road.select('trip_id', 'car_travel_time_min', 'car_distance_km'), ['car_travel_time_min'])
    features = features.drop([c for c in road.columns if c != 'trip_id'], strict=False).join(
        road, on='trip_id', validate='1:1', maintain_order='left').with_columns(
            pl.col('car_travel_time_min').alias('car_passenger_travel_time_min'),
            pl.col('car_distance_km').alias('car_passenger_distance_km'))
    values = features.select('trip_id', *[
        pl.when(pl.col('car_travel_time_min') < UNROUTABLE_TIME_MIN).then(expr)
          .otherwise(float('-inf')).alias(expr.meta.output_name()) for expr in utility])
    return values.with_columns([
        pl.when(batch[name].is_finite()).then(pl.col(name)).otherwise(float('-inf')).alias(name)
        for name in ('utility_car', 'utility_car_passenger')])


class MemoryUtilities:
    """Retain static Polars columns and refresh only two numeric utility vectors."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.parameters = Parameters.from_yaml(inputs['parameters'])
        self.utility = [expr for expr in expressions(self.parameters, **inputs['utility_options'])
                        if expr.meta.output_name() in ('utility_car', 'utility_car_passenger')]
        self.batches, self.features = [], []
        for i, path in enumerate(inputs['paths']):
            batch = pl.read_parquet(path)
            features = pl.read_parquet(sorted((Path(inputs['features']) / f'_batch={i}').glob('*.parquet'))).drop('_batch', strict=False)
            self.batches.append(batch)
            self.features.append(batch.select('trip_id').join(features, on='trip_id', validate='1:1', maintain_order='left'))

    def refresh(self, model, engine, indices):
        for path, batch, features, index in zip(model.paths, self.batches, self.features, indices):
            road = batch.select('trip_id').with_columns(
                pl.Series('car_travel_time_min', engine.times[index] / 60.),
                pl.Series('car_distance_km', engine.distances[index] / 1000.))
            values = road_utilities(batch, features, road, self.utility)
            model.update_utilities(path, values)
