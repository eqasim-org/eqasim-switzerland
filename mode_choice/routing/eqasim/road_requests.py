"""One mixed road request for selectable drivers and all fixed road demand."""
from pathlib import Path
import polars as pl
from mode_choice.routing import options
from mode_choice.routing.eqasim import endpoints
from scripts.monitoring import monitored


def configure(context):
    options.configure(context)
    context.stage("mode_choice.routing.eqasim.requests")
    context.stage("mode_choice.routing.eqasim.background")
    if context.config("use_marouter_in_mode_choice"):
        context.stage("mode_choice.routing.eqasim.weights")
    context.stage("mode_choice.data.facilities")


@monitored
def execute(context):

    # Reuse shared passenger and commercial facility endpoints.

    fixed = context.stage("mode_choice.routing.eqasim.background")
    fixed = endpoints.attach_background(context, fixed)
    cars = pl.scan_csv(context.stage("mode_choice.routing.eqasim.requests"),
                       schema_overrides={"identifier": pl.String, "person_id": pl.String})

    # Weigh driver demand; non-drivers are zero-flow passenger probes only.

    if context.config("use_marouter_in_mode_choice"):
        weights = context.stage("mode_choice.routing.eqasim.weights").lazy()
        cars = cars.join(weights, on="identifier", how="inner", validate="1:1", maintain_order="left")
    else:
        cars = cars.with_columns(pl.lit("car").alias("mode"))

    # Send all demand together: each MARouter request starts with zero flow.

    path = Path(context.path()) / "road_requests.csv"
    pl.concat([cars, fixed.lazy()], how="diagonal_relaxed").sink_csv(path)
    return str(path)


def validate(context):
    from synthesis.prepared.tables import implementation_token
    return implementation_token(__file__, endpoints.__file__)
