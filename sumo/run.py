"""Select microscopic or mesoscopic execution of the cut SUMO scenario."""

from scripts.monitoring import monitored
from sumo import default
from sumo.functions.scenario.modes import require_mode_choice


def configure(context):
    require_mode_choice(context)
    model = context.config("sumo_simulation_model", default.sumo_simulation_model)
    if model not in {"microscopic", "mesoscopic"}:
        raise ValueError("sumo_simulation_model must be 'microscopic' or 'mesoscopic'")
    context.stage("sumo.simulation.run_" + model)


@monitored
def execute(context):

    # Return the selected regional simulation's cached output paths.

    return context.stage(
        "sumo.simulation.run_" + context.config("sumo_simulation_model")
    )
