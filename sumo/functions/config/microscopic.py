"""Urban microscopic simulation preset; local behavioral calibration is separate."""

from pathlib import Path

from sumo import default
from sumo.functions.config import simulation, tools


def configure_profile(context):
    context.config("sumo_micro_step_length", default.sumo_micro_step_length)
    context.config("sumo_micro_action_step_length", default.sumo_micro_action_step_length)
    context.config("sumo_micro_options", default.sumo_micro_options)


def write(context, network=None, routes=None, additional=None):
    sections = simulation.sections(context, network=network, routes=routes, additional=additional)
    step = tools.positive(
        context.config("sumo_micro_step_length"), "sumo_micro_step_length"
    )
    action = tools.positive(
        context.config("sumo_micro_action_step_length"), "sumo_micro_action_step_length"
    )
    if step > 1 or action < step or abs(action / step - round(action / step)) > 1e-8:
        raise ValueError(
            "Use step <= 1 s and an action interval that is a multiple of the step"
        )

    # Use the established Krauss model with subsecond integration and explicit diagnostics.

    sections["time"]["step-length"] = step
    sections["processing"].update(
        {
            "default.carfollowmodel": "Krauss",
            "default.action-step-length": action,
            "step-method.ballistic": True,
            "collision.action": "warn",
            "collision.check-junctions": True,
        }
    )
    return tools.write_config(
        Path(context.path()) / "microscopic.sumocfg",
        "sumoConfiguration",
        sections,
        context.config("sumo_micro_options"),
    )
