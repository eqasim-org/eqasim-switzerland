"""Use a completed fit directly or import a saved standalone/resumed fit."""
import hashlib
import json
import math
from pathlib import Path

from calibration.pt_routing_dib.settings import INITIAL, routing_parameters


def configure(context):
    context.config("pt_routing_dib_parameters_path", "")
    if not context.config("pt_routing_dib_parameters_path"):
        context.stage("calibration.pt_routing_dib.calibrate")


def execute(context):

    # Select the pipeline result or the explicit saved parameter artifact.

    path = context.config("pt_routing_dib_parameters_path")
    parameters = json.loads(Path(path).expanduser().read_text()) if path else context.stage("calibration.pt_routing_dib.calibrate")

    # Verify the established shared XML writer's complete parameter contract.

    expected = routing_parameters(INITIAL)
    if set(parameters) != set(expected):
        raise ValueError("PT parameter artifact has missing or unknown fields")
    for name, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("Invalid PT routing coefficient: " + name)
        if name.startswith("raptorPenalties:") and value < 0:
            raise ValueError("Transfer costs must be nonnegative")
        if name.endswith("_u_h") and value >= 0:
            raise ValueError("Time utilities must be negative")
    if parameters["travelTimeRail_u_h"] != -1. or parameters["perTransfer_u"] != 0.:
        raise ValueError("Expected rail-normalized utilities and zero common transfer base")
    if parameters["waitTime_u_h"] > -1.:
        raise ValueError("Waiting utility must be at most -1 per hour")

    # Return a schema shared by production routing and simulation.

    return parameters


def validate(context):
    path = context.config("pt_routing_dib_parameters_path")
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("settings.py").read_bytes())
    if path:
        source = Path(path).expanduser().resolve()
        digest.update(str(source).encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()
