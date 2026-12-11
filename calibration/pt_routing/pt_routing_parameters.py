
def configure(context):
    context.config("calibrate_pt_routing_params", default = False)
    context.config("pt_routing_calibration_method", "legacy")

    if context.config("calibrate_pt_routing_params"):
        method = context.config("pt_routing_calibration_method")
        if method not in ("legacy", "dib"):
            raise ValueError("pt_routing_calibration_method must be legacy or dib")
        context.stage("calibration.pt_routing_dib.parameters" if method == "dib" else "calibration.pt_routing.calibrate_parameters")


def execute(context):

    # Use the fixed routing preferences unless parameter calibration is requested.

    if not context.config("calibrate_pt_routing_params"):
        params = {"travelTimeRail_u_h": -1.0,
                  "travelTimeBus_u_h": -2.020,
                  "travelTimeTram_u_h": -1.435,
                  "travelTimeSubway_u_h": -1.435,
                  "travelTimeOther_u_h": -0.300,
                  "waitTime_u_h": -1.867,
                  "walkTime_u_h": -2.941,
                  "perTransfer_u": 0.0,
                  "raptorPenalties:transfer_intermodal": 0.240,
                  "raptorPenalties:transfer_rail": 0.329,
                  "raptorPenalties:transfer_other": 0.114}


    else:
        method = context.config("pt_routing_calibration_method")
        params = context.stage("calibration.pt_routing_dib.parameters" if method == "dib" else "calibration.pt_routing.calibrate_parameters")

    # Return the same parameter schema for routing and simulation config consumers.

    return params
