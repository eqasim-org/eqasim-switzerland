"""Generate the shared MATSim config and adapt local routing/simulation copies."""
from pathlib import Path
import hashlib

import matsim.runtime.eqasim as eqasim
from matsim.config import tools


def configure(context):
    context.stage("dmc.static_parameters")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.eqasim")
    context.stage("calibration.car_routing_vot.optimal_value")
    context.stage("calibration.walking_speed.model")

    context.config("input_downsampling")
    context.config("output_prefix", "switzerland_")
    context.config("random_seed")
    context.config("threads", volatile=True)
    context.config("use_freight", True)
    context.config("use_airports", default=True)
    context.config("route_bike", True)
    context.config("useScheduleBasedTransport", False)


def execute(context):
    path = str(Path(context.path()) / f"{context.config('output_prefix')}config.xml")
    eqasim.run(context, "org.eqasim.core.scenario.config.RunGenerateConfig", [
                "--output-path", path,
                "--prefix", context.config("output_prefix"),
                "--sample-size", context.config("input_downsampling"),
                "--random-seed", context.config("random_seed"),
                "--threads", context.config("threads"),
                "--eqasim-configurator", "org.eqasim.switzerland.ch_cmdp.SwitzerlandConfigurator",
                ])

    eqasim.run(context, "org.eqasim.switzerland.ch_cmdp.scenario.RunAdaptConfig", [
                "--input-path", path, "--output-path", path,
                "--downsamplingRate", context.config("input_downsampling"),
                "--replanningRate", "0.05",
                "--hasFreight", tools.java_boolean(context.config("use_freight")),
                "--prefix", context.config("output_prefix"),
                "--carCostModel", context.stage("dmc.static_parameters").car_cost_model.lower(),
                "--routingDistanceUtility", context.stage("calibration.car_routing_vot.optimal_value"),
                "--routeBikeInNetwork", tools.java_boolean(context.config("route_bike")),
                ]
                + args_walking_speed_parameters(context)
                 )

    # Declare the CRS used by network coordinates and calibration geometries.

    tools.change_params(path, {"global.coordinateSystem": "EPSG:2056"}, create=True)

    if not tools.parse_boolean(context.config("useScheduleBasedTransport")):
        tools.add_SBBPT_module(path)
    tools.add_pt_pricing_module(path)
    tools.change_params(path, {"eqasim.useScheduleBasedTransport": tools.parse_boolean(
        context.config("useScheduleBasedTransport"))}, create=True)
    if context.config("use_airports"):
        tools.add_airport_population(path)
    return path


def args_walking_speed_parameters(context):
    walking_params = context.stage("calibration.walking_speed.model")
    return [
        "--walk-model", "mobis",
        "--walk-v0_m_s", str(walking_params["v0_m_s"]),
        "--walk-k", str(walking_params["k"]),
        "--walk-uphill_penalty", str(walking_params["uphill_penalty"]),
        "--walk-flat_grade", str(walking_params["flat_grade"]),
        "--walk-detour_factor", str(walking_params["detour_factor"])
    ]


def adapt_for_routing(context, config_path, *, local=False):
    """Set local pricing files and PT parameters before routing any trips."""
    tools.add_pt_pricing_module(config_path, context.path(), local=local)
    if local:
        tools.change_params(config_path, tools.mode_choice_parameter_paths(context, local=True), create=True)
    tools.adjust_pt_routing_parameters(
        config_path, context.stage("calibration.pt_routing.pt_routing_parameters"))


def adapt_for_simulation(context, config_path, *, local=False):
    """Finish a prepared scenario's config; run only needs to launch Java."""
    adapt_for_routing(context, config_path, local=local)
    tools.change_params(config_path, tools.simulation_parameters(context, local=local), create=True)

    return str(Path(config_path).resolve())


def validate(context):
    """Regenerate configs when shared XML editing and airport rules change."""
    return hashlib.sha256(Path(tools.__file__).read_bytes()).hexdigest()
