
import logging
import os

logger = logging.getLogger("synpp")

def configure(context):
    context.config("output_path")
    context.config("output_id")
    context.config("simulation_directory", default = 'simulation_output')

    context.config("travel_times_from", default='tomtom')
    if not context.config("travel_times_from").lower() in ["google", "tomtom", "mapbox"]:
        logger.warning("Invalid value for 'travel_times_from'. Defaulting to 'tomtom'.")
    

    context.stage("analysis.travel_times.APIs.get")


def execute(context):    
    provider = context.config("travel_times_from").lower()
    provider = "tomtom" if provider == "all" else provider
    df = context.stage("analysis.travel_times.APIs.get")[provider].copy()
    
    # make sure we do not use very low distance trips
    df = df[df["euclidean_distance_km"] > 2].reset_index(drop=True)

    # convert to required format
    df["travel_time"] = (df["travel_time_min"] * 60).astype(int)  # convert to seconds
    df["traveled_distance"] = (df["distance_km"] * 1000).astype(int)  # convert to meters
    df = df[["identifier", "origin_x", "origin_y", "destination_x", "destination_y", "departure_time","travel_time","traveled_distance"]]

    # save file
    path_to_output = os.path.join(context.path(), f"calibration_target_travel_times.csv") 
    
    df.to_csv(path_to_output, index=False, sep=",")
    logger.info(f"Saved calibration target travel times to {path_to_output}")
    
    return path_to_output


def validate(context):
    from synthesis.prepared.tables import implementation_token
    from . import utils
    return implementation_token(__file__, utils.__file__)
