import numpy as np
from dmc.parameters import Parameters


def get_parking_search_min(df, context):
    p = Parameters.from_static_context(context)
    urbancore_search_min = p["parking.urbancoreParkingSearchDuration_min"]
    urban_search_min = p["parking.urbanParkingSearchDuration_min"]
    suburban_search_min = p["parking.suburbanParkingSearchDuration_min"]
    
    parking_searching_duration_min = np.zeros_like(df["destination_municipality"], dtype=float)

    parking_searching_duration_min[df["destination_municipality"] == "urbancore"] += urbancore_search_min
    parking_searching_duration_min[df["destination_municipality"] == "urban"] += urban_search_min
    parking_searching_duration_min[df["destination_municipality"] == "suburban"] += suburban_search_min

    ### don't search for parking when going home or work
    parking_searching_duration_min[df["destination_home"]|df["destination_work"]] = 0.0
    
    return parking_searching_duration_min