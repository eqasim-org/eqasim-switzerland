
from .utils import filter_daytime_trips


def configure(context):
    context.stage("data.spatial.swiss_border")
    context.config("travel_times_from", default='tomtom')
    assert context.config("travel_times_from").lower() in ["google", "tomtom", "mapbox", "all"], \
        "travel_times_from must be either 'google', 'tomtom', or 'mapbox'"
    
    if context.config("travel_times_from").lower() == "google":
        context.stage("analysis.travel_times.APIs.travel_times_google", alias="travel_times")
    elif context.config("travel_times_from").lower() == "mapbox":
        context.stage("analysis.travel_times.APIs.travel_times_mapbox", alias="travel_times")
    elif context.config("travel_times_from").lower() == "tomtom":
        context.stage("analysis.travel_times.APIs.travel_times_tomtom", alias="travel_times")
    else:
        context.stage("analysis.travel_times.APIs.travel_times_google")
        context.stage("analysis.travel_times.APIs.travel_times_mapbox")
        context.stage("analysis.travel_times.APIs.travel_times_tomtom")

def execute(context):
    travel_times_from = context.config("travel_times_from").lower()
    if travel_times_from == "all":
        df_google = context.stage("analysis.travel_times.APIs.travel_times_google")
        df_mapbox = context.stage("analysis.travel_times.APIs.travel_times_mapbox")
        df_tomtom = context.stage("analysis.travel_times.APIs.travel_times_tomtom")
        df = dict(google=df_google, 
                  mapbox=df_mapbox, 
                  tomtom=df_tomtom)
    else:
        df = {travel_times_from: context.stage("travel_times")}
    
    # Apply the corrected survey selection to cached references too. Generated
    # regional/French trips retain their deliberately different study areas.
    from analysis.travel_times.trips.car_trips import within_inland_switzerland
    import logging
    border = context.stage("data.spatial.swiss_border")
    results = {}
    for source, trips in df.items():
        trips = filter_daytime_trips(trips)
        survey = trips.identifier.astype(str).str.fullmatch(r"\d+(?:\.0)?_\d+(?:\.0)?")
        inland = within_inland_switzerland(trips, border)
        keep = ~survey | inland
        logging.getLogger('synpp').info('Excluded %s cached survey trips outside the inland study area', int((~keep).sum()))
        results[source] = trips.loc[keep].copy().reset_index(drop=True)
    return results


def validate(context):
    from synthesis.prepared.tables import implementation_token
    from . import utils
    from analysis.travel_times.trips import car_trips
    return implementation_token(__file__, utils.__file__, car_trips.__file__)
