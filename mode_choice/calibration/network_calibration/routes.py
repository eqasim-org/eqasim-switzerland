"""Decode exported Java itineraries once, preserving directed repeated passages."""
import json


def route_links(value):
    """Read full link lists; never split MATSim link IDs on punctuation.

    ReusableRoute v1 includes both endpoints in ``links``. Exclude the first
    link to match MATSim LinkEnterEvent counting (departure is a separate event).
    Repeated entries remain repeated; same-link trips produce no link entry.
    """
    if value is None or value in ('', 'null', 'NaN', 'nan'):
        return None
    try:
        itinerary = json.loads(value)
        if itinerary['version'] != 1:
            raise ValueError('Unsupported reusable route version')
        parts = itinerary['parts']
        links = []
        legs = 0
        for part in parts:
            if part.get('kind') != 'leg' or part.get('mode') not in ('car', 'truck'):
                continue
            route = part['route']
            legs += 1
            start, end = str(route['startLink']), str(route['endLink'])
            sequence = route['links']
            if (not isinstance(sequence, list) or not sequence
                    or any(not isinstance(link, (str, int)) for link in sequence)
                    or str(sequence[0]) != start or str(sequence[-1]) != end):
                raise ValueError('Expected a complete link sequence including endpoints')
            links.extend(map(str, sequence[1:]))
        if not legs:
            raise ValueError('No car/truck network leg in exported itinerary')
        return links
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Invalid Java car/truck itinerary for network calibration') from exc
