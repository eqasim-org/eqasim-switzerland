"""Comparable PT journey tables for the DIB regional routing diagnostics."""
import hashlib
import json
import logging
from pathlib import Path

from lxml import etree
import numpy as np
import pandas as pd
import shapely
from xopen import xopen

from matsim.config.tools import find_simulation_output, resolve_output_file

LOGGER = logging.getLogger(__name__)
BOARDING_COLUMNS = ['bus', 'tram_metro', 'rail', 'other_pt']
SURVEY_MODES = {9: 'rail', 10: 'bus', 11: 'bus', 12: 'tram_metro',
                16: 'other_pt', 17: 'other_pt', 18: 'other_pt'}
SIMULATION_MODES = {'bus': 'bus', 'trolleybus': 'bus', 'tram': 'tram_metro',
                    'metro': 'tram_metro', 'subway': 'tram_metro',
                    'rail': 'rail', 'train': 'rail'}


def configure(context):
    context.config('data_path')
    context.config('output_path')
    context.config('output_id')
    context.config('output_prefix', default='switzerland_')
    context.config('simulation_directory', default='simulation_output')
    context.config('specific_day_scenario', default='workday')
    context.config('analysis.pt.dib_simulation_path', default=None)
    context.stage('data.microcensus.trips')
    context.stage('data.microcensus.persons')
    context.stage('data.spatial.swiss_border')


def execute(context):

    # Use the processed survey journeys, retaining their person weights and day type.

    survey, survey_audit = prepare_survey(
        context.stage('data.microcensus.trips')[0],
        context.stage('data.microcensus.persons'),
        Path(context.config('data_path')) / 'microcensus/etappen.csv',
        context.config('specific_day_scenario'),
    )

    # Read one consistent MATSim trip/leg export, with Swiss residence and age 6+.

    files = simulation_files(context)
    border = context.stage('data.spatial.swiss_border').to_crs(2056).geometry.union_all()
    simulation, simulation_audit = prepare_simulation(files, border)

    # Cache the shared tables once so both regional stages reuse the same inputs.

    folder = Path(context.path())
    survey.to_parquet(folder / 'microcensus_journeys.parquet', index=False)
    simulation.to_parquet(folder / 'matsim_journeys.parquet', index=False)
    metadata = dict(
        survey=survey_audit, simulation=simulation_audit,
        input_files={key: str(value) for key, value in files.items()},
        survey_year=2015, cohort='Swiss residents aged 6+, main-mode PT, positive OD distance',
        transfer_definition='Number of PT vehicle boardings minus one; walking is not a boarding',
        mode_definition='Survey 9=rail, 10/11=bus, 12=tram; simulation metro/subway grouped with tram',
        caveat='Survey 2015 and scenario services/demand can differ. Modal coding of metro is not separately identifiable in MZ.',
    )
    (folder / 'input_audit.json').write_text(json.dumps(metadata, indent=2))
    return dict(survey=str(folder / 'microcensus_journeys.parquet'),
                simulation=str(folder / 'matsim_journeys.parquet'), metadata=metadata)


def simulation_files(context):
    override = context.config('analysis.pt.dib_simulation_path')
    folder = Path(override) if override else (
        Path(context.config('output_path')) / context.config('output_id') / context.config('simulation_directory'))
    trips = Path(find_simulation_output(folder, 'output_trips.csv'))
    # Never combine trips from one iteration with legs from another iteration.
    legs_name = trips.name.replace('.trips.csv', '.legs.csv').replace('output_trips.csv', 'output_legs.csv')
    legs = Path(resolve_output_file(trips.with_name(legs_name)))
    schedule = Path(resolve_output_file(folder / 'output_transitSchedule.xml'))
    persons = Path(resolve_output_file(folder / 'output_persons.csv', required=False))
    if not persons.is_file():
        persons = Path(resolve_output_file(folder.parent / (context.config('output_prefix') + 'population.xml')))
    return dict(trips=trips, legs=legs, schedule=schedule, persons=persons)


def seconds(values):
    """MATSim hours may exceed 24; keep the service-day clock intact."""
    return pd.to_timedelta(values.astype(str), errors='coerce').dt.total_seconds()


def prepare_survey(trips, persons, stages_path, day):
    people = persons.loc[persons.age.ge(6)].copy()
    if day == 'workday':
        people = people.loc[people.workday]
    elif day == 'weekend':
        people = people.loc[people.weekend]
    else:
        people = people.loc[people.day.eq(day)]
    selected = trips.loc[trips.mode_detailed.eq('pt') & trips['mode'].eq('pt')].copy()
    selected = selected.merge(people[['person_id', 'person_weight']], on='person_id', validate='many_to_one')
    selected['weight'] = selected.person_weight
    selected['distance_km'] = np.hypot(selected.destination_x - selected.origin_x,
                                       selected.destination_y - selected.origin_y) / 1000
    valid = (np.isfinite(selected[['distance_km', 'departure_time', 'arrival_time', 'weight']]).all(axis=1)
             & selected.distance_km.gt(.001) & selected.weight.gt(0)
             & selected.arrival_time.ge(selected.departure_time))
    audit = dict(selected_pt_trips=len(selected), invalid_distance_time_or_weight=int((~valid).sum()))
    selected = selected.loc[valid].reset_index(drop=True)
    selected['journey_key'] = np.arange(len(selected))

    # Cleaning splits loops and renumbers trips. Align the original stages by
    # person and time instead of joining the incompatible raw/processed trip IDs.
    stages = pd.read_csv(stages_path, encoding='latin1', usecols=['HHNR', 'ETNR', 'f51300', 'f51100', 'f51400'])
    stages = stages.loc[stages.HHNR.isin(selected.person_id)].copy()
    stages['mode_group'] = stages.f51300.map(SURVEY_MODES)
    stages = stages.loc[stages.mode_group.notna()].copy()
    stages['stage_start'] = pd.to_numeric(stages.f51100, errors='coerce') * 60
    stages['stage_end'] = pd.to_numeric(stages.f51400, errors='coerce') * 60
    stages = stages.loc[np.isfinite(stages[['stage_start', 'stage_end']]).all(axis=1)
                        & stages.stage_end.ge(stages.stage_start)]
    stages['midpoint'] = (stages.stage_start + stages.stage_end) / 2
    stages = stages.rename(columns={'HHNR': 'person_id'})
    matched = align_survey_stages(selected, stages)
    counts = pd.crosstab(matched.journey_key, matched.mode_group).reindex(columns=BOARDING_COLUMNS, fill_value=0)
    selected = selected.join(counts, on='journey_key')
    selected[BOARDING_COLUMNS] = selected[BOARDING_COLUMNS].fillna(0).astype(int)
    audit['stages_not_aligned_to_selected_pt_journeys'] = len(stages) - len(matched)
    audit['pt_trips_without_aligned_vehicle_stage'] = int(selected[BOARDING_COLUMNS].sum(axis=1).eq(0).sum())
    selected = selected.loc[selected[BOARDING_COLUMNS].sum(axis=1).gt(0)].copy()
    selected['travel_time_min'] = (selected.arrival_time - selected.departure_time) / 60
    selected['source'] = 'Microcensus'
    return finish_journeys(selected), audit


def align_survey_stages(trips, stages):
    """Assign each boarding once, requiring containment in a cleaned journey."""
    windows = trips[['person_id', 'journey_key', 'departure_time', 'arrival_time']].copy()
    windows['departure_time'] = windows.departure_time.astype(float)
    matched = pd.merge_asof(stages.sort_values('midpoint'), windows.sort_values('departure_time'),
                            left_on='midpoint', right_on='departure_time', by='person_id', direction='backward')
    # Both survey tables are rounded to minutes. A one-minute tolerance permits
    # that rounding, but not a vehicle segment crossing two cleaned activities.
    valid = (matched.journey_key.notna() & matched.stage_start.ge(matched.departure_time - 60)
             & matched.stage_end.le(matched.arrival_time + 60))
    return matched.loc[valid].copy()


def schedule_modes(path):
    modes = {}
    with xopen(path, 'rb') as stream:
        for _, line in etree.iterparse(stream, events=('end',), tag='transitLine'):
            for route in line.findall('transitRoute'):
                modes[(line.get('id'), route.get('id'))] = route.findtext('transportMode', '').lower()
            line.clear()
            while line.getprevious() is not None:
                del line.getparent()[0]
    return modes


def resident_ids(path, candidates, border):
    """Residence, not nationality: exclude external/background demand and ages <6."""
    if '.csv' in path.name:
        persons = pd.read_csv(path, sep=';', dtype={'person': str}, low_memory=False)
        x, y = persons.home_coordinate_x, persons.home_coordinate_y
        resident = shapely.intersects_xy(border, x.to_numpy(), y.to_numpy())
        excluded = persons.get('subpopulation', pd.Series('', index=persons.index)).isin(['freight', 'crossborder', 'airport'])
        return set(persons.loc[resident & ~excluded & pd.to_numeric(persons.age, errors='coerce').ge(6), 'person'])
    ids = set()
    with xopen(path, 'rb', threads=1) as stream:
        for i, (_, person) in enumerate(etree.iterparse(stream, events=('end',), tag='person')):
            if person.get('id') in candidates:
                attrs = {a.get('name'): a.text for a in person.findall('attributes/attribute')}
                x = float(attrs.get('home_coordinate_x', 'nan'))
                y = float(attrs.get('home_coordinate_y', 'nan'))
                excluded = attrs.get('subpopulation') in ['freight', 'crossborder', 'airport']
                if not excluded and float(attrs.get('age', 'nan')) >= 6 and shapely.intersects_xy(border, x, y):
                    ids.add(person.get('id'))
            person.clear()
            while person.getprevious() is not None:
                del person.getparent()[0]
            if (i + 1) % 100_000 == 0:
                LOGGER.info('Read residence attributes for %s simulation persons', f'{i + 1:,}')
    return ids


def prepare_simulation(files, border):
    columns = ['person', 'trip_id', 'main_mode', 'start_x', 'start_y', 'end_x', 'end_y', 'dep_time', 'trav_time']
    pieces = []
    for chunk in pd.read_csv(files['trips'], sep=';', dtype={'person': str, 'trip_id': str}, usecols=columns, chunksize=250_000):
        pieces.append(chunk.loc[chunk.main_mode.eq('pt')])
    trips = pd.concat(pieces, ignore_index=True)
    audit = dict(main_mode_pt_trips=len(trips))
    eligible = resident_ids(files['persons'], set(trips.person), border)
    audit['outside_resident_age_cohort'] = int((~trips.person.isin(eligible)).sum())
    trips = trips.loc[trips.person.isin(eligible)].copy()
    trips = trips.rename(columns={'person': 'person_id', 'start_x': 'origin_x', 'start_y': 'origin_y',
                                  'end_x': 'destination_x', 'end_y': 'destination_y'})
    trips['distance_km'] = np.hypot(trips.destination_x - trips.origin_x, trips.destination_y - trips.origin_y) / 1000
    trips['travel_time_min'] = seconds(trips.trav_time) / 60
    trips['departure_time'] = seconds(trips.dep_time)
    valid = (np.isfinite(trips[['distance_km', 'travel_time_min', 'departure_time']]).all(axis=1)
             & trips.distance_km.gt(.001) & trips.travel_time_min.ge(0))
    audit['invalid_distance_or_time'] = int((~valid).sum())
    trips = trips.loc[valid].copy()
    if trips.duplicated(['person_id', 'trip_id']).any():
        raise ValueError('MATSim journey identifiers must be unique within persons')
    keys = pd.MultiIndex.from_frame(trips[['person_id', 'trip_id']])
    modes = schedule_modes(files['schedule'])
    pieces = []
    unknown = set()
    for chunk in pd.read_csv(files['legs'], sep=';', dtype=str, usecols=['person', 'trip_id', 'mode', 'transit_line', 'transit_route'], chunksize=300_000):
        chunk = chunk.rename(columns={'person': 'person_id'})
        chunk = chunk.loc[pd.MultiIndex.from_frame(chunk[['person_id', 'trip_id']]).isin(keys)]
        vehicle = chunk.transit_line.notna() & chunk.transit_route.notna()
        rows = chunk.loc[vehicle].copy()
        names = [modes.get(key, 'unknown') for key in zip(rows.transit_line, rows.transit_route)]
        unknown.update(set(names) - set(SIMULATION_MODES))
        rows['mode_group'] = [SIMULATION_MODES.get(name, 'other_pt') for name in names]
        pieces.append(rows.groupby(['person_id', 'trip_id', 'mode_group']).size().rename('count').reset_index())
    counts = pd.concat(pieces, ignore_index=True)
    counts = counts.groupby(['person_id', 'trip_id', 'mode_group'])['count'].sum().unstack(fill_value=0)
    counts = counts.reindex(columns=BOARDING_COLUMNS, fill_value=0)
    trips = trips.join(counts, on=['person_id', 'trip_id'])
    trips[BOARDING_COLUMNS] = trips[BOARDING_COLUMNS].fillna(0).astype(int)
    audit['pt_trips_without_vehicle_boarding'] = int(trips[BOARDING_COLUMNS].sum(axis=1).eq(0).sum())
    audit['other_or_unresolved_schedule_modes'] = sorted(unknown)
    trips = trips.loc[trips[BOARDING_COLUMNS].sum(axis=1).gt(0)].copy()
    trips['weight'] = 1.
    trips['source'] = 'MATSim'
    return finish_journeys(trips), audit


def finish_journeys(trips):
    trips = trips.copy()
    trips['boardings'] = trips[BOARDING_COLUMNS].sum(axis=1)
    trips['transfers'] = trips.boardings - 1
    trips['person_id'] = trips.person_id.astype(str)
    trips['trip_id'] = trips.trip_id.astype(str)
    return trips[['source', 'person_id', 'trip_id', 'weight', 'origin_x', 'origin_y', 'destination_x',
                  'destination_y', 'departure_time', 'distance_km', 'travel_time_min',
                  'boardings', 'transfers', *BOARDING_COLUMNS]].reset_index(drop=True)


def file_fingerprint(paths):
    digest = hashlib.sha256()
    for path in sorted(set(map(Path, paths))):
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}'.encode())
    return digest.hexdigest()


def validate(context):
    paths = [Path(__file__), Path(__file__).parents[2] / 'matsim/config/tools.py',
             Path(context.config('data_path')) / 'microcensus/etappen.csv', *simulation_files(context).values()]
    # Helper source changes must invalidate tables even when file timestamps persist.
    return hashlib.sha256(Path(__file__).read_bytes() + file_fingerprint(paths).encode()).hexdigest()
