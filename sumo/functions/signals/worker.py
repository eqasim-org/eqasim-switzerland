"""Stream routed demand once; fit Webster plans and SUMO corridor offsets.

Executed by the isolated SUMO Python. Existing phase states, clearance times,
branching programs and pedestrian minimum greens are preserved.
"""
import copy
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET


def stream(path, tags):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as source:
        root = None
        for event, item in ET.iterparse(source, events=('start', 'end')):
            if root is None:
                root = item
            if event == 'end' and item.tag in tags:
                yield item
                item.clear()
                root.clear()


def distribute(budget, minima, weights):
    """Allocate a fixed green budget with lower bounds and deterministic rounding."""
    if sum(minima) > budget + 1e-6:
        raise ValueError('Minimum greens exceed the cycle budget')
    result = list(map(float, minima))
    # Preserve the fitted proportions while respecting each minimum.
    active = list(range(len(result)))
    while active:
        total = sum(weights[i] for i in active)
        if total <= 0:
            total = len(active)
            local = {i: 1 for i in active}
        else:
            local = {i: weights[i] for i in active}
        available = budget - sum(result[i] for i in range(len(result)) if i not in active)
        fixed = [i for i in active if available * local[i] / total < minima[i]]
        if not fixed:
            for i in active:
                result[i] = available * local[i] / total
            break
        active = [i for i in active if i not in fixed]
    rounded = [math.floor(v + 1e-9) for v in result]
    remainder = round(budget) - sum(rounded)
    order = sorted(range(len(result)), key=lambda i: (-(result[i] - rounded[i]), i))
    for i in order[:remainder]:
        rounded[i] += 1
    return rounded



def collect(net, source, periods, coordinator, min_priority):
    """Count turning PCE and signal-pair demand for each representative hour."""
    flows = [defaultdict(lambda: defaultdict(float)) for _ in periods]
    pairs = [defaultdict(int) for _ in periods]
    counts = [0] * len(periods)
    movements = defaultdict(list)
    for tls in net.getTrafficLights():
        for first, last, index in tls.getConnections():
            key = (first.getEdge().getID(), last.getEdge().getID())
            value = (tls.getID(), index)
            if value not in movements[key]:
                movements[key].append(value)
    priorities = {edge.getID(): edge.getPriority() for edge in net.getEdges()}
    vehicle_types = {}
    started = time.monotonic()
    total = 0
    for item in stream(source, {'vType', 'vehicle', 'trip', 'flow', 'person'}):
        if item.tag == 'vType':
            vehicle_types[item.get('id')] = item.get('vClass', 'passenger')
            continue
        if item.tag != 'vehicle':
            raise ValueError('Signal estimation requires explicit routed vehicles, without flows/trips/persons')
        depart = item.get('depart')
        if depart == 'triggered':
            raise ValueError('Triggered vehicles cannot be assigned a signal-estimation period')
        depart = float(depart)
        windows = [i for i, begin in enumerate(periods) if begin <= depart < begin + 3600]
        total += 1
        if total % 100000 == 0:
            print(f'Signals: scanned {total} vehicles; {time.monotonic()-started:.1f}s', flush=True)
        if not windows:
            continue
        route = item.find('route')
        if route is None or not route.get('edges'):
            raise ValueError('Signal estimation requires inline vehicle routes')
        edges = route.get('edges').split()
        kind = vehicle_types.get(item.get('type'), 'passenger')
        pce = {'truck': 3.5, 'trailer': 3.5, 'bus': 3.5, 'coach': 3.5,
               'bicycle': .2, 'motorcycle': .5, 'moped': .5}.get(kind, 1.)
        for i in windows:
            counts[i] += 1
            for first, last in zip(edges, edges[1:]):
                matches = movements.get((first, last), [])
                for tls, index in matches:
                    flows[i][tls][index] += pce / len(matches)
        if coordinator is not None:
            sequence = coordinator.getTLSInRoute(net, edges)
            positions, minor_prefix = {}, [0]
            for position, edge in enumerate(edges):
                positions.setdefault(edge, position)
                minor_prefix.append(minor_prefix[-1] + (priorities[edge] < min_priority))
            for first, last in zip(sequence, sequence[1:]):
                if minor_prefix[positions[last.edgeID] + 1] != minor_prefix[positions[first.edgeID]]:
                    continue
                if net.getEdge(first.edgeID).getTLS() == net.getEdge(last.edgeID).getTLS():
                    continue
                key = (first.edgeID, last.edgeID, last.dist, last.time, first.connection.getTLLinkIndex(), last.connection.getTLLinkIndex())
                for i in windows:
                    pairs[i][key] += 1
    return flows, pairs, counts, total


def fit(tls, original, flows, options, webster):
    """Keep phase order/clearance; estimate bounded cycle and critical green splits."""
    phases = next(iter(tls.getPrograms().values())).getPhases()
    if any(phase.get('next') is not None for phase in original.findall('phase')):
        return None, 'branching program'
    if not flows:
        return None, 'no sampled demand'
    if any(not float(phase.duration).is_integer() for phase in phases):
        return None, 'subsecond phase timings'
    indices_present = sorted(index for _, _, index in tls.getConnections())
    if not phases or indices_present != list(range(len(phases[0].state))):
        return None, 'noncanonical connection indices'
    clean = webster.removeRedundantFlows(tls, {tls.getID(): dict(flows)})
    groups, lanes, _, _, _ = webster.getLaneGroupFlows(tls, clean, phases, 0, {tls.getID(): []}, False)
    if not groups:
        return None, 'no optimizable green groups'
    indices = sorted(groups)
    ratios = [max((flow / len(lane) for flow, lane in zip(groups[i][1:], lanes[i]) if lane), default=0.)
              * options['saturation_headway'] / 3600 for i in indices]
    y = sum(ratios)
    if y <= 0:
        return None, 'no critical flow'
    pedestrian = {index for first, last, index in tls.getConnections()
                  if first.getEdge().getFunction() in {'crossing', 'walkingarea'}
                  or last.getEdge().getFunction() in {'crossing', 'walkingarea'}}
    minima = [max(options['min_green'], phases[i].duration if any(phases[i].state[k] in 'Gg' for k in pedestrian) else 0.)
              for i in indices]
    clearance = sum(phase.duration for i, phase in enumerate(phases) if i not in indices)
    lost = clearance + options['startup_lost_time'] * len(indices)
    cycle = options['max_cycle'] if y >= 1 else (1.5 * lost + 5) / (1 - y)
    cycle = max(options['min_cycle'], min(options['max_cycle'], round(cycle)), clearance + sum(minima))
    if cycle > options['max_cycle'] + 1e-6:
        return None, 'minimum/clearance times exceed maximum cycle'
    durations = [p.duration for p in phases]
    for i, duration in zip(indices, distribute(cycle - clearance, minima, ratios)):
        durations[i] = duration
    return dict(durations=durations, green_indices=indices, minima=minima, ratios=ratios,
                critical_ratio=y, clearance=clearance, cycle=sum(durations)), None


def coordinate(net, fitted, pairs, options, coordinator):
    """Use common component cycles, then prioritize major-road demand offsets."""
    candidates = []
    adjacency = defaultdict(set)
    for key, count in pairs.items():
        first, last, distance, travel_time, origin_index, destination_index = key
        a, b = net.getEdge(first).getTLS().getID(), net.getEdge(last).getTLS().getID()
        if a in fitted and b in fitted:
            candidates.append((key, count, a, b))
            adjacency[a].add(b)
            adjacency[b].add(a)
    visited = set()
    for start in sorted(adjacency):
        if start in visited:
            continue
        pending, component = [start], set()
        while pending:
            item = pending.pop()
            if item in component:
                continue
            component.add(item)
            pending.extend(adjacency[item] - component)
        visited.update(component)
        cycle = max(fitted[item]['cycle'] for item in component)
        for item in component:
            fit_ = fitted[item]
            greens = distribute(cycle - fit_['clearance'], fit_['minima'], fit_['ratios'])
            for index, value in zip(fit_['green_indices'], greens):
                fit_['durations'][index] = value
            fit_['cycle'] = sum(fit_['durations'])
    for identifier, fit_ in fitted.items():
        for phase, duration in zip(next(iter(net.getTLS(identifier).getPrograms().values())).getPhases(), fit_['durations']):
            phase.duration = duration
    weighted = []
    for (first, last, distance, travel_time, origin_index, destination_index), count, a, b in candidates:
        tls, otls = net.getTLS(b), net.getTLS(a)
        def green(light, index):
            elapsed = 0.
            for phase in next(iter(light.getPrograms().values())).getPhases():
                if phase.state[index] in 'Gg':
                    return elapsed
                elapsed += phase.duration
            raise ValueError(f'No green for {light.getID()} connection {index}')
        og, g = green(otls, origin_index), green(tls, destination_index)
        tt = travel_time / options['coordination_speed_factor']
        pair = coordinator.PairData(otls, None, tls, None, tt + og - g, 0., tt,
                                   min(net.getEdge(first).getPriority(), net.getEdge(last).getPriority()), count, og, g)
        weighted.append(pair)
    weighted.sort(key=lambda pair: (-pair.prio, -pair.numVehicles / max(pair.travelTime, .001), pair.otl.getID(), pair.tl.getID()))
    offsets = coordinator.finalizeOffsets(coordinator.computePairOffsets(weighted, False)) if weighted else {}
    return offsets, len(candidates), len(visited)


def main():
    sys.path.insert(0, str(Path(sys.argv[1]) / 'tools'))
    import sumolib
    import tlsCycleAdaptation as webster
    import tlsCoordinator as coordinator
    request = json.loads(Path(sys.argv[2]).read_text())
    started = time.monotonic()
    definitions = {item.get('id'): copy.deepcopy(item) for item in stream(request['network'], {'tlLogic'})}
    base = {key: value for key, value in definitions.items() if value.get('type', 'static') in {'static', 'actuated', 'delay_based'}}
    net = sumolib.net.readNet(request['network'], withPrograms=True, withPedestrianConnections=True)
    lights = [tls for tls in net.getTrafficLights() if tls.getID() in base]
    for tls in lights:
        programs = tls.getPrograms()
        identifier = base[tls.getID()].get('programID')
        program = programs[identifier]
        programs.clear()
        programs[identifier] = program
    flows, pairs, counts, total = collect(net, request['routes'], request['periods'], coordinator if request['coordinate'] else None,
                                         request['corridor_min_priority'])
    original_phases = {tls.getID(): [p.duration for p in next(iter(tls.getPrograms().values())).getPhases()]
                       for tls in lights}
    output, reports = ET.Element('additional'), []
    webster.options = SimpleNamespace(verbose=False)
    for index, begin in enumerate(request['periods']):
        fitted, skipped = {}, {}
        for tls in lights:
            for phase, duration in zip(next(iter(tls.getPrograms().values())).getPhases(), original_phases[tls.getID()]):
                phase.duration = duration
            result, reason = fit(tls, base[tls.getID()], flows[index][tls.getID()], request, webster)
            if result is not None:
                fitted[tls.getID()] = result
            else:
                skipped[tls.getID()] = reason
        offsets, pair_count, coordinated = coordinate(net, fitted, pairs[index], request, coordinator) if request['coordinate'] else ({}, 0, 0)
        program = f'sumo_estimated_{index}'
        for identifier in sorted(base):
            logic = copy.deepcopy(base[identifier])
            logic.set('programID', program)
            if identifier in fitted:
                logic.set('type', 'static')
                for child in list(logic):
                    if child.tag != 'phase':
                        logic.remove(child)
                for phase, duration in zip(logic.findall('phase'), fitted[identifier]['durations']):
                    state = phase.get('state')
                    phase.attrib.clear()
                    phase.set('state', state)
                    phase.set('duration', str(duration))
                logic.set('offset', str(float(offsets.get(identifier, 0.)) % fitted[identifier]['cycle']))
            for param in list(logic.findall("param[@key='GSP']")):
                logic.remove(param)
            ET.SubElement(logic, 'param', key='GSP', value='0')
            output.append(logic)
        reports.append(dict(begin=begin, sample_end=begin+3600, sampled_vehicles=counts[index],
                            estimated=len(fitted), coordinated=coordinated, corridor_pairs=pair_count,
                            skipped=skipped, signals=fitted))
        print(f'Signals period {begin}: estimated {len(fitted)}; coordinated {coordinated}; skipped {len(skipped)}', flush=True)
    estimated_ids = {identifier for period in reports for identifier in period['signals']}
    for logic in list(output):
        if logic.get('id') not in estimated_ids:
            output.remove(logic)
    if estimated_ids:
        schedule = ET.SubElement(output, 'WAUT', id='sumo_estimated_schedule', refTime='0', startProg='sumo_estimated_0')
        for index, begin in enumerate(request['periods'][1:], 1):
            ET.SubElement(schedule, 'wautSwitch', time=str(begin), to=f'sumo_estimated_{index}')
        for identifier in sorted(estimated_ids):
            ET.SubElement(output, 'wautJunction', wautID='sumo_estimated_schedule', junctionID=identifier, procedure='GSP', synchron='true')
    directory = Path(request['directory'])
    target = directory / 'signals.add.xml'
    ET.indent(output)
    ET.ElementTree(output).write(target, encoding='utf-8', xml_declaration=True)
    report = dict(enabled=True, additional=[str(target)], vehicles_scanned=total,
                  excluded_controls={key: value.get('type') for key, value in definitions.items() if key not in base},
                  seconds=time.monotonic()-started, periods=reports,
                  flow_clock='vehicle departure hour; hourly turning PCE from assigned routes')
    (directory / 'signal_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
