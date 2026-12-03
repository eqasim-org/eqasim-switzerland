"""Extract immediate MATSim turn bans once; retain physical arc identities."""
from array import array
from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np

from matsim.scenario.network.utils.connectivity import turn_restrictions

logger = logging.getLogger(__name__)
MODE_MASKS = {'car': 1, 'truck': 2}


def write_restrictions(links, attributes, directory):
    """Write compact forbidden pairs; longer sequences are never truncated.

    C++ merges duplicate mode masks and builds the transition topology. Unknown
    or mode-unavailable links are discarded as in MATSim's network filtering.
    A malformed or disconnected immediate restriction is an input error.
    """
    directory = Path(directory)
    if (not np.array_equal(links['arc'].to_numpy(), np.arange(links.height))
            or links['link_id'].n_unique() != links.height):
        raise ValueError('Turn restrictions require unique links in exact native arc order')
    index = {name: i for i, name in enumerate(links['link_id'])}
    tails, heads, allowed = (links[name].to_numpy() for name in ('tail', 'head', 'allowed'))
    sources, destinations, masks = array('I'), array('I'), array('B')
    counts = Counter()
    selected = (attributes.loc[attributes['name'].eq('disallowedNextLinks'), ['link_id', 'value']]
                if not attributes.empty else [])
    rows = selected.itertuples(index=False, name=None) if len(selected) else ()
    for name, value in rows:
        if str(name) not in index:
            continue
        origin = index[str(name)]
        restrictions = turn_restrictions({'disallowedNextLinks': value})
        if not isinstance(restrictions, dict):
            raise ValueError(f'Invalid disallowedNextLinks on native link {name}')
        for mode, mask in MODE_MASKS.items():
            for sequence in restrictions.get(mode, []):
                if not isinstance(sequence, list) or not sequence or any(not isinstance(x, str) for x in sequence):
                    raise ValueError(f'Invalid turn restriction sequence on native link {name}')
                if len(sequence) != 1:
                    counts[mode + '_long_sequences_ignored'] += 1
                    continue
                target = index.get(sequence[0])
                if target is None or not (allowed[origin] & allowed[target] & mask):
                    counts[mode + '_unavailable_pairs_ignored'] += 1
                    continue
                if heads[origin] != tails[target]:
                    raise ValueError(f'Nonadjacent immediate turn restriction: {name} -> {sequence[0]}')
                sources.append(origin); destinations.append(target); masks.append(mask)
                counts[mode + '_immediate_records'] += 1
    for data, name, dtype in ((sources, 'from', '<u4'), (destinations, 'to', '<u4'), (masks, 'mask', 'u1')):
        np.asarray(data, dtype=dtype).tofile(directory / f'turn_{name}.bin')
    result = {'schema_version': 1, 'enabled': True, 'semantics': 'immediate next-link bans only', **counts}
    (directory / 'turn_restrictions.json').write_text(json.dumps(result, indent=2) + '\n')
    logger.info('Prepared immediate turn restrictions: %s', dict(counts))
    return result
