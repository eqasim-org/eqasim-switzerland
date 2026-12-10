"""Cache station projection and loss scales before any route fitting."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from mode_choice.calibration.routing_calibration.settings import Settings
from scripts.monitoring import monitored


def configure(context):
    context.stage('mode_choice.routing.native.features')
    context.stage('mode_choice.routing.native.network')
    context.stage('analysis.counts.target')
    Settings.configure(context)


@monitored
def execute(context):

    # Align count targets, lanes and static routing attributes once.

    graph = context.stage('mode_choice.routing.native.network')
    links = pl.read_parquet(Path(graph['directory']) / 'links.parquet').select('arc', 'link_id', 'permlanes')
    targets = pl.read_csv(context.stage('analysis.counts.target'), schema_overrides={'linkId': pl.String})
    targets = targets.rename({'linkId': 'link_id', 'count': 'target'})
    if targets['link_id'].n_unique() != targets.height or targets.join(links, on='link_id', how='anti').height:
        raise ValueError('Routing count targets must uniquely identify existing native links')
    if targets.filter(~pl.all_horizontal(pl.col('target', 'weight').is_finite()).fill_null(False)
                      | (pl.col('target') < 0) | (pl.col('weight') < 0)).height:
        raise ValueError('Routing count targets and weights must be finite and nonnegative')
    table = targets.filter(pl.col('weight') > 0).join(links, on='link_id', validate='1:1').sort('arc')
    if (table.is_empty() or table.filter(~pl.all_horizontal(pl.col('target', 'weight', 'permlanes').is_finite())
            | (pl.col('target') < 0) | (pl.col('permlanes') <= 0)).height):
        raise ValueError('Routing calibration requires valid positive-weight targets and lane counts')

    # Store small arrays for per-lane residuals; passage expansion happens in C++.

    remap = np.full(links.height, -1, dtype=np.int32)
    remap[table['arc'].to_numpy()] = np.arange(table.height, dtype=np.int32)
    root = Path(context.path())
    np.savez(root / 'counts.npz', remap=remap, target=table['target'].to_numpy(),
             divisor=24. * table['permlanes'].to_numpy(), weight=table['weight'].to_numpy())
    table.write_parquet(root / 'counts.parquet')
    result = {'counts': str(root / 'counts.npz'), 'counts_table': str(root / 'counts.parquet'),
              **context.stage('mode_choice.routing.native.features')}
    (root / 'inputs.json').write_text(json.dumps(result, indent=2) + '\n')

    # Return static paths; no iteration performs spatial operations or joins.

    return result
