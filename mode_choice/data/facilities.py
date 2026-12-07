"""Expose the shared facility endpoints and allowed network modes to routers."""
from pathlib import Path

import polars as pl
from matsim.readers import read_network
from synthesis.prepared.facility_matching import road_links
from scripts.monitoring import monitored


def configure(context):
    context.stage('synthesis.prepared.facilities')
    context.stage('matsim.scenario.network.final')


@monitored
def execute(context):

    # Export the already assigned facilities without choosing new endpoints.

    root = Path(context.path())
    final = context.stage('matsim.scenario.network.final')
    shared = context.stage('synthesis.prepared.facilities').facilities
    facilities = pl.from_pandas(shared[['facility_id', 'link_id', 'x', 'y']]).select(
        pl.col('facility_id', 'link_id').cast(pl.String), pl.col('x', 'y').cast(pl.Float64))
    facilities.write_parquet(root / 'facilities.parquet')

    # Retain allowed modes so incompatible alternatives never resnap facilities.

    network = read_network(final['network'], context=context)
    road_links(network).select('link_id', 'allowed_modes').write_parquet(root / 'links.parquet')
    return {'network': final['network'], 'facilities': str(root / 'facilities.parquet'),
            'links': str(root / 'links.parquet')}


def validate(context):
    import hashlib
    from synthesis.prepared import facility_matching
    return hashlib.sha256(Path(facility_matching.__file__).read_bytes()).hexdigest()
