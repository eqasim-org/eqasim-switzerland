"""Direct prepared-facility and final-network endpoint tables; no Java preparation."""
from pathlib import Path

import polars as pl

from matsim.readers import read_network
from synthesis.prepared.facility_matching import road_links, assign_freight
from scripts.monitoring import monitored


def configure(context):
    context.stage('synthesis.prepared.facilities')
    context.stage('matsim.scenario.network.final')
    context.stage('mode_choice.routing.eqasim.freight')
    context.config('threads', volatile=True)


@monitored
def execute(context):

    # Read the shared assigned facilities and the single final routing network.

    root = Path(context.path())
    final = context.stage('matsim.scenario.network.final')
    network = read_network(final['network'], context=context)
    links = road_links(network, final.get('terminals'))
    shared = context.stage('synthesis.prepared.facilities').facilities
    facilities = pl.from_pandas(shared[['facility_id', 'link_id', 'x', 'y']]).select(
        pl.col('facility_id', 'link_id').cast(pl.String), pl.col('x', 'y').cast(pl.Float64))

    # Resolve freight/LCV endpoints once, retaining their exported matching keys.

    freight = assign_freight(context.stage('mode_choice.routing.eqasim.freight'), facilities, links,
                             context.config('threads'))
    facilities.write_parquet(root / 'facilities.parquet')
    freight.write_parquet(root / 'freight.parquet')
    links.select('link_id', 'allowed_modes').write_parquet(root / 'links.parquet')

    # Return compact artifacts for requests and downstream itinerary reuse.

    return {'network': final['network'], 'facilities': str(root / 'facilities.parquet'),
            'freight': str(root / 'freight.parquet'), 'links': str(root / 'links.parquet')}


def validate(context):
    import hashlib
    from synthesis.prepared import facility_matching
    return hashlib.sha256(Path(facility_matching.__file__).read_bytes()).hexdigest()
