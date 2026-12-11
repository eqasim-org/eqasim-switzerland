"""Optionally estimate regional signal timings and coordinate major corridors."""
from scripts.monitoring import monitored
from sumo.functions.signals import tools
from sumo.functions.source import source_digest


def configure(context):
    tools.configure(context)
    if context.config('sumo_estimate_signals'):
        context.stage('sumo.micro_scenario.network')
        context.stage('sumo.micro_scenario.demand')
        context.stage('sumo.runtime.sumo')


@monitored
def execute(context):

    # Preserve the existing programs unless estimation is explicitly enabled.

    tools.settings(context)
    if not context.config('sumo_estimate_signals'):
        return {'enabled': False, 'additional': []}

    # Estimate from immutable, fully routed regional demand and its exact network.

    network = context.stage('sumo.micro_scenario.network')['network']
    routes = context.stage('sumo.micro_scenario.demand')['routes']
    return tools.estimate(context, network, routes)


def validate(context):
    return [source_digest('sumo.functions.signals.' + name) for name in ('tools', 'worker')]
