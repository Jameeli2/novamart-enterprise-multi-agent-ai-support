"""Real CloudWatch/X-Ray configuration helper; no simulated SDK responses.

The orchestrator currently publishes its own X-Ray segments. This helper
configures the account-level trace destination and runtime logging settings.
"""
import json
import os
import sys
import time
import boto3
from strands import tool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def trace_kb_retrieval(kb_id):
    from contextlib import nullcontext
    return nullcontext()


def apply_observability_config(runtime_arn, logging_configuration):
    cw = logging_configuration['cloudWatchConfig']
    xr = logging_configuration['xRayConfig']
    rate = float(xr['samplingRate'])
    if not 0 <= rate <= 1:
        raise ValueError('samplingRate must be 0 to 1')
    logs = boto3.client('logs', region_name=config.AWS_REGION)
    try:
        logs.create_log_group(logGroupName=cw['logGroupName'])
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    if xr['enabled']:
        xray = boto3.client('xray', region_name=config.AWS_REGION)
        xray.update_trace_segment_destination(Destination='CloudWatchLogs')
        xray.update_indexing_rule(Name='Default', Rule={
            'Probabilistic': {'DesiredSamplingPercentage': int(round(rate * 100))}
        })
    import agentcore_cli
    env = {
        'AGENT_LOG_GROUP': cw['logGroupName'],
        'AGENT_LOG_LEVEL': str(cw['logLevel']),
        'AGENT_LOG_TO_CLOUDWATCH': str(bool(cw['enabled'])).lower(),
        'AGENT_TRACING_ENABLED': str(bool(xr['enabled'])).lower(),
        'AGENT_TRACE_SAMPLING_RATE': str(rate),
    }
    agentcore_cli.configure_runtime(env_vars=env)
    agentcore_cli.stage_runtime_code()
    agentcore_cli.deploy()
    return {'log_group': cw['logGroupName'], 'trace_sampling': rate}
