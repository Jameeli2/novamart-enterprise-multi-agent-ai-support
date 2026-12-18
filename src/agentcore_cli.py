"""AgentCore CLI integration for the NovaMart educational runtime.
Requires @aws/agentcore CLI and a configured agentcore/agentcore.json.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
sys.path.insert(0, str(ROOT))
import config
CONFIG = ROOT / 'agentcore' / 'agentcore.json'
STATE = ROOT / 'agentcore' / '.cli' / 'deployed-state.json'
BUILD = ROOT / 'build' / 'runtime'
FILES = ['agent_orchestrator.py', 'agent_utils.py', 'agent_observability.py', 'bedrock_kb_retrieval.py', 'agentcore_cli.py']


def stage_runtime_code():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    for filename in FILES:
        shutil.copy2(SRC / filename, BUILD / filename)
    shutil.copy2(ROOT / 'config.py', BUILD / 'config.py')
    (BUILD / '.agentcore-runtime').write_text('agentcore runtime package\n')
    (BUILD / 'pyproject.toml').write_text('''[project]
name = "novamart-runtime"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["strands-agents>=1.0", "bedrock-agentcore>=0.1", "boto3>=1.42", "python-dotenv>=1.0"]
''')
    return str(BUILD)


def configure_runtime(env_vars=None, network_mode=None, protocol=None, execution_role_arn=None):
    spec = json.loads(CONFIG.read_text())
    name = getattr(config, 'AGENTCORE_AGENT_NAME', 'novamart-runtime')
    rt = next((r for r in spec.setdefault('runtimes', []) if r.get('name') == name), None)
    if rt is None:
        rt = {'name': name}
        spec['runtimes'].append(rt)
    rt.update(build='CodeZip', entrypoint='agent_orchestrator.py', codeLocation='build/runtime/',
              runtimeVersion='PYTHON_3_12', instrumentation={'enableOtel': False})
    if network_mode: rt['networkMode'] = network_mode
    if protocol: rt['protocol'] = protocol
    if execution_role_arn: rt['executionRoleArn'] = execution_role_arn
    merged = {e['name']: e['value'] for e in rt.get('envVars', [])}
    merged.update({k: str(v) for k,v in (env_vars or {}).items() if v not in ('', None)})
    rt['envVars'] = [{'name': k, 'value': v} for k,v in merged.items()]
    CONFIG.write_text(json.dumps(spec, indent=2) + '\n')
    return rt


def runtime_env_vars():
    spec = json.loads(CONFIG.read_text())
    name = getattr(config, 'AGENTCORE_AGENT_NAME', 'novamart-runtime')
    rt = next((r for r in spec.get('runtimes', []) if r.get('name') == name), {})
    return {e['name']: e['value'] for e in rt.get('envVars', [])}


def deploy():
    if not BUILD.exists(): stage_runtime_code()
    executable = shutil.which('agentcore')
    if not executable: raise RuntimeError('Install @aws/agentcore CLI before deployment')
    env = dict(os.environ, AWS_REGION=config.AWS_REGION, AWS_DEFAULT_REGION=config.AWS_REGION)
    subprocess.run([executable, 'deploy', '-y'], cwd=ROOT, env=env, check=True)


def deployed_runtime_arn():
    if STATE.exists():
        data = json.loads(STATE.read_text())
        name = getattr(config, 'AGENTCORE_AGENT_NAME', 'novamart-runtime')
        for target in data.get('targets', {}).values():
            rt = ((target.get('resources') or {}).get('runtimes') or {}).get(name)
            if rt and rt.get('runtimeArn'): return rt['runtimeArn']
    return ''
