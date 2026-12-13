"""Bridge trusted, already-redacted v11.1 learning views; never raw episodes.

The host supplies the envelope. Hashes detect corruption, not forged host logs.
No assistant output, code, api_calls, termination or scores become evidence.
"""
from dataclasses import dataclass
import ast
import hashlib
import json
import re

from .evidence import ActorView, Source
from .schema import require, digest


@dataclass(frozen=True)
class BridgedTrajectory:
    view: ActorView
    task_source_id: str
    provenance: tuple[dict, ...]
    omitted_steps: tuple[int, ...]
    record_hash: str
    actions: tuple[dict, ...] = ()


def bridge_learning_view(envelope, namespace):
    require(type(namespace) is str and bool(namespace), 'Missing host namespace')
    require(type(envelope) is dict and set(envelope) == {'episode', 'audit'}, 'Invalid learning envelope')
    ep, audit = envelope['episode'], envelope['audit']
    require(type(ep) is dict and type(audit) is dict, 'Invalid learning record')
    require(audit.get('policy') == 'actor-seen-v1'
            and audit.get('captured_returns_forwarded') is False
            and audit.get('host_termination_not_learned') is True
            and audit.get('instruction_actor_seen') is True
            and ep.get('termination') == 'trace_end'
            and ep.get('task_id') == audit.get('task_id'), 'Untrusted learning policy')
    record = {k: ep[k] for k in ('instruction', 'trajectory', 'termination')}
    # This is the original metrics.json_bytes encoding, not CSEM canonical JSON.
    wire = json.dumps(record, ensure_ascii=False, sort_keys=True).encode('utf-8')
    sha = hashlib.sha256(wire).hexdigest()
    require(sha == audit.get('record_sha256'), 'Learning record hash mismatch')
    steps, positions = ep['trajectory'], audit.get('steps')
    require(type(steps) is list and type(positions) is list and len(steps) == len(positions), 'Missing provenance')
    prefix = 'trace_' + digest([namespace, sha])[:24]
    task = Source(prefix + '_task', ep['task_id'], 'public_task', ep['instruction'])
    sources = [task]
    provenance = [dict(source_id=task.id, source_hash=task.digest(), record_sha256=sha,
                       location='episode.instruction', historical_step=0)]
    omitted, actions, previous = [], [], 0
    for index, (step, position) in enumerate(zip(steps, positions)):
        require(type(step) is dict and type(position) is dict, 'Invalid trajectory step')
        number = position.get('step')
        require(type(number) is int and number > previous, 'Invalid source position')
        previous = number
        code = step.get('code', '')
        require(type(code) is str, 'Invalid action text')
        # Keep only safe structural action summaries. Never execute code or retain
        # literals/arguments/answers. A syntactic call is an ATTEMPT, not an effect.
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            tree = None
        endpoints = []
        for node in ast.walk(tree) if tree is not None else ():
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                endpoint = ast.unparse(node.func)
                if re.fullmatch(r'apis\.[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*', endpoint):
                    endpoints.append(endpoint)
        if endpoints:
            actions.append(dict(historical_step=number, endpoints=endpoints,
                location=f'episode.trajectory[{index}].code', action_sha256=hashlib.sha256(code.encode()).hexdigest(),
                status='attempt_only', executed=step.get('executed') is True))
        visible = position.get('observation_actor_seen')
        require(type(visible) is bool, 'Missing visibility attestation')
        if not visible:
            require(step.get('observation') == '[not consumed by Actor; omitted]'
                    and position.get('redacted_visible_observation_sha256') is None, 'Unexpected unconsumed content')
            omitted.append(number)
            continue
        observation = step.get('observation')
        require(type(observation) is str and observation and
                hashlib.sha256(observation.encode()).hexdigest() == position.get('redacted_visible_observation_sha256'),
                'Observation integrity mismatch')
        # Whole source only; no partial truncation masquerading as full evidence.
        if len(observation) > 16384:
            omitted.append(number)
            continue
        source = Source(prefix + '_s' + str(number), ep['task_id'], 'public_observation', observation, number)
        sources.append(source)
        provenance.append(dict(source_id=source.id, source_hash=source.digest(), record_sha256=sha,
                               location=f'episode.trajectory[{index}].observation', historical_step=number))
    return BridgedTrajectory(ActorView(tuple(sources), frozenset(s.id for s in sources)), task.id,
                             tuple(provenance), tuple(omitted), sha, tuple(actions))
