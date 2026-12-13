"""Zero-network native visibility probe, not a complete transfer test."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import socket
import sys
import copy
import pytest
from appworld_csem_extension_v1 import production as entry
from sa_csem_pilot.deferred_native import bind_deferred_native


@pytest.mark.skipif(sys.platform != 'linux', reason='requires target WSL')
def test_native_document_observation_visibility(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1'); monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    plan = entry.read(entry.REPO / 'artifacts/m8_appworld_formal50_v2/manifest.json')
    root = Path(plan['appworld_root']); entry.bind_environment(plan, root)
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.runtime_config import build_v11_config
    def denied(*_a, **_k): pytest.fail('network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', denied); monkeypatch.setattr(socket, 'getaddrinfo', denied)
    task = (root / 'data/datasets/dev.txt').read_text().splitlines()[0]
    draft = {**plan, 'methods': ['CSEM Full'], 'task_ids': [task], 'max_react_rounds': 2}
    cfg = build_v11_config(draft, 'CSEM Full', root)
    native = bind_production_factories(root, draft)
    shared = {'prompts': [], 'closed': False}
    @contextmanager
    def world(task_id, experiment):
        try:
            with native.world_factory(task_id, experiment) as instance:
                shared['app'] = next(x for x in instance.task.app_descriptions if x not in {'api_docs', 'supervisor'})
                yield instance
        finally:
            shared['closed'] = True
    def recorded(**kwargs):
        shared['prompts'].append(copy.deepcopy(kwargs['messages']))
        code = ('print(apis.api_docs.show_api_descriptions(app_name=' + repr(shared['app']) + '))'
                if len(shared['prompts']) == 1 else 'print(1)')
        return {'id': 'recorded', 'usage': {'prompt_tokens': 120, 'completion_tokens': 20,
                'prompt_cache_hit_tokens': 0}, 'choices': [{'message': {'content': '```python\n' + code + '\n```'}}]}
    bundle = replace(native, world_factory=world, provider_factory=lambda: recorded,
                     tokenizer_factory=lambda _: lambda _messages: 120)
    bundle = bind_deferred_native(bundle, lambda *_: lambda _payload: {}, lambda *_: lambda _event: None)
    entry.execute(draft, bundle, {'CSEM Full': cfg}, tmp_path/'out', 'fixture', 'isolated', tmp_path/'attempt.json')
    assert shared['closed'] and len(shared['prompts']) == 2
    from sa_csem_pilot.deferred import actor_visible_document
    trigger = actor_visible_document(shared['prompts'][1])
    print('NATIVE_DOC_TRIGGER', bool(trigger), 'app', shared['app'])
    assert trigger and trigger[0] == shared['app']
