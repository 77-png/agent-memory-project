"""Zero-provider check of the development-only binding on a native World."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import json
import socket
import sys

import pytest

from appworld_csem_extension_v1 import production as extension
from sa_csem_pilot.native import actor_visible_schemas, bind_native_retrieval


def test_public_schema_requires_explicit_endpoints():
    assert actor_visible_schemas({'spotify': 'music service'}) == {}
    assert actor_visible_schemas({'spotify': {'endpoints': ['search']}}) == {
        'spotify': {'endpoints': ['search']}}


@pytest.mark.skipif(sys.platform != 'linux', reason='target WSL AppWorld required')
def test_original_entry_native_world_with_development_binding(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    plan = extension.read(extension.REPO / 'artifacts/m8_appworld_formal50_v2/manifest.json')
    root = Path(plan['appworld_root'])
    extension.bind_environment(plan, root)
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.runtime_config import build_v11_config

    def deny(*args, **kwargs):
        pytest.fail('network access forbidden')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket, 'getaddrinfo', deny)
    task = (root / 'data/datasets/dev.txt').read_text().splitlines()[0]
    draft = {**plan, 'methods': ['CSEM Full'], 'task_ids': [task], 'max_react_rounds': 1}
    cfg = build_v11_config(draft, 'CSEM Full', root)
    native = bind_production_factories(root, draft)
    seen, prompts, closed = [], [], []

    @contextmanager
    def world(task_id, experiment):
        try:
            with native.world_factory(task_id, experiment) as instance:
                desc = instance.task.app_descriptions
                seen.append({'type': type(desc).__name__, 'structured_schemas': len(actor_visible_schemas(desc)),
                             'entry_types': sorted({type(value).__name__ for value in desc.values()})})
                yield instance
        finally:
            closed.append(task_id)

    def recorded(**kwargs):
        prompts.append(kwargs['messages'])
        return {'id': 'offline-fixture', 'usage': {'prompt_tokens': 120, 'completion_tokens': 20,
                'prompt_cache_hit_tokens': 0}, 'choices': [{'message': {'content': '```python\nprint(1)\n```'}}]}

    factory = lambda _world, _hook, _llm: lambda _payload: {'status': 'Unknown'}
    bundle = bind_native_retrieval(replace(native, world_factory=world,
        provider_factory=lambda: recorded, tokenizer_factory=lambda _: lambda messages: 120), factory)
    out = tmp_path / 'native'
    rows = extension.execute(draft, bundle, {'CSEM Full': cfg}, out, 'fixture', 'isolated', tmp_path / 'attempt.json')
    assert len(rows) == 1 and closed == [task] and prompts
    assert 'Historical memory:' in prompts[0][1]['content']
    print('NATIVE_PUBLIC_DESCRIPTION', json.dumps(seen))
