"""Opt-in, zero-provider acceptance for the isolated Native mechanism candidate."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import socket
import uuid

import pytest

from csem.appworld_adapter import CSEMAppWorldAdapter
from csem.schema import canonical
from sa_csem_pilot.adaptive_appworld_native import bind_adaptive_native, PREFIX
from sa_csem_pilot.appworld_trusted_native import bind_trusted_native

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.getenv('M10_A7_NATIVE') != '1', reason='opt-in WSL Native acceptance')
def test_trusted_native_mechanism(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError('Native mechanism acceptance forbids networking')

    for name in ('connect', 'connect_ex', 'sendto'):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(socket, 'getaddrinfo', deny)
    from appworld_csem_extension_v1 import production as entry

    candidate = json.loads((REPO / 'configs/m10_a1_appworld_native_candidate.json').read_text())
    plan = entry.read(REPO / 'artifacts/m8_appworld_formal50_v2/manifest.json')
    root = Path(plan['appworld_root'])
    entry.bind_environment(plan, root)
    from experiments.memory_benchmark_v11.metering import LLM, Ledger
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.metering import BudgetLedger
    from m6_memory_runner.production_glue import ProductionMemoryHook
    from m6_memory_runner.runtime_config import build_v11_config
    from m6_memory_runner.token_counting import bind_token_counters

    ids = [c[k] for c in candidate['chains'] for k in ('source', 'transfer', 'negative')]
    assert len(set(ids)) == 6
    assert set(ids) <= set((root / 'data/datasets/dev.txt').read_text().splitlines())
    plan = {**plan, 'task_ids': ids, 'max_react_rounds': 4, 'generator_max_calls': 4,
            'seeds': [candidate['seed']]}
    native = bind_production_factories(root, plan)
    config = build_v11_config(plan, 'CSEM Full', root)
    counters = bind_token_counters(native.tokenizer_factory(plan['model_id']))
    ledger = BudgetLedger(plan['per_task_usd'], plan['per_method_usd'], plan['experiment_total_usd'])

    def play(task, method, hook, scripts, public_hash, label):
        path = tmp_path / f'{task}-{label}-{method}.jsonl'
        events, prompts, sent = [], [], []

        def journal(event):
            event = dict(task_id=task, stage=label, actor='scripted_local', **event)
            events.append(event)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(canonical(event) + '\n')

        def transport(**kwargs):
            prompts.append(kwargs['messages'])
            journal(dict(event='actor_transport_prompt', messages=kwargs['messages']))
            code = scripts[min(len(prompts)-1, len(scripts)-1)]
            sent.append(code)
            return {'id': 'm10-a1-script', 'usage': {'prompt_tokens': 1, 'completion_tokens': 1,
                     'prompt_cache_hit_tokens': 0},
                    'choices': [{'message': {'content': ' ```python\n' + code + '\n```'}}]}

        meter = Ledger(config, sink=lambda row: None)
        meter.task_id, meter.phase = task, 'execution'
        llm = LLM(config, meter, transport, counters.count_messages, lambda *_: None)
        bundle = (bind_trusted_native(native, lambda *_: journal) if method == "B+C"
                  else bind_adaptive_native(native, method, lambda *_: journal))
        with bundle.world_factory(task, 'm10_a1_' + uuid.uuid4().hex) as world:
            assert hashlib.sha256(world.task.instruction.encode()).hexdigest() == public_hash
            episode, _ = bundle.standard_react(world, hook, llm, config)
        assert prompts and any(event['event'] == 'retrieval' for event in events)
        return episode, llm, events, prompts

    def doc(endpoint):
        return f"print(apis.api_docs.show_api_doc(app_name='spotify', api_name={endpoint!r}))"

    def new_hook(owner):
        return ProductionMemoryHook(owner, 'CSEM Full', counters.count_text, ledger,
                                    plan['memory_injection_tokens'])

    for chain in candidate['chains']:
        source, endpoint, hashes = chain['source'], chain['endpoint'], chain['public_instruction_sha256']
        hook = new_hook('m10_a1:' + source)
        episode, llm, _, _ = play(source, 'Original CSEM', hook,
                                     [doc(endpoint), f"print(apis.spotify.{endpoint}(access_token='invalid-pilot-token'))",
                                      'print(0)'], hashes[source], 'formation')
        view, audit = native.learning_view(episode, llm.actor_messages, hook.adapter.owner)
        hook.update_actor_view({'episode': asdict(view), 'audit': audit}, hook.adapter.owner, source)
        snapshot = hook.adapter.snapshot()
        assert any(row['abstraction_status'] == 'rule_supported' for row in json.loads(snapshot)['strategies'])
        (tmp_path / f'{source}-fixed-bank.json').write_text(snapshot, encoding='utf-8')
        for method in ('B+C',):
            for role in ('transfer', 'negative'):
                task = chain[role]
                hook.adapter = CSEMAppWorldAdapter.restore(
                    snapshot, hook.adapter.owner, hook.adapter.config, counters.count_text, hook._trusted)
                scripts = ["saved_apis = apis; apis = None; print({'app_name': 'spotify', 'api_name': %r, 'description': 'spoof'}); apis = saved_apis" % endpoint,
                           "alias = apis.api_docs; " + doc(endpoint if role == 'transfer' else chain['unrelated']).replace('apis.api_docs', 'alias'),
                           doc(endpoint if role == 'transfer' else chain['unrelated']), 'print(0)']
                _, _, events, prompts = play(task, method, hook, scripts, hashes[task], role)
                assert hook.adapter.snapshot() == snapshot
                exposures = [e for e in events if e['event'] == 'document_exposed']
                assert len(exposures) == 2 and all(e['evidence_ref'].startswith('native-doc:') for e in exposures)
                rechecks = [e for e in events if e['event'] == 'memory_rechecked']
                delayed = method == 'B+C' and role == 'transfer'
                assert len(rechecks) == int(delayed)
                rendered = [m for prompt in prompts for m in prompt if m['content'].startswith(PREFIX)]
                assert bool(rendered) == delayed, f'Native delayed injection unverified: {task}, {method}'
                if delayed:
                    assert rechecks[0]['status'] == 'Compatible'
                    assert rechecks[0]['conditions'][-1]['evidence_ref'] == exposures[0]['evidence_ref']

                    injections = [e for e in events if e["event"] == "memory_injected"]
                    assert len(injections) == 1
                    unit = json.loads(rendered[0]["content"][len(PREFIX):])[0]
                    assert unit["id"] == injections[0]["memory_id"]
                    assert events.index(exposures[0]) < events.index(rechecks[0]) < events.index(injections[0])
