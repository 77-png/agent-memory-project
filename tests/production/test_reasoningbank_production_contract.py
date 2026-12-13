import inspect
import json
from pathlib import Path

import pytest

from baselines.reasoningbank.adapter import RBConfig, ReasoningBankAdapter
from baselines.reasoningbank.mocks import FixedExtractor, FixedJudge
from m6_memory_runner.factories import bind_production_factories
from m6_memory_runner.reasoningbank_glue import ReasoningBankProductionHook
from m6_memory_runner.token_counting import bind_token_counters


class FixedVector:
    model_id="mock-no-network-v1"
    def embed(self,text,task_type): return (1.0,.5,.25)


def _envelope():
    # The bridge contract is covered extensively elsewhere. This test focuses
    # on the production hook signature and exact LiteLLM counter binding.
    import hashlib
    instruction="Create a playlist using public tool results"
    observation="Public API returned an empty playlist"
    record={"instruction":instruction,"trajectory":[{"code":"apis.spotify.create_playlist(name='x')",
        "observation":observation,"executed":True}],"termination":"trace_end"}
    wire=json.dumps(record,ensure_ascii=False,sort_keys=True).encode()
    return {"episode":{"task_id":"fixture-task",**record},"audit":{"policy":"actor-seen-v1",
        "captured_returns_forwarded":False,"host_termination_not_learned":True,
        "instruction_actor_seen":True,"task_id":"fixture-task","record_sha256":hashlib.sha256(wire).hexdigest(),
        "steps":[{"step":1,"observation_actor_seen":True,
                  "redacted_visible_observation_sha256":hashlib.sha256(observation.encode()).hexdigest()}]}}


def test_reasoningbank_hook_signature_matches_standard_react():
    assert list(inspect.signature(ReasoningBankProductionHook.retrieve_audited).parameters)==["self","instruction","clip"]


@pytest.mark.skipif(not Path('/home/angel/projects/ace-baseline/ace-appworld').exists(),reason="WSL production root only")
def test_real_litellm_counter_binding_through_retrieval_and_formation_without_network():
    root=Path('/home/angel/projects/ace-baseline/ace-appworld')
    manifest=json.loads(Path('configs/m6_experiment_manifest_v12_pre_authorization.json').read_text())
    bundle=bind_production_factories(root,manifest)
    counters=bind_token_counters(bundle.tokenizer_factory(manifest['model_id']))
    adapter=ReasoningBankAdapter("rb-contract",FixedJudge(),FixedExtractor(),FixedVector(),
        counters.count_text,RBConfig(memory_tokens=4000,embedding_model="mock-no-network-v1"))
    hook=ReasoningBankProductionHook(adapter)
    empty,audit=hook.retrieve_audited("playlist task")
    assert empty=="" and audit["retrieved_entries"]==0
    formed,trajectory=hook.update_actor_view(_envelope(),"rb-contract","fixture-task")
    assert formed["stored"] and trajectory.record_hash
    context,audit=hook.retrieve_audited("playlist task")
    assert context and 0<audit["tokens"]<=4000
    assert {x["role"] for x in adapter.meter}=={"judge","extraction","embedding"}
