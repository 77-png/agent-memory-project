import json
from pathlib import Path

from m6_memory_runner.factories import bind_production_factories
from m6_memory_runner.reasoningbank_preflight import _bge_loaded_world_probe,run_reasoningbank_preflight
from m6_memory_runner.six_method_runtime import run_authorized_six_method_pilot
import pytest


def test_six_method_real_dependency_preflight_is_zero_network_and_ready():
    manifest=json.loads(Path("configs/m6_reasoningbank_local_pilot_pre_authorization_v3.json").read_text())
    root=Path("/home/angel/projects/ace-baseline/ace-appworld")
    result=run_reasoningbank_preflight(manifest,bind_production_factories(root,manifest),root)
    from freezegun.config import settings
    assert "transformers" in settings.default_ignore_list
    assert result["status"]=="READY_TO_REQUEST_AUTHORIZATION"
    assert result["paid_calls"]==result["network_calls"]==result["agent_runs"]==0
    assert result["runtime_configs_validated"]==6
    assert all(x["initialized"] and x["closed"] for x in result["world_preflight"]["tasks"])
    assert result["reasoningbank_tasks"][0]["empty_before"]
    assert result["reasoningbank_tasks"][1]["injected_items"]>0
    assert all(x["operation_count"]==4 for x in result["reasoningbank_tasks"])
    assert {"judge","extractor","embedding"}<=set(result["roles"])
    assert result["provider_latency_positive"] and result["rollback_safe"]
    assert result["missing_gemini_auth_fails_closed"] and result["fifth_memory_operation_rejected"]
    assert result["official_score_absent"] and result["snapshots_isolated"]
    assert result["bge_loaded_before_world_probe"]=={
        "embedding_calls":2,"dimensions":1024,"same_instance_across_worlds":True,"released":True}
    assert all(x["simulated_datetime_matches"] for x in result["world_preflight"]["tasks"])


class _ProbeBackend:
    def __init__(self):self.calls=0;self.closed=False
    def __call__(self,texts):
        self.calls+=1
        return {"vectors":[[1.0]*1024],"input_tokens":1,"peak_device_memory_bytes":1}
    def close(self):self.closed=True


def test_bge_world_order_probe_releases_on_normal_and_exception():
    normal=_ProbeBackend()
    worlds,probe=_bge_loaded_world_probe(normal,lambda:{"status":"ready"})
    assert worlds["status"]=="ready" and probe["same_instance_across_worlds"] and normal.closed
    failing=_ProbeBackend()
    with pytest.raises(RuntimeError,match="world failure"):
        _bge_loaded_world_probe(failing,lambda:(_ for _ in ()).throw(RuntimeError("world failure")))
    assert failing.closed


def test_real_six_method_runtime_blocks_before_factories_when_unauthorized(tmp_path):
    manifest=json.loads(Path("configs/m6_reasoningbank_pilot_pre_authorization_v1.json").read_text())
    with pytest.raises(Exception,match="not authorized"):
        run_authorized_six_method_pilot(manifest,None,tmp_path/"never-created","none",{})
    assert not (tmp_path/"never-created").exists()
