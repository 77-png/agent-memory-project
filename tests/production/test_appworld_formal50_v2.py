"""Exercise the v2 controller with native ReAct and isolated recorded dependencies."""
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest

from appworld_formal50 import production_v2 as entry

@pytest.mark.skipif(sys.platform != "linux", reason="target AppWorld WSL only")
def test_v2_budget_protocol(tmp_path, monkeypatch):
    plan = entry.read(entry.REPO / "artifacts/m8_appworld_formal50/manifest.json")
    ace = Path(plan["appworld_root"])
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "1")
    entry.bind_environment(plan, ace)
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.reasoningbank_preflight import InjectedChatTransport, InjectedLocalBGEBackend
    from m6_memory_runner.runtime_config import build_v11_config
    from m6_memory_runner.metering import BudgetLedger, Usage
    from appworld_formal50 import v2_runtime
    from appworld_formal50.v2_policy import ChatPolicy, TaskBudgetRejected
    class Embedding(InjectedLocalBGEBackend):
        def close(self):
            pass
    monkeypatch.setattr(v2_runtime, "TransformersBGEBackend", lambda _: Embedding())
    def deny(*args, **kwargs):
        pytest.fail("network forbidden")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)

    # Reproduce the historical gate at the same observed spend and serialized
    # size, using synthetic content and the v2 classification path.
    ledger = BudgetLedger(.10, 5., 20.)
    ledger.record(Usage("actor","fixture","No Memory",usd=.019626))
    replay_path = tmp_path/"replay.jsonl"
    historical = ChatPolicy({**plan,"role_caps_usd":{"actor":.035}}, replay_path)
    historical.begin_task()
    replay = entry.read(entry.REPO/"artifacts/m8_appworld_formal50_v2/budget_replay.json")
    size = round((replay["rejected_reservation_floor_usd"]*1e6-2048*1.2)/.3)-512
    msg = [{"role":"user","content":""}]
    msg[0]["content"]="x"*(size-len(json.dumps(msg).encode()))
    with pytest.raises(TaskBudgetRejected):
        historical.actor(deny,ledger,SimpleNamespace(count_messages=lambda _:120),"fixture",
                         "No Memory",messages=msg,model=plan["model_id"],max_tokens=2048)
    assert [json.loads(s)["event"] for s in replay_path.read_text().splitlines()] == ["budget_rejected_before_send"]

    evidence = {"historical_replay_no_send": True}
    for scenario in ("actor","Judge","Extractor","unknown","global"):
        calls,opened,closed=[],[],[]
        caps={"actor":.08,"Judge":.01,"Extractor":.01}
        if scenario in ("Judge","Extractor"):
            caps[scenario]=.0001
        draft={**plan,"task_ids":["fixture-first","fixture-second"],"max_react_rounds":1,
               "per_task_usd":.10,"per_method_usd":5.,"experiment_total_usd":20.,
               "execution_usd":.08,"memory_usd":.02,"role_caps_usd":caps}
        if scenario=="global":
            draft["experiment_total_usd"]=.0001
        bundle=bind_production_factories(ace,draft)
        memory = InjectedChatTransport()
        def recorded(**kwargs):
            role=("actor" if "extra_body" in kwargs else
                  "Extractor" if kwargs["temperature"]==1.0 else "Judge")
            calls.append(role)
            if scenario=="unknown":
                raise TimeoutError("recorded")
            if role=="actor":
                return {"id":f"recorded-{len(calls)}","usage":{"prompt_tokens":120,
                        "completion_tokens":40,"prompt_cache_hit_tokens":0},
                        "choices":[{"message":{"content":"recorded"}}]}
            return memory(**kwargs)
        @contextmanager
        def world(task, _):
            opened.append(task)
            instruction = "Public fixture"
            description = {}
            if scenario=="actor" and task.endswith("first"):
                description = {"recorded": "x"*275000}
            try:
                yield SimpleNamespace(task_id=task,task_completed=lambda:False,
                      task=SimpleNamespace(instruction=instruction,supervisor={},app_descriptions=description))
            finally:
                closed.append(task)
        bundle=replace(bundle,world_factory=world,provider_factory=lambda:recorded,
                      tokenizer_factory=lambda _:lambda messages:120,
                      official_evaluator=lambda *_:(SimpleNamespace(success=False,pass_count=0,
                                                              fail_count=1,num_tests=1),None))
        configs={m:build_v11_config(draft,m,ace) for m in entry.METHODS}
        output=tmp_path/scenario
        marker=tmp_path/(scenario+".attempt.json")
        if scenario in ("unknown","global"):
            with pytest.raises(BaseException) as failure:
                entry.execute(draft,bundle,configs,output,"recorded","isolated",marker)
            assert not isinstance(failure.value, (AssertionError, KeyboardInterrupt, SystemExit))
        else:
            rows=entry.execute(draft,bundle,configs,output,"recorded","isolated",marker)
            assert len(rows)==8 and all(row["budget_truncated"] for row in rows if
                    (row["task_id"].endswith("first") if scenario=="actor" else
                     row["method"]=="ReasoningBank-Adapted"))
            assert all(row["official_success_report_only"] is None and row["formation"] is None
                       for row in rows if row["budget_truncated"])
            assert list(output.rglob("partial_*.json"))
        journal=[json.loads(line) for line in marker.with_suffix(".journal.jsonl").read_text().splitlines()]
        assert closed==opened
        assert len(calls)==sum(e["event"]=="request_started" for e in journal)
        assert sum(e["event"]=="unknown_settlement" for e in journal)==int(scenario=="unknown")
        if scenario in ("unknown","global"):
            assert len(opened)==1
            assert journal[-1]["classification"]==("unknown_transport_billing" if scenario=="unknown" else
                                                   "global_budget_exhausted")
        else:
            assert len(opened)==8
            if scenario=="actor":
                assert calls.count("actor")==4 and {"Judge","Extractor"}<=set(calls)
            else:
                assert scenario not in calls
        output.rename(tmp_path/(scenario+"-retained"))
        with pytest.raises(FileExistsError):
            entry.execute(draft,bundle,configs,output,"recorded","isolated",marker)
        evidence[scenario]={"calls":len(calls),"worlds_closed":len(closed)}
    if path:=os.environ.get("FORMAL50_V2_ACCEPTANCE"):
        Path(path).write_text(json.dumps(evidence,sort_keys=True,indent=2)+"\n")
