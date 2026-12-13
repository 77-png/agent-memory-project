"""Recorded Provider acceptance through the actual AppWorld development executor."""
import json
import os
from pathlib import Path
import socket
import hashlib
from dataclasses import replace

import pytest

from sa_csem_pilot import appworld_dev32 as entry

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.getenv("M10_A11_NATIVE") != "1", reason="opt-in AppWorld Native")
def test_revised_dev32_native_transport(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Network disabled in Native acceptance")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    plan = entry.read(REPO / "configs/m10_a7_appworld_dev32.json")
    tasks = ["6bdbc26_2", "b119b1f_2", "df61dc5_1"]
    root = Path(plan["appworld_root"])
    assert set(tasks) <= set((root / "data/datasets/dev.txt").read_text().splitlines())
    entry.bind_environment(plan, root)
    from experiments.m6_memory_runner.factories import bind_production_factories
    from experiments.m6_memory_runner.runtime_config import build_v11_config

    labels = [*list(entry.METHODS)[:-1], "Revised A-CSEM"]
    plan.update(task_ids=tasks, methods=labels, authentication_prerequisite=True,
                max_react_rounds=5, generator_max_calls=5)
    actor_plan = {**plan, "memory_operation_max_calls": 1,
                  "execution_usd": .099999, "memory_usd": .000001}
    configs = {label:build_v11_config(actor_plan, method, root)
               for label,method in zip(labels,entry.METHODS.values())}
    doc = "print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_current_song'))"
    source = [
        doc,
        "profile = apis.supervisor.show_profile(); passwords = apis.supervisor.show_account_passwords()",
        "password = next(row['password'] for row in passwords if row['account_name']=='spotify'); "
        "auth = apis.spotify.login(username=profile['email'],password=password); "
        "print({'authenticated': bool(auth.get('access_token'))})",
        "print(apis.spotify.show_current_song(access_token=auth['access_token']))",
        "print(0)",
    ]
    target = [
        "print(apis.spotify.show_song_queue(access_token='recorded-invalid'))",
        "print(apis.spotify.show_current_song(access_token='recorded-invalid'))",
        "print({'app_name':'spotify','api_name':'show_current_song','parameters':"
        "[{'name':'access_token','required':True}]})",
        doc, "print(0)",
    ]
    negative = ["print(apis.venmo.show_transactions(access_token='recorded-invalid'))"] + ["print(0)"]*4
    calls = []
    def transport(**request):
        index = len(calls)
        calls.append(request["messages"])
        scripted = [source,target,negative][(index//5)%3][index%5]
        return {"id":f"recorded-{index+1}","usage":{"prompt_tokens":1,"completion_tokens":1,
                  "prompt_cache_hit_tokens":0},"choices":[{"message":{"content":
                  " ```python\n"+scripted+"\n```"}}]}

    from contextlib import contextmanager

    native = bind_production_factories(root,plan)

    def native_log_hashes(world):
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in Path(world.output_logs_directory).iterdir() if path.is_file()}

    @contextmanager
    def audited_world(*args):
        with native.world_factory(*args) as world:
            before = native_log_hashes(world)
            yield world
            assert native_log_hashes(world)==before

    bundle = replace(native,world_factory=audited_world,provider_factory=lambda:transport)
    out = tmp_path/"attempt"
    result = entry.execute(plan,bundle,configs,out,"offline","recorded-prerequisite")
    assert len(result)==12 and len(calls)==60
    events=[json.loads(line) for line in (out/"events.jsonl").read_text().splitlines()]
    formations=[x for x in events if x["event"]=="prerequisite_formation"]
    transport_events=[x for x in events if x["event"]=="prerequisite_transport"]
    assert len(formations)==len(transport_events)==1, [
        x for x in events if x["event"].startswith("prerequisite_")]
    unit_id=formations[0]["unit_id"]
    assert transport_events[0]["unit_ids"]==[unit_id]
    assert any(unit_id in message["content"] for message in calls[54])
    pending=next(x for x in events if x["event"]=="prerequisite_pending")
    rechecked=next(x for x in events if x["event"]=="prerequisite_recheck" and x["status"]=="Compatible")
    assert events.index(pending)<events.index(rechecked)<events.index(transport_events[0])
    assert rechecked["endpoint_attempted"] and not rechecked["endpoint_succeeded"]
    assert {x["task_id"] for x in events if x["event"]=="prerequisite_recheck"
            and x["status"]=="Conflict"} >= {"b119b1f_2","df61dc5_1"}
    assert transport_events[0]["memory_tokens"]<=4000
    assert sum(x["event"]=="world_closed" for x in events)==12
