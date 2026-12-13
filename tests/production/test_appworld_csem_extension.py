"""Target WSL zero-network validation of the isolated CSEM extension."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json,socket,sys
import pytest
from appworld_csem_extension_v1 import production as entry

@pytest.mark.skipif(sys.platform!='linux',reason='WSL AppWorld required')
def test_csem_entry_synthetic_native_budget_unknown_and_once(tmp_path,monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    plan=entry.read(entry.REPO/'artifacts/m8_appworld_formal50_v2/manifest.json');ace=Path(plan['appworld_root'])
    entry.bind_environment(plan,ace)
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.runtime_config import build_v11_config
    def denied(*a,**k):pytest.fail('Network forbidden')
    monkeypatch.setattr(socket.socket,'connect',denied);monkeypatch.setattr(socket,'getaddrinfo',denied)
    ids=[f'fixture-{i:02}' for i in range(50)]
    dev=(ace/'data/datasets/dev.txt').read_text().splitlines()[0]
    def execute(label,tasks,native=False,unknown=False,oversized=False):
        draft={**plan,'methods':['CSEM Full'],'task_ids':tasks,'max_react_rounds':1,'experiment_total_usd':5.0}
        cfg=build_v11_config(draft,'CSEM Full',ace);bundle=bind_production_factories(ace,draft)
        opened=[];closed=[];calls=[]
        @contextmanager
        def world(task,experiment):
            opened.append(task)
            try:
                if native:
                    with bundle.world_factory(task,experiment) as instance:yield instance
                else:
                    desc={'fixture':'x'*300000} if oversized and task==tasks[0] else {}
                    yield SimpleNamespace(task_id=task,task_completed=lambda:False,execute=lambda code:'recorded observation',task=SimpleNamespace(instruction='Public fixture',supervisor={},app_descriptions=desc))
            finally:closed.append(task)
        def transport(**kwargs):
            calls.append(1)
            if unknown:raise TimeoutError('fixture')
            return {'id':'fixture','usage':{'prompt_tokens':120,'completion_tokens':20,'prompt_cache_hit_tokens':0},'choices':[{'message':{'content':'```python\nprint(1)\n```'}}]}
        injected=replace(bundle,world_factory=world,provider_factory=lambda:transport,tokenizer_factory=lambda _:lambda messages:120,
            official_evaluator=(bundle.official_evaluator if native else lambda *_:(SimpleNamespace(success=False,pass_count=0,fail_count=1,num_tests=1),None)))
        out=tmp_path/label;marker=tmp_path/(label+'.attempt.json')
        if unknown:
            with pytest.raises(BaseException):entry.execute(draft,injected,{'CSEM Full':cfg},out,'fixture','isolated',marker)
        else:
            rows=entry.execute(draft,injected,{'CSEM Full':cfg},out,'fixture','isolated',marker)
            assert len(rows)==len(tasks)
            if oversized:assert rows[0]['budget_truncated'] and not rows[1]['budget_truncated']
        assert opened==closed
        events=[json.loads(x) for x in marker.with_suffix('.journal.jsonl').read_text().splitlines()]
        if unknown:assert sum(x['event']=='unknown_settlement' for x in events)==1 and len(calls)==1
        with pytest.raises(FileExistsError):entry.execute(draft,injected,{'CSEM Full':cfg},out,'fixture','isolated',marker)
    execute('synthetic',ids)
    execute('native',[dev],native=True)
    execute('budget',ids[:2],oversized=True)
    execute('unknown',ids[:2],unknown=True)

def test_manual_confirmation_and_precheck_before_execute(tmp_path,monkeypatch):
    from experiments.m6_memory_runner import authorization
    plan={'task_executions':50,'result_directory':str(tmp_path/'out')}
    p=tmp_path/'manifest.json';p.write_text(json.dumps(plan));digest=entry.sha256(p)
    record=tmp_path/'authorization.json';record.write_text(json.dumps({'authorization_id':'fixture',
        'manifest_sha256':digest,'paid_execution':True,'single_use':True,'approval':entry.approval(digest)}))
    called=[];monkeypatch.setattr(entry,'validate',lambda *_:('bundle','configs'))
    monkeypatch.setattr(authorization,'validate_credential_environment',lambda _:None)
    monkeypatch.setattr(sys,'stdin',SimpleNamespace(isatty=lambda:True))
    monkeypatch.setattr(entry,'execute',lambda *a:called.append(True))
    args=['run','--manifest',str(p),'--manifest-sha256',digest,'--appworld-root',str(tmp_path),'--authorization-record',str(record)]
    monkeypatch.setattr('builtins.input',lambda _: 'wrong')
    with pytest.raises(ValueError,match='confirmation'):entry.main(args)
    assert not called
    monkeypatch.setattr('builtins.input',lambda _:entry.approval(digest))
    entry.main(args);assert called==[True]
