"""Two real processes compete for the same isolated controller attempt."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def child(base, index):
    from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession, TaskSpec
    from experiments.m6_memory_runner import alfworld_execution_cli
    from m9_independent50 import production as controller
    spec=importlib.util.spec_from_file_location('fixture',Path('tests/production/test_m9_independent50_controller.py'))
    fixture=importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    base=Path(base); output=base/'one_attempt'; digest='f'*64
    task=TaskSpec('train/pick_heat_then_place_in_recep-Apple-None-Cabinet-1/trial_synthetic/game.tw-pddl',
                  'train','pick_heat_then_place_in_recep','alf_state_transform','a'*64,'b'*64,'c'*64,0)
    policy=fixture.Policy((task,))
    plan=json.loads(Path('artifacts/m9_independent_formal50_preparation/pre_authorization_phase6b.json').read_text(encoding='utf8'))
    old=controller.validate_runtime_config
    def validation(value):
        value['planned_executions']=250
        result=old(value)
        value['planned_executions']=5
        return result
    controller.validate_runtime_config=validation
    controller._require_formal_readiness=lambda *a:(plan,(task,),policy,output.resolve(),controller.verify_runtime_sources(plan))
    class Worlds:
        def __call__(self, task): return ActorWorldSession(fixture.World('apple 1'))
    controller.NativeALFWorldFactory=lambda *_:Worlds()
    def recorded(**request):
        text=request['messages'][0]['content']; action=text.split('Available actions:\n',1)[1].split('\n',1)[0][2:]
        return {'id':'recorded','usage':{'prompt_tokens':100,'completion_tokens':10,'prompt_cache_hit_tokens':0,
                'prompt_cache_miss_tokens':100,'total_tokens':110},
                'choices':[{'finish_reason':'stop','message':{'content':'Thought: fixture\nAction: '+action}}]}
    alfworld_execution_cli.openai_transport_factory=lambda _:recorded
    socket.socket.connect=lambda *a,**k: (_ for _ in ()).throw(AssertionError('network forbidden'))
    socket.getaddrinfo=lambda *a,**k: (_ for _ in ()).throw(AssertionError('network forbidden'))
    os.environ['DEEPSEEK_API_KEY']='isolated-test-placeholder'
    (base/f'ready_{index}').write_text('ready')
    while not (base/'start').exists(): time.sleep(.01)
    try:
        controller.run_paid_pilot(plan,(task,),policy,digest,output,base,controller.approval_phrase(digest),lambda x:len(x.split()))
        result={'status':'completed'}
    except Exception as e:
        result={'status':'rejected','error_type':type(e).__name__,'error':str(e)}
    (base/f'result_{index}.json').write_text(json.dumps(result),encoding='utf8')


def test_cross_process_atomic_attempt(tmp_path):
    env=dict(os.environ, PYTHONPATH=str(Path.cwd()), PYTHONDONTWRITEBYTECODE='1')
    procs=[subprocess.Popen([sys.executable,__file__,'--child',str(tmp_path),str(i)],env=env) for i in range(2)]
    try:
        deadline=time.monotonic()+30
        while not all((tmp_path/f'ready_{i}').exists() for i in range(2)):
            assert time.monotonic()<deadline and all(p.poll() is None for p in procs)
            time.sleep(.02)
        (tmp_path/'start').write_text('start')
        assert all(p.wait(timeout=60)==0 for p in procs)
        outcomes=[json.loads((tmp_path/f'result_{i}.json').read_text()) for i in range(2)]
        assert sorted(x['status'] for x in outcomes)==['completed','rejected']
        rejected=next(x for x in outcomes if x['status']=='rejected')
        assert 'exists' in rejected['error'].lower()
        events=[json.loads(s) for s in (tmp_path/'one_attempt/evidence.jsonl').read_text(encoding='utf8').splitlines()]
        assert sum(e['event']=='manifest_identity' for e in events)==1
        assert sum(e['event']=='execution_complete' for e in events)==1
        assert sum(e['event']=='task_started' for e in events)==5
        assert sum(e['event']=='provider_request_started' for e in events)==15
    finally:
        for process in procs:
            if process.poll() is None: process.kill(); process.wait()


if __name__=='__main__' and len(sys.argv)==4 and sys.argv[1]=='--child':
    child(sys.argv[2],sys.argv[3])
