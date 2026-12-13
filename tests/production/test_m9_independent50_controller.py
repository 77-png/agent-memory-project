"""The real pilot controller with injected transport and two development fixtures."""
from dataclasses import replace
import json
import socket
from pathlib import Path
import pytest

from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession, TaskSpec, TaskAccessPolicy
from experiments.m6_memory_runner import alfworld_execution_cli
from m9_independent50 import production as cli
from selective_u_csem.runner import SelectiveURunner


def test_formal_readiness_is_fail_closed():
    with pytest.raises(Exception, match='Manifest path required'):
        cli._require_formal_readiness(None,'0'*64,Path('.'))


class Policy(TaskAccessPolicy):
    def __init__(self, tasks): self.tasks = {x.task_id: x for x in tasks}
    def validate(self, task): assert self.tasks[task.task_id] == task


class World:
    def __init__(self, obj):
        self.obj, self.i = obj, 0
        self.actions = [f'take {obj} from countertop 1', f'heat {obj} with microwave 1', f'put {obj} in cabinet 1']
        self.observations = [f'You pick up the {obj} from the countertop 1.',
                             f'You heat the {obj} using the microwave 1.', f'You put the {obj} in the cabinet 1.']
    def info(self):
        done = self.i == 3
        return {'admissible_commands': [] if done else [self.actions[self.i]], 'won': done, 'score': int(done), 'max_score': 1}
    def reset(self): return f'Your task is to: heat some {self.obj.split()[0]} and put it in cabinet.\nKitchen.', self.info()
    def step(self, action):
        assert action == self.actions[self.i]
        observation = self.observations[self.i]; self.i += 1
        return observation, int(self.i == 3), self.i == 3, self.info()
    def close(self): pass


@pytest.mark.parametrize('mode',['normal','capacity','capacity_u','scale50','unknown_usage','interrupt'])
def test_three_method_real_controller_recorded_transport(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'isolated-test-placeholder')
    def deny(*a, **k): raise AssertionError('network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket, 'getaddrinfo', deny)
    tasks = tuple(TaskSpec(f'train/pick_heat_then_place_in_recep-{name}-None-Cabinet-1/trial_synthetic/game.tw-pddl',
        'train', 'pick_heat_then_place_in_recep', 'alf_state_transform', 'a'*64, 'b'*64, 'c'*64, 0)
        for name in (tuple('Object%02d' % i for i in range(50)) if mode == 'scale50' else ('Apple', 'Potato', 'Pear')))
    class Worlds:
        def __call__(self, task):
            return ActorWorldSession(World('apple 1' if 'Apple' in task.task_id else ('potato 1' if 'Potato' in task.task_id else 'pear 1')))
    monkeypatch.setattr(cli, 'NativeALFWorldFactory', lambda *_: Worlds())
    call_count=[]
    def recorded(**request):
        call_count.append(1)
        if mode == 'unknown_usage':
            raise RuntimeError('synthetic transport failure')
        if mode == 'interrupt':
            raise KeyboardInterrupt('synthetic interrupt')
        text = request['messages'][0]['content']
        action = text.split('Available actions:\n', 1)[1].split('\n', 1)[0][2:]
        if mode=='rollback' and len(call_count)==19: action='not-an-admissible-action'
        return {'id':'recorded','usage':{'prompt_tokens':100,'completion_tokens':10,
            'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':100,'total_tokens':110},
            'choices':[{'finish_reason':'stop','message':{'content':'Thought: fixture\nAction: '+action}}]}
    monkeypatch.setattr(alfworld_execution_cli, 'openai_transport_factory', lambda _: recorded)
    class CapacityRunner(SelectiveURunner):
        def run_task(self, task):
            result = super().run_task(task)
            if len(self.results) == 1:
                a = self.partitions['alf_state_transform'].adapter
                a.config = replace(a.config, storage_budget_bytes=len(a.snapshot().encode('utf8')))
            return result
    if mode=='capacity': monkeypatch.setattr(cli, 'SelectiveURunner', CapacityRunner)
    if mode=='capacity_u':
        class UCapacityRunner(cli.UAlfWorldProductionRunner):
            def run_task(self, task):
                result = super().run_task(task)
                if len(self.results) == 1:
                    a = self.partitions['alf_state_transform'].adapter
                    a.config = replace(a.config, storage_budget_bytes=len(a.snapshot().encode('utf8')))
                return result
        monkeypatch.setattr(cli, 'UAlfWorldProductionRunner', UCapacityRunner)
    from pathlib import Path
    plan=json.loads(Path('artifacts/m9_selective_u_csem/pre_authorization_v3.json').read_text(encoding='utf8'))
    plan['methods']=['No Memory','Basic Strategy Memory','CSEM Full','U-CSEM','Selective U-CSEM']
    plan['task_count']=50
    plan['planned_executions']=250
    plan['limits']['usd_per_method']=5.
    plan['limits']['usd_experiment']=25.
    plan['limits']['calls_per_method']=3200
    plan['limits']['calls_experiment']=16000
    original_validate=cli.validate_runtime_config
    def test_validate(m):
        limits=original_validate(m)
        if mode != 'scale50': m['planned_executions']=15
        return limits
    monkeypatch.setattr(cli,'validate_runtime_config',test_validate)
    output=tmp_path/'isolated'; digest='f'*64
    monkeypatch.setattr(cli, '_require_formal_readiness',
        lambda *a: (plan,tuple(tasks),Policy(tasks),output.resolve(),cli.verify_runtime_sources(plan)))
    if mode == 'normal':
        with pytest.raises(Exception, match='approval'):
            cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,'wrong',lambda x:len(x.split()))
        assert not output.exists() and not call_count
        plan['planned_executions']=250
    if mode == 'unknown_usage':
        with pytest.raises(RuntimeError):
            cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
        events=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(call_count)==1
        assert any(x['event']=='execution_stopped_no_retry' for x in events)
        assert any(x['event']=='task_finished' and x['payload'].get('provenance',{}).get('cost_state_may_be_incomplete') for x in events)
        assert any(x['event']=='task_finished' and x['payload'].get('provenance',{}).get('world_close_succeeded') for x in events)
        return
    if mode == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
        events=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(call_count)==1
        assert any(x['event']=='execution_stopped_no_retry' for x in events)
        assert any(x['event']=='world_trace' and x['payload'].get('event')=='world_closed'
                   and x['payload'].get('closed') is True for x in events)
        return
    cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
    events=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    by=lambda name:[x['payload'] for x in events if x['event']==name]
    expected = 250 if mode == 'scale50' else 15
    assert len(by('task_finished'))==expected and len(by('task_started'))==expected
    assert len(by('memory_selection'))==len(tasks)
    assert len(by('usage_settlement'))>= 35
    assert by('execution_complete')[0]['all_worlds_closed'] and by('execution_complete')[0]['completed_records']==expected
    assert [(x['method'],x['task_id']) for x in by('task_started')] == [(method,t.task_id) for method in plan['methods'] for t in tasks]
    banks=by('empty_memory_bank'); assert len(banks)==10
    assert {x['method'] for x in banks}=={'No Memory','Basic Strategy Memory','CSEM Full','U-CSEM','Selective U-CSEM'}
    assert all(x['storage_budget_bytes']==(None if x['method'] in ('No Memory','Basic Strategy Memory') else 262144) for x in banks)
    results=by('task_finished'); u=[x for x in results if x['method']=='Selective U-CSEM']
    assert len(u)==len(tasks)
    if mode=='normal':
        assert u[2]['memory_operations']['injection_count']==1
        assert any(d.get('selection',{}).get('reason')=='equivalent_duplicate' for d in u[2]['parser_gate']['decisions'])
        prompts=[x for x in by('actor_prompt_started') if x['method']=='Selective U-CSEM' and x['task_id']==tasks[2].task_id]
        assert prompts and 'historical_evidence' in prompts[0]['prompt']
        previous_calls=len(call_count)
        plan['planned_executions']=250
        with pytest.raises(Exception, match='output already exists'):
            cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
        assert len(call_count)==previous_calls
    elif mode=='capacity':
        assert u[1]['status']=='completed' and any(x.get('reason')=='storage_capacity' and x.get('state_unchanged')
                                                   for x in u[1]['memory_operations']['formation_findings'])
    elif mode=='capacity_u':
        u_original=[x for x in results if x['method']=='U-CSEM']
        assert u_original[1]['status']=='completed' and any(x.get('reason')=='storage_capacity' and x.get('state_unchanged')
                                                          for x in u_original[1]['memory_operations']['formation_findings'])
    elif mode == 'rollback':
        assert u[0]['status']=='failed' and u[0]['memory_operations']['memory_rollback_verified'] is True
        assert u[1]['status']=='completed'


