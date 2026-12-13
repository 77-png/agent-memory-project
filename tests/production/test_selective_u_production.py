"""The real pilot controller with injected transport and two development fixtures."""
from dataclasses import replace
import json
import socket
import pytest

from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession, TaskSpec, TaskAccessPolicy
from experiments.m6_memory_runner import alfworld_execution_cli
from selective_u_csem import production as cli
from selective_u_csem.runner import SelectiveURunner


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


@pytest.mark.parametrize('mode',['normal','capacity','rollback'])
def test_three_method_real_controller_recorded_transport(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'isolated-test-placeholder')
    def deny(*a, **k): raise AssertionError('network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket, 'getaddrinfo', deny)
    tasks = tuple(TaskSpec(f'train/pick_heat_then_place_in_recep-{name}-None-Cabinet-1/trial_synthetic/game.tw-pddl',
        'train', 'pick_heat_then_place_in_recep', 'alf_state_transform', 'a'*64, 'b'*64, 'c'*64, 0)
        for name in ('Apple', 'Potato', 'Pear'))
    class Worlds:
        def __call__(self, task):
            return ActorWorldSession(World('apple 1' if 'Apple' in task.task_id else ('potato 1' if 'Potato' in task.task_id else 'pear 1')))
    monkeypatch.setattr(cli, 'NativeALFWorldFactory', lambda *_: Worlds())
    call_count=[]
    def recorded(**request):
        call_count.append(1)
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
    from pathlib import Path
    plan=json.loads(Path('artifacts/m9_selective_u_csem/pre_authorization_v3.json').read_text(encoding='utf8'))
    plan['methods']=['CSEM Full','U-CSEM','Selective U-CSEM']
    plan['planned_executions']=9
    output=tmp_path/'isolated'; digest='f'*64
    cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
    events=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    by=lambda name:[x['payload'] for x in events if x['event']==name]
    assert len(by('task_finished'))==9 and len(by('task_started'))==9
    assert len(by('memory_selection'))==3
    assert len(by('usage_settlement'))==(25 if mode=='rollback' else 27)
    assert by('execution_complete')[0]['all_worlds_closed'] and by('execution_complete')[0]['completed_records']==9
    banks=by('empty_memory_bank'); assert len(banks)==6
    assert {x['method'] for x in banks}=={'CSEM Full','U-CSEM','Selective U-CSEM'}
    assert all(x['storage_budget_bytes']==262144 for x in banks)
    results=by('task_finished'); u=[x for x in results if x['method']=='Selective U-CSEM']
    assert len(u)==3
    if mode=='normal':
        assert u[2]['memory_operations']['injection_count']==1
        assert any(d.get('selection',{}).get('reason')=='equivalent_duplicate' for d in u[2]['parser_gate']['decisions'])
        prompts=[x for x in by('actor_prompt_started') if x['method']=='Selective U-CSEM' and x['task_id']==tasks[2].task_id]
        assert prompts and 'historical_evidence' in prompts[0]['prompt']
    elif mode=='capacity':
        assert u[1]['status']=='completed' and any(x.get('reason')=='storage_capacity' and x.get('state_unchanged')
                                                   for x in u[1]['memory_operations']['formation_findings'])
    else:
        assert u[0]['status']=='failed' and u[0]['memory_operations']['memory_rollback_verified'] is True
        assert u[1]['status']=='completed'


def test_unapproved_phrase_does_not_create_output(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY','isolated-test-placeholder')
    with pytest.raises(Exception,match='approval'):
        cli.run_paid_pilot(json.loads(__import__('pathlib').Path('artifacts/m9_selective_u_csem/pre_authorization_v3.json').read_text(encoding='utf8')),(),None,'a'*64,tmp_path/'not-created',tmp_path,
                           'not the approval phrase',lambda text:len(text))
    assert not (tmp_path/'not-created').exists()


def test_actual_candidate_config_and_missing_cache_fail_before_provider():
    from pathlib import Path
    manifest=json.loads(Path('artifacts/m9_selective_u_csem/pre_authorization_v3.json').read_text(encoding='utf8'))
    limits=cli.validate_runtime_config(manifest)
    assert limits.max_steps==64 and manifest['cache_revision']=='2.1.1'
    del manifest['cache_revision']
    with pytest.raises(Exception,match='Missing required production manifest field'):
        cli.validate_runtime_config(manifest)
