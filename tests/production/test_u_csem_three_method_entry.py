"""The real pilot controller with injected transport and two development fixtures."""
from dataclasses import replace
import json
import socket

from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession, TaskSpec, TaskAccessPolicy
from experiments.m6_memory_runner import alfworld_execution_cli
from tools import m9_alfworld_u_csem as cli
from u_csem.development import UAlfWorldProductionRunner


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


def test_three_method_real_controller_recorded_transport(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'isolated-test-placeholder')
    def deny(*a, **k): raise AssertionError('network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket, 'getaddrinfo', deny)
    tasks = tuple(TaskSpec(f'train/pick_heat_then_place_in_recep-{name}-None-Cabinet-1/trial_synthetic/game.tw-pddl',
        'train', 'pick_heat_then_place_in_recep', 'alf_state_transform', 'a'*64, 'b'*64, 'c'*64, 0)
        for name in ('Apple', 'Potato'))
    class Worlds:
        def __call__(self, task):
            return ActorWorldSession(World('apple 1' if 'Apple' in task.task_id else 'potato 1'))
    monkeypatch.setattr(cli, 'NativeALFWorldFactory', lambda *_: Worlds())
    def recorded(**request):
        text = request['messages'][0]['content']
        action = text.split('Available actions:\n', 1)[1].split('\n', 1)[0][2:]
        return {'id':'recorded','usage':{'prompt_tokens':100,'completion_tokens':10,
            'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':100,'total_tokens':110},
            'choices':[{'finish_reason':'stop','message':{'content':'Thought: fixture\nAction: '+action}}]}
    monkeypatch.setattr(alfworld_execution_cli, 'openai_transport_factory', lambda _: recorded)
    class CapacityRunner(UAlfWorldProductionRunner):
        def run_task(self, task):
            result = super().run_task(task)
            if len(self.results) == 1:
                a = self.partitions['alf_state_transform'].adapter
                a.config = replace(a.config, storage_budget_bytes=len(a.snapshot().encode('utf8')))
            return result
    monkeypatch.setattr(cli, 'UAlfWorldProductionRunner', CapacityRunner)
    plan=json.loads((cli.ROOT/'artifacts/m9_alfworld_u_csem/development_manifest_v6_storage_repaired.json').read_text(encoding='utf8'))
    plan['planned_executions']=6
    output=tmp_path/'isolated'; digest='f'*64
    cli.run_paid_pilot(plan,tasks,Policy(tasks),digest,output,tmp_path,cli.approval_phrase(digest),lambda x:len(x.split()))
    events=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    by=lambda name:[x['payload'] for x in events if x['event']==name]
    assert len(by('task_finished'))==6 and len(by('task_started'))==6
    assert len(by('usage_settlement'))==18
    assert by('execution_complete')[0]['all_worlds_closed'] and by('execution_complete')[0]['completed_records']==6
    banks=by('empty_memory_bank'); assert len(banks)==6
    assert all(x['storage_budget_bytes'] is None for x in banks if x['method']=='Basic Strategy Memory')
    assert all(x['storage_budget_bytes']==262144 for x in banks if x['method']!='Basic Strategy Memory')
    results=by('task_finished'); u=[x for x in results if x['method']=='U-CSEM']
    assert len(u)==2 and u[1]['status']=='completed'
    assert any(x.get('reason')=='storage_capacity' and x.get('state_unchanged') for x in u[1]['memory_operations']['formation_findings'])
