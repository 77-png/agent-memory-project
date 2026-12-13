import json
import pytest
from csem.schema import SchemaError
from selective_u_csem.selection import equivalence_key
from selective_u_csem.runner import SelectiveURunner
from tests.csem.test_u_csem_development import FixturePolicy, FixtureWorldFactory, FirstAdmissibleProvider, ScriptedNativeWorld, task
from experiments.m6_memory_runner.alfworld_production_runner import ALFWorldEvaluationBinding, HardBudget, RunnerLimits
from u_csem.development import PromptRecordingProvider, RecordingWorldFactory


def sample():
    app={x:[] for x in ['actionable_procedure','transformation_preconditions','operation_order','expected_observations']}
    app.update({x:'x' for x in ['experience_type','experience_scope','transformation_operation',
        'transformation_endpoint','transformation_tool_type','required_state','placement_relation',
        'entity_type','target_type','tool','placement_outcome']})
    app.update(preconditions={'held':True},historical_evidence=[{'evidence_id':'a'}],task_evidence_id='x')
    return {'id':'one','strategy':'same','applicability':app,'limitations':[]}


def test_equivalence_preserves_all_conditions_and_evidence_boundary():
    a=sample();b=json.loads(json.dumps(a));b['id']='two';b['applicability']['historical_evidence']=[{'evidence_id':'b'}]
    assert equivalence_key(a)==equivalence_key(b)
    b['applicability']['preconditions']['held']=False
    assert equivalence_key(a)!=equivalence_key(b)
    del b['applicability']['required_state'];assert equivalence_key(b) is None


def test_original_runner_injects_one_complete_verified_unit_and_rejects_conflict():
    tasks=tuple(task(f'train/heat-{i}/trial_synthetic/game.tw-pddl') for i in range(3))
    limits=RunnerLimits(64,512,64,192,192,0.,0.,0.,0.,0.,0.)
    worlds=RecordingWorldFactory(FixtureWorldFactory());provider=PromptRecordingProvider(FirstAdmissibleProvider())
    runner=SelectiveURunner(seed=0,world_factory=worlds,provider=provider,evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
        task_policy=FixturePolicy(tasks),budget=HardBudget(limits),count_tokens=lambda x:max(1,len(x.split())),
        model_id='recorded-offline',max_steps=64,max_output_tokens=512)
    a=runner.run_task(tasks[0]);b=runner.run_task(tasks[1]);c=runner.run_task(tasks[2])
    assert a.memory_operations['formation_added']==1 and b.memory_operations['injection_count']==1
    assert c.memory_operations['injection_count']==1
    assert any(x.get('selection',{}).get('reason')=='equivalent_duplicate' for x in c.parser_gate['decisions'])
    third=[x for x in provider.calls if x['task_id']==tasks[2].task_id][0]['prompt']
    context=third.split('Retrieved long-term memory (may be empty; never copy historical entities):\n')[1].split('\n\nAvailable actions:')[0]
    unit=json.loads(context);assert len(unit)==1 and unit[0]['applicability']['historical_evidence']
    p=runner.partitions['alf_state_transform'];before=p.adapter.snapshot_hash()
    from csem.alfworld_state_memory import StateToolEvidence,public_protocol_text
    from csem.evidence import ActorView,Source
    source=Source('current','current','public_documentation',public_protocol_text('cleaning_appliance'))
    context,audit=p.adapter.retrieve_audited('Clean some plate and put it in cabinet.',adaptation_context=StateToolEvidence(ActorView((source,),frozenset({'current'})),'current'))
    assert not context and audit['accepted']==0 and all(x['status']=='Conflict' for x in audit['decisions'])
    assert before==p.adapter.snapshot_hash() and all(x.closed for x in worlds.sessions)


def test_integrity_failure_is_not_silently_skipped():
    tasks=(task('train/heat-0/trial_synthetic/game.tw-pddl'),)
    runner=SelectiveURunner(seed=0,world_factory=RecordingWorldFactory(FixtureWorldFactory()),
        provider=PromptRecordingProvider(FirstAdmissibleProvider()),evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
        task_policy=FixturePolicy(tasks),budget=HardBudget(RunnerLimits(64,512,64,64,64,0.,0.,0.,0.,0.,0.)),
        count_tokens=len,model_id='recorded-offline',max_steps=64,max_output_tokens=512)
    runner.run_task(tasks[0]);adapter=runner.partitions['alf_state_transform'].adapter
    adapter._evidence_blobs.clear()
    with pytest.raises(SchemaError):adapter.retrieve_audited('Heat some potato and put it in cabinet.')


def test_three_arm_fixture_controller(tmp_path):
    from selective_u_csem.offline_entry import run_recorded
    from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession
    tasks=tuple(task(f'train/heat-{i}/trial_synthetic/game.tw-pddl') for i in range(2))
    class Worlds:
        development_only=True
        def __call__(self,t):return ActorWorldSession(ScriptedNativeWorld('apple 1' if t==tasks[0] else 'potato 1'))
    journal=run_recorded(tasks=tasks,world_factory=Worlds(),provider=FirstAdmissibleProvider(),policy=FixturePolicy(tasks),
        limits=RunnerLimits(64,512,128,384,384,0.,0.,0.,0.,0.,0.),count_tokens=lambda x:max(1,len(x.split())),output=tmp_path/'three')
    events=[json.loads(x) for x in journal.read_text().splitlines()]
    assert sum(x['event']=='task_result' for x in events)==6
    assert events[-1]['payload']=={'records':6,'worlds_closed':6}
    assert len({x['payload']['method'] for x in events if x['event']=='empty_memory'})==3
