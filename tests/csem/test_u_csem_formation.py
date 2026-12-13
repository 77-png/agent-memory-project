"""Zero-provider tests; feedback strings mirror published native observations."""
from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_state_memory import StateToolEvidence, public_protocol_text
from csem.appworld_adapter import RuntimeConfig
from csem.evidence import ActorView, Source
from u_csem.binding import make_u_state_memory


class World:
    def __init__(self, transform_observation, place_observation='You put the apple 1 in the cabinet 1.'):
        self.observations = iter(['You pick up the apple 1 from the countertop 1.', transform_observation,
                                  place_observation])
    def reset(self): return 'A kitchen.'
    def step(self, _action): return next(self.observations), 0, False, {}
    def close(self): pass


def trajectory(transform_observation, place_observation='You put the apple 1 in the cabinet 1.'):
    env = ALFWorldBenchmarkAdapter(lambda *_: World(transform_observation, place_observation),
                                   lambda *_: None, seed=0)
    handle = env.open_task('dev', 0, 'run'); env.reset(handle)
    for action in ('take apple 1 from countertop 1', 'heat apple 1 with microwave 1',
                   'put apple 1 in cabinet 1'): env.step(handle, action)
    result = env.to_episode_envelope(handle, 'Heat some apple and put it in cabinet.').to_bridged()
    env.close(handle); return result


def evidence():
    source = Source('current_protocol', 'current', 'public_documentation', public_protocol_text('heating_appliance'))
    return StateToolEvidence(ActorView((source,), frozenset({source.id})), source.id)


def test_observed_procedure_uses_original_store_gate_and_packer():
    memory = make_u_state_memory('dev', RuntimeConfig('CSEM Full'), len)
    result = memory.update(trajectory('You heat the apple 1 using the microwave 1.'))
    assert result['added'] == 1
    context, audit = memory.retrieve_audited('Heat some potato and put it in cabinet.', adaptation_context=evidence())
    assert audit['accepted'] == 1 and 'available heat action' in context
    assert 'Acquire the current task object' in context
    assert 'verify public feedback confirms the heat transformation' in context
    assert 'historical_evidence' in context and 'public_feedback_confirmed' in context
    assert 'actionable_procedure' in context and 'preconditions' in context
    assert 'apple 1' not in context and 'microwave 1' not in context
    assert 'observation_sha256' in context
    other, audit = memory.retrieve_audited('Clean some potato and put it in cabinet.', adaptation_context=evidence())
    assert not other and not audit['accepted']


def test_attempt_without_observable_success_rejected():
    memory = make_u_state_memory('dev', RuntimeConfig('CSEM Full'), len)
    result = memory.update(trajectory('Nothing happens.'))
    assert result['added'] == 0 and result['findings'][0]['reason'] == 'observable_procedure_feedback_missing'


def test_procedure_requires_consistent_object_and_ordered_public_feedback():
    memory = make_u_state_memory('dev', RuntimeConfig('CSEM Full'), len)
    env = ALFWorldBenchmarkAdapter(
        lambda *_: World('You heat the potato 1 using the microwave 1.'),
        lambda *_: None,
        seed=0,
    )
    handle = env.open_task('dev', 0, 'run')
    env.reset(handle)
    for action in ('take apple 1 from countertop 1', 'heat apple 1 with microwave 1',
                   'put apple 1 in cabinet 1'):
        env.step(handle, action)
    episode = env.to_episode_envelope(
        handle, 'Heat some apple and put it in cabinet.').to_bridged()
    env.close(handle)
    result = memory.update(episode)
    assert result['added'] == 0
    assert result['findings'][0]['reason'] == 'observable_procedure_not_grounded'


def test_local_transformation_experience_does_not_claim_placement_success():
    memory = make_u_state_memory('dev', RuntimeConfig('CSEM Full'), len)
    result = memory.update(trajectory(
        'You heat the apple 1 using the microwave 1.',
        'Nothing happens.',
    ))
    assert result['added'] == 1
    context, audit = memory.retrieve_audited(
        'Heat some potato and put it in cabinet.',
        adaptation_context=evidence(),
    )
    assert audit['accepted'] == 1
    assert 'not_established_by_this_experience' in context
    assert 'Placement success is not established by this experience.' in context
