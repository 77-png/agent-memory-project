from dataclasses import replace

from experiments.m6_memory_runner.alfworld_production_runner import (
    ActorResponse,
    ALFWorldEvaluationBinding,
    HardBudget,
    ProviderUsage,
    RunnerLimits,
    TaskAccessPolicy,
    TaskSpec,
)
from u_csem.development import (
    PromptRecordingProvider,
    RecordingWorldFactory,
    UAlfWorldProductionRunner,
)


class FixturePolicy(TaskAccessPolicy):
    def __init__(self, tasks):
        self.tasks = {task.task_id: task for task in tasks}

    def validate(self, task):
        assert self.tasks.get(task.task_id) == task
        return {"fixture": True}


class ScriptedNativeWorld:
    def __init__(self, obj):
        self.obj = obj
        self.position = 0
        self.closed = False
        self.actions = (
            f"take {obj} from countertop 1",
            f"heat {obj} with microwave 1",
            f"put {obj} in cabinet 1",
        )
        self.observations = (
            f"You pick up the {obj} from the countertop 1.",
            f"You heat the {obj} using the microwave 1.",
            f"You put the {obj} in the cabinet 1.",
        )

    def _info(self):
        done = self.position == len(self.actions)
        return {
            "admissible_commands": [] if done else [self.actions[self.position]],
            "won": done,
            "score": int(done),
            "max_score": 1,
        }

    def reset(self):
        return (
            f"Your task is to: heat some {self.obj.split()[0]} and put it in cabinet.\n"
            "You are in a kitchen.",
            self._info(),
        )

    def step(self, action):
        assert action == self.actions[self.position]
        observation = self.observations[self.position]
        self.position += 1
        done = self.position == len(self.actions)
        return observation, int(done), done, self._info()

    def close(self):
        self.closed = True


class FixtureWorldFactory:
    def __init__(self):
        self.sessions = []

    def __call__(self, _task):
        from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession

        session = ActorWorldSession(ScriptedNativeWorld("apple 1" if not self.sessions
                                                        else "potato 1"))
        self.sessions.append(session)
        return session


class FirstAdmissibleProvider:
    network = False

    def complete(self, **request):
        action = request["available_actions"][0]
        return ActorResponse(
            "Use the next fixture-provided admissible action.",
            action,
            ProviderUsage(max(1, len(request["prompt"].split())), 12, 0, 0, 0.0),
        )


def task(task_id):
    return TaskSpec(
        task_id=task_id,
        split="train",
        task_family="pick_heat_then_place_in_recep",
        category="alf_state_transform",
        gamefile_sha256="a" * 64,
        trajectory_sha256="b" * 64,
        initial_state_sha256="c" * 64,
        seed=0,
    )


def test_recorded_task_a_formation_task_b_prompt_injection():
    tasks = (task("train/heat-apple/trial_synthetic/game.tw-pddl"),
             task("train/heat-potato/trial_synthetic/game.tw-pddl"))
    worlds = FixtureWorldFactory()
    recorded_provider = PromptRecordingProvider(FirstAdmissibleProvider())
    evaluation = ALFWorldEvaluationBinding(simulated=True)
    limits = RunnerLimits(
        max_steps=64,
        max_output_tokens=512,
        calls_per_task=64,
        calls_per_method=128,
        calls_experiment=128,
        usd_per_task=0.0,
        usd_per_method=0.0,
        usd_experiment=0.0,
        input_usd_per_million=0.0,
        cached_input_usd_per_million=0.0,
        output_usd_per_million=0.0,
    )
    runner = UAlfWorldProductionRunner(
        seed=0,
        world_factory=RecordingWorldFactory(worlds),
        provider=recorded_provider,
        evaluator_binding=evaluation,
        task_policy=FixturePolicy(tasks),
        budget=HardBudget(limits),
        count_tokens=lambda text: max(1, len(text.split())),
        model_id="recorded-offline",
        max_steps=64,
        max_output_tokens=512,
    )

    result_a = runner.run_task(tasks[0])
    assert result_a.memory_operations["formation_added"] == 1
    assert result_a.official_success is None

    start_b = len(recorded_provider.calls)
    result_b = runner.run_task(tasks[1])
    task_b_prompts = recorded_provider.calls[start_b:]
    assert result_b.memory_operations["injection_count"] == 1
    assert any("available heat action" in call["prompt"] for call in task_b_prompts)
    assert any(
        event["event"] == "action_observation"
        and event["observation"] == "You heat the apple 1 using the microwave 1."
        for session in runner.world_factory.sessions
        for event in session.trace
    )
    assert all(session.closed for session in runner.world_factory.sessions)
    assert len(evaluation.audit) == 2


def test_verified_capacity_rejection_keeps_bank_and_evaluates_task():
    tasks = (task("train/heat-apple-capacity/trial_synthetic/game.tw-pddl"),
             task("train/heat-potato-capacity/trial_synthetic/game.tw-pddl"))
    worlds = FixtureWorldFactory()
    recorded_provider = PromptRecordingProvider(FirstAdmissibleProvider())
    evaluation = ALFWorldEvaluationBinding(simulated=True)
    limits = RunnerLimits(
        max_steps=64,
        max_output_tokens=512,
        calls_per_task=64,
        calls_per_method=128,
        calls_experiment=128,
        usd_per_task=0.0,
        usd_per_method=0.0,
        usd_experiment=0.0,
        input_usd_per_million=0.0,
        cached_input_usd_per_million=0.0,
        output_usd_per_million=0.0,
    )
    runner = UAlfWorldProductionRunner(
        seed=0,
        world_factory=RecordingWorldFactory(worlds),
        provider=recorded_provider,
        evaluator_binding=evaluation,
        task_policy=FixturePolicy(tasks),
        budget=HardBudget(limits),
        count_tokens=lambda text: max(1, len(text.split())),
        model_id="recorded-offline",
        max_steps=64,
        max_output_tokens=512,
    )

    result_a = runner.run_task(tasks[0])
    assert result_a.memory_operations["formation_added"] == 1
    partition = runner.partitions["alf_state_transform"]
    bank_before = partition.adapter.snapshot()
    partition.adapter.config = replace(
        partition.adapter.config,
        storage_budget_bytes=len(bank_before.encode("utf-8")),
    )

    result_b = runner.run_task(tasks[1])

    assert result_b.status == "completed"
    assert result_b.memory_operations["formation_added"] == 0
    assert any(
        finding.get("reason") == "storage_capacity"
        and finding.get("state_unchanged") is True
        for finding in result_b.memory_operations["formation_findings"]
    )
    assert partition.adapter.snapshot() == bank_before
    assert len(evaluation.audit) == 2
    assert all(session.closed for session in runner.world_factory.sessions)
