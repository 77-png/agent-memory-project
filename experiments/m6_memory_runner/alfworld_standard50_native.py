"""Standard50 Native loader. The compiled game provides the public goal."""
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import ActorWorldSession
from csem.schema import require


class Standard50NativeFactory(NativeALFWorldFactory):
    def __init__(self, cache, max_steps, cache_revision, tasks):
        super().__init__(cache, max_steps, cache_revision)
        self.allowed_tasks = frozenset(tasks)

    def resolve_task_files(self, task):
        require(task in self.allowed_tasks, "Task outside frozen Standard50 identities")
        revision = "json_" + self.cache_revision
        base = self.cache_root if self.cache_root.name == revision else self.cache_root / revision
        split = (base / "valid_unseen").resolve(strict=True)
        game = base / task.task_id
        for path in (game, game.with_name("traj_data.json"), game.with_name("initial_state.pddl")):
            require(path.resolve(strict=True).is_relative_to(split), "Task file escapes held-out scope")
        return super().resolve_task_files(task)

    def __call__(self, task):
        gamefile, _, _ = self.resolve_task_files(task)
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        # The historical factory constructed grammar locally but never passed
        # it to register_game. Retain its actual compiled-game registration.
        infos = textworld.EnvInfos(won=True, admissible_commands=True, score=True, max_score=True)
        env_id = textworld.gym.register_game(str(gamefile), infos, max_episode_steps=self.max_steps,
                                             wrappers=[AlfredDemangler()])
        session = ActorWorldSession(textworld.gym.make(env_id))
        self.sessions.append(session)
        return session
