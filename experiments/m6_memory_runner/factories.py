"""Lazy M6 bindings for frozen AppWorld v11.1 and credential-free mocks."""
from dataclasses import dataclass
from pathlib import Path
import os
import sys

from csem.schema import require
from csem.benchmark import AppWorldBenchmarkAdapter, BenchmarkAdapter


@dataclass(frozen=True)
class FactoryBundle:
    world_factory: object
    provider_factory: object
    standard_react: object
    learning_view: object
    official_evaluator: object
    tokenizer_factory: object
    mode: str
    benchmark_adapter: object = None


def bind_production_factories(appworld_root, manifest):
    """Bind names only; provider credentials are not read until provider_factory()."""
    root=Path(appworld_root).resolve()
    require((root/'experiments/memory_benchmark_v11/agent.py').is_file(), 'Missing frozen v11.1')
    require((root/'data/base_dbs').is_dir() and (root/'data/tasks').is_dir(), 'Missing AppWorld data root')
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    # PathStore initializes from APPWORLD_ROOT/cwd at import time. The M6 overlay
    # runs from another repository, so bind the explicit CLI root before import.
    os.environ['APPWORLD_ROOT']=str(root)
    # BGE-M3 leaves Transformers LazyModules in sys.modules after model release.
    # Freezegun's supported ignore configuration prevents its global module scan
    # from resolving optional/deprecated Transformers attributes, while AppWorld's
    # own datetime freezer remains fully enabled.
    from freezegun import configure
    configure(extend_ignore_list=["transformers"])
    from appworld import AppWorld,update_root,path_store
    update_root(str(root))
    require(Path(path_store.root).resolve()==root, 'AppWorld root binding failed')
    from appworld.evaluator import evaluate_task
    from experiments.memory_benchmark.llm import production_transport,tokenizer
    from experiments.memory_benchmark_v11.agent import solve
    from experiments.memory_benchmark_v11.learning import learning_view

    seed=manifest['seeds'][0]
    def raw_world_factory(task_id,experiment_name):
        require(Path(path_store.root).resolve()==root, 'AppWorld root drift before World initialization')
        return AppWorld(task_id=task_id,experiment_name=experiment_name,random_seed=seed)
    benchmark_adapter=AppWorldBenchmarkAdapter(raw_world_factory,evaluate_task,
                                                benchmark_version='appworld-v11.1',seed=seed)
    # Lazy call is the credential boundary. Static/mock paths never invoke it.
    return FactoryBundle(benchmark_adapter.native_world_context,production_transport,solve,learning_view,
                         benchmark_adapter.evaluate_legacy,tokenizer,'real',benchmark_adapter)


def assert_bundle(bundle):
    require(isinstance(bundle,FactoryBundle) and all(callable(getattr(bundle,k)) for k in
        ('world_factory','provider_factory','standard_react','learning_view','official_evaluator','tokenizer_factory')),
        'Incomplete production factory bundle')
    require(bundle.benchmark_adapter is None or isinstance(bundle.benchmark_adapter,BenchmarkAdapter),
            'Invalid benchmark adapter binding')
    return True


def bind_mock_factories(world_factory,provider_factory,standard_react,learning_view,evaluator,tokenizer_factory):
    """Credential-free bundle with the exact production dependency surface."""
    bundle=FactoryBundle(world_factory,provider_factory,standard_react,learning_view,evaluator,tokenizer_factory,'mock')
    assert_bundle(bundle);return bundle
