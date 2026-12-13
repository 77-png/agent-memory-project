import json
from pathlib import Path

from m6_memory_runner.runtime_config import validate_all_runtime_configs


def test_every_real_method_uses_valid_identical_v11_config():
    manifest = json.loads(Path("configs/m6_experiment_manifest_v7_authorized.json").read_text())
    root = Path("/home/angel/projects/ace-baseline/ace-appworld")
    configs = validate_all_runtime_configs(manifest, root)
    assert list(configs) == manifest["methods"]
    for config in configs.values():
        config.validate()
        assert config.max_steps == 24
        assert config.execution_calls == 24
        assert config.memory_calls == 4
        assert config.task_model_calls == 28
        assert config.max_model_calls == 56
        assert config.execution_usd == 0.02
        assert config.memory_usd == 0.01
        assert config.per_task_usd == 0.03
        assert config.overall_usd == 0.10
