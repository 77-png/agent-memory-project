"""Single deterministic mapping from an M6 manifest to frozen v11 Config."""
from pathlib import Path
import sys

from csem.appworld_adapter import METHODS
from csem.schema import require
from baselines.trajectory_memory import METHOD as TRAJECTORY_MEMORY

ALL_METHODS=METHODS+("ReasoningBank-Adapted",)
BASELINE_METHODS=("No Memory","Basic Strategy Memory","CSEM Full")


def build_v11_config(manifest, method, appworld_root):
    require(method in (*ALL_METHODS, TRAJECTORY_MEMORY), "Unknown M6 method")
    root = str(Path(appworld_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.memory_benchmark_v11.config import Config

    execution_calls = manifest["generator_max_calls"]
    memory_calls = manifest["memory_operation_max_calls"]
    task_model_calls = execution_calls + memory_calls
    config = Config(
        task_ids=list(manifest["task_ids"]), heldout_ids=[], model=manifest["model_id"],
        thinking="disabled", max_steps=manifest["max_react_rounds"],
        max_model_calls=task_model_calls * len(manifest["task_ids"]),
        max_output_tokens=manifest["model_max_output_tokens"],
        max_input_tokens=manifest["model_max_input_tokens"],
        memory_tokens=manifest["memory_injection_tokens"], storage_budget_bytes=262144,
        top_k=1, seed=manifest["seeds"][0], per_task_usd=manifest["per_task_usd"],
        overall_usd=manifest["per_method_usd"],
        input_usd_per_million=manifest["input_usd_per_million"],
        output_usd_per_million=manifest["output_usd_per_million"],
        cached_usd_per_million=manifest["cached_input_usd_per_million"],
        task_model_calls=task_model_calls, execution_calls=execution_calls,
        memory_calls=memory_calls, execution_usd=manifest["execution_usd"],
        memory_usd=manifest["memory_usd"], capture_api_returns=True,
        log_model_inputs=True, conservative_cost_reservation=True,
    )
    config.validate()
    return config


def validate_all_runtime_configs(manifest, appworld_root):
    """Run the exact real Config construction for every method without factories/network/world."""
    selected=tuple(manifest["methods"])
    require(selected in (BASELINE_METHODS,METHODS,ALL_METHODS),"Manifest method matrix mismatch")
    configs = {method: build_v11_config(manifest, method, appworld_root) for method in selected}
    signature = {
        (cfg.max_steps, cfg.execution_calls, cfg.memory_calls, cfg.task_model_calls,
         cfg.max_model_calls, cfg.execution_usd, cfg.memory_usd, cfg.per_task_usd,
         cfg.overall_usd) for cfg in configs.values()
    }
    require(len(signature) == 1, "Runtime configuration drift across methods")
    return configs


def validate_parser_pair_runtime_configs(manifest, appworld_root):
    """Both labels map to the identical frozen CSEM Full execution config."""
    from .parser_pair import PAIR_METHODS
    configs={method:build_v11_config(manifest,"CSEM Full",appworld_root) for method in PAIR_METHODS}
    signature={(c.max_steps,c.execution_calls,c.memory_calls,c.task_model_calls,c.max_model_calls,
                c.execution_usd,c.memory_usd,c.per_task_usd,c.overall_usd) for c in configs.values()}
    require(len(signature)==1 and next(iter(configs.values())).max_model_calls==28,
            "Parser-pair runtime drift")
    return configs
