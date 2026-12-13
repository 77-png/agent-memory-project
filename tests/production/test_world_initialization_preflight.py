import json
from pathlib import Path

from m6_memory_runner.factories import bind_production_factories
from m6_memory_runner.world_preflight import preflight_world_initialization


def test_both_frozen_tasks_initialize_and_close_without_provider_or_scoring():
    root=Path('/home/angel/projects/ace-baseline/ace-appworld')
    manifest=json.loads(Path('configs/m6_experiment_manifest_v9_authorized.json').read_text())
    result=preflight_world_initialization(manifest,bind_production_factories(root,manifest),root)
    assert result['status']=='WORLD_PREFLIGHT_READY'
    assert result['paid_calls']==result['agent_runs']==result['official_evaluations']==0
    assert [row['task_id'] for row in result['tasks']]==manifest['task_ids']
    assert all(row['initialized'] and row['closed'] and row['temporary_output_removed']
               for row in result['tasks'])
