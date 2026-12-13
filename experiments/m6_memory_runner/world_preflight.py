"""No-model AppWorld path and lifecycle preflight for the frozen task pair."""
import hashlib
from pathlib import Path
import shutil
import uuid

from csem.schema import require


def _hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.iterdir()) if path.is_file()}


def preflight_world_initialization(manifest, bundle, appworld_root):
    root=Path(appworld_root).resolve();outputs=(root/'experiments/outputs').resolve()
    require((root/'data/base_dbs').is_dir(), 'Missing data/base_dbs')
    require(any((root/'data/base_dbs').glob('*.db')), 'No base DB files')
    rows=[]
    for index,task_id in enumerate(manifest['task_ids']):
        task_dbs=(root/'data/tasks'/task_id/'dbs').resolve()
        require((root/'data/tasks'/task_id/'specs.json').is_file(), 'Missing task specs: '+task_id)
        require(task_dbs.is_dir() and any(task_dbs.glob('*.jsonl')), 'Missing task DB changes: '+task_id)
        before=_hashes(task_dbs);experiment=f'm6_world_preflight_{uuid.uuid4().hex}_{index}'
        temporary=(outputs/experiment).resolve()
        require(temporary.parent==outputs and temporary.name.startswith('m6_world_preflight_'),
                'Unsafe diagnostic output path')
        try:
            with bundle.world_factory(task_id,experiment) as world:
                from datetime import datetime
                actual=Path(world.models_from_db_home_path).resolve()
                require(world.task_id==task_id and actual==task_dbs, 'World task DB source mismatch')
                observed=datetime.now()
                expected=world.task.datetime
                observed_naive=observed.replace(tzinfo=None)
                expected_naive=expected.replace(tzinfo=None)
                require(abs((observed_naive-expected_naive).total_seconds())<1,
                        'AppWorld simulated datetime mismatch')
                rows.append({'task_id':task_id,'initialized':True,'closed':False,
                  'from_db_category':'appworld_root/data/tasks/<task_id>/dbs',
                  'to_db_category':'in_memory_task_output','changes_paths_are_disk':True,
                  'changes_paths_contain_memory_marker':False,
                  'simulated_datetime':observed_naive.isoformat(),
                  'expected_task_datetime':expected_naive.isoformat(),
                  'simulated_datetime_matches':True})
            rows[-1]['closed']=True
            require(_hashes(task_dbs)==before, 'World preflight modified task DB changes')
        finally:
            if temporary.exists():
                require(temporary.parent==outputs and temporary.name.startswith('m6_world_preflight_'),
                        'Refusing unsafe diagnostic cleanup')
                shutil.rmtree(temporary)
        rows[-1]['temporary_output_removed']=not temporary.exists()
    return {'status':'WORLD_PREFLIGHT_READY','tasks':rows,'provider_initialized':False,
            'agent_runs':0,'official_evaluations':0,'paid_calls':0}
