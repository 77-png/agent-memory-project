from pathlib import Path

import pytest

from m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory
from m6_memory_runner.alfworld_production_runner import TaskSpec, sha256_file


def task_for(gamefile):
    return TaskSpec("train/family/trial/game.tw-pddl", "train",
        "pick_and_place_simple", "alf_placement", sha256_file(gamefile),
        sha256_file(gamefile.parent/"traj_data.json"),
        sha256_file(gamefile.parent/"initial_state.pddl"), 0)


def create(root):
    folder = root/"json_2.1.1/train/family/trial"; folder.mkdir(parents=True)
    files = {"game.tw-pddl": "game", "traj_data.json": "{}",
             "initial_state.pddl": "state"}
    for name, content in files.items(): (folder/name).write_text(content)
    return folder/"game.tw-pddl"


def test_resolves_revision_directory_or_alfworld_parent(tmp_path):
    gamefile = create(tmp_path)
    task = task_for(gamefile)
    direct = NativeALFWorldFactory(tmp_path/"json_2.1.1", 20).resolve_task_files(task)
    parent = NativeALFWorldFactory(tmp_path, 20).resolve_task_files(task)
    assert direct == parent
    assert direct == (gamefile, gamefile.parent/"traj_data.json",
                      gamefile.parent/"initial_state.pddl")


def test_missing_diagnostic_names_type_path_and_stage(tmp_path):
    gamefile = create(tmp_path); task = task_for(gamefile)
    (gamefile.parent/"initial_state.pddl").unlink()
    with pytest.raises(Exception) as error:
        NativeALFWorldFactory(tmp_path, 20).resolve_task_files(task)
    message = str(error.value)
    assert all(text in message for text in
        ("resolve_task_files", "initial_state", "initial_state.pddl",
         "resolved_revision_root", task.task_id))

