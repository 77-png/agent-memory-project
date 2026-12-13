from types import SimpleNamespace
import sys
from unittest.mock import patch

import pytest

from csem.schema import digest
from reports.m17_c_pace_native_runner import runner as prior
from reports.m17_d_pace_final_acceptance import runner as pace
from reports.m17_d_pace_final_acceptance.runner import PaceBank
from reports.m19_b_pace_standard50 import controller, recovery
from reports.m19_b_pace_standard50.recovery import PlacementCompatibleBank


def episode(goal):
    def source(step, text):
        return SimpleNamespace(kind="public_observation", step=step, content=text,
                               id=str(step), digest=lambda: digest(text))

    sources = [source(0, "The drawer 1 is closed."),
               source(1, "You open the drawer 1. The drawer 1 is open.")]
    task = SimpleNamespace(content=goal, task_id=goal)
    view = SimpleNamespace(sources=sources, get=lambda _: task, is_public_visible=lambda _: True)
    return SimpleNamespace(view=view, task_source_id="goal", record_hash="probe", actions=[
        dict(historical_step=1, executed=True, action_sha256=digest("open drawer 1"))])


def test_placement_local_segment_no_longer_requires_transformation():
    frozen = PaceBank("owner", len, 4000)
    fixed = PlacementCompatibleBank("owner", len, 4000)
    trajectory = episode("put a saltshaker in drawer.")
    with pytest.raises(KeyError, match="transformation.operation"):
        frozen.update(trajectory)
    result = fixed.update(trajectory)
    assert result["added"] == 1
    assert [unit["kind"] for unit in fixed.rows[0]["units"]] == ["Local Segment"]
    context, decisions = fixed.route("put a saltshaker in drawer.",
                                    dict(closed=["drawer 1"], effects=[], anomaly=False))
    assert context and decisions[0]["accepted"]


def test_transformation_behavior_and_capacity_rollback_unchanged():
    trajectory = episode("put a clean cup in cabinet.")
    frozen = PaceBank("owner", len, 4000)
    fixed = PlacementCompatibleBank("owner", len, 4000)
    assert fixed.update(trajectory) == frozen.update(trajectory)
    assert fixed.snapshot() == frozen.snapshot()
    before = fixed.snapshot()
    fixed.capacity = len(before.encode())
    with pytest.raises(ValueError, match="capacity"):
        fixed.update(episode("put a saltshaker in drawer."))
    assert fixed.snapshot() == before


def test_real_runner_factory_uses_adapter(tmp_path):
    def initialize(runner, **kwargs):
        runner.count_tokens = len
        runner.partitions = {
            "alf_placement": SimpleNamespace(owner="placement"),
            "alf_state_transform": SimpleNamespace(owner="transform"),
        }

    with patch.object(prior.PaceRunner, "__init__", initialize), \
            patch.object(pace, "PaceBank", PlacementCompatibleBank):
        runner = controller.with_pace_runner(True, tmp_path)()
    assert all(isinstance(part.adapter, PlacementCompatibleBank)
               and part.adapter.capacity == 8 * 1024 * 1024 and not part.adapter.rows
               for part in runner.partitions.values())


def test_recovery_preflight_checks_actual_prior_evidence(tmp_path):
    cli = controller.recorded.cli
    manifest = recovery.HERE / "recovery_manifest.json"
    sha = cli.sha(manifest)
    contract = cli.read(manifest)
    contract["output"] = str(tmp_path / "attempt")
    contract["authorization_path"] = str(tmp_path / "approval.json")
    old = cli.read(contract["original_manifest"])
    plan = cli.read(old["parent_manifest"])
    anchor = cli.read(cli.ANCHOR)
    boundary = cli.read(anchor["boundary_evidence"])["native_bindings"]
    original_read = cli.read

    def read(path):
        return contract if path == manifest else original_read(path)

    class FakeWorlds:
        def __init__(self, *args):
            pass

        def resolve_task_files(self, task):
            pass

    with patch.object(cli, "read", side_effect=read), \
            patch.object(sys, "executable", plan["python"]), \
            patch.object(recovery, "version", side_effect=lambda name: plan["packages"][name]), \
            patch.object(cli, "native_bindings", return_value=boundary), \
            patch.object(cli, "prompt_sha256", return_value=plan["prompt_sha256"]), \
            patch.object(cli, "Standard50NativeFactory", FakeWorlds):
        loaded = recovery.validate(sha, "preflight")
        assert len(loaded[3]) == 50
        with pytest.raises(ValueError, match="Authorization mismatch"):
            recovery.validate(sha, "real")
