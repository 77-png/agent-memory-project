import io
import pytest
import sys
from types import SimpleNamespace

from csem.schema import SchemaError
import tools.m9_alfworld_u_csem as pilot_cli
from tools.m9_alfworld_u_csem import (
    LEDGER_RELATIVE,
    ROOT,
    V5_MANIFEST_RELATIVE,
    V6_SELECTION_ID,
    _native_recorded_provider,
    approval_phrase,
    approval_text,
    select_development_rows,
)
from u_csem.development import PromptAuditProvider, PromptRecordingProvider
from experiments.m6_memory_runner.alfworld_production_runner import (
    ActorResponse,
    ProviderUsage,
)


def ledger_row(family, index, classification="development_exposed", split="train"):
    return {
        "canonical_id": f"train/{family}/object-{index}/trial-{index}",
        "classification": classification,
        "split": split,
        "category": "alf_state_transform",
        "task_family": family,
        "directory_template": f"{family}-object-{index}",
        "missing_required_files": [],
    }


def test_deterministic_selection_uses_only_development_state_tasks():
    families = (
        ("pick_clean_then_place_in_recep", 7),
        ("pick_cool_then_place_in_recep", 7),
        ("pick_heat_then_place_in_recep", 6),
    )
    ledger = [
        ledger_row(family, index)
        for family, count in families
        for index in range(count + 2)
    ]
    ledger.extend([
        ledger_row("pick_clean_then_place_in_recep", 99,
                   classification="held_out_candidate"),
        ledger_row("pick_heat_then_place_in_recep", 100, split="valid_seen"),
    ])
    first = select_development_rows(ledger)
    second = select_development_rows(list(reversed(ledger)))
    assert [row["canonical_id"] for row in first] == [
        row["canonical_id"] for row in second
    ]
    assert len(first) == 20
    assert all(row["classification"] == "development_exposed"
               and row["split"] == "train" for row in first)


def test_fresh_selection_excludes_prior_tasks_and_keeps_family_quotas():
    families = (
        ("pick_clean_then_place_in_recep", 7),
        ("pick_cool_then_place_in_recep", 7),
        ("pick_heat_then_place_in_recep", 6),
    )
    ledger = [
        ledger_row(family, index)
        for family, count in families
        for index in range(count + 3)
    ]
    excluded = {
        f"train/{family}/object-{index}/trial-{index}"
        for family, _ in families for index in range(2)
    }
    selected = select_development_rows(
        ledger,
        excluded_task_ids=excluded,
        selection_id=V6_SELECTION_ID,
    )
    repeated = select_development_rows(
        list(reversed(ledger)),
        excluded_task_ids=excluded,
        selection_id=V6_SELECTION_ID,
    )
    assert [row["canonical_id"] for row in selected] == [
        row["canonical_id"] for row in repeated
    ]
    assert len(selected) == 20
    assert not {row["canonical_id"] for row in selected} & excluded
    assert {
        family: sum(row["task_family"] == family for row in selected)
        for family, _ in families
    } == dict(families)


def test_v6_manifest_selection_avoids_all_v5_exposures():
    ledger = __import__("json").loads(
        (ROOT / LEDGER_RELATIVE).read_text(encoding="utf-8")
    )
    v5 = __import__("json").loads(
        (ROOT / V5_MANIFEST_RELATIVE).read_text(encoding="utf-8")
    )
    selected = select_development_rows(
        ledger,
        excluded_task_ids=v5["task_order"],
        selection_id=V6_SELECTION_ID,
    )
    selected_ids = {row["canonical_id"] for row in selected}
    assert len(selected_ids) == 20
    assert not selected_ids & set(v5["task_order"])
    assert all(
        row["classification"] == "development_exposed"
        and row["split"] == "train"
        and row["category"] == "alf_state_transform"
        and not row["missing_required_files"]
        for row in selected
    )
    assert all(
        len({
            row["directory_template"] for row in selected
            if row["task_family"] == family
        }) == quota
        for family, quota in (
            ("pick_clean_then_place_in_recep", 7),
            ("pick_cool_then_place_in_recep", 7),
            ("pick_heat_then_place_in_recep", 6),
        )
    )


def test_recording_provider_rejects_network_transport_before_calling_it():
    class NetworkProvider:
        network = True

        def complete(self, **_request):
            raise AssertionError("network provider must not be called")

    with pytest.raises(SchemaError, match="zero-network"):
        PromptRecordingProvider(NetworkProvider())


def test_native_recorded_provider_parses_actor_visible_alfworld_goal_forms():
    provider = _native_recorded_provider()
    assert provider._goal_parts("put a clean kettle in countertop.") == (
        "clean", "kettle", "countertop")
    assert provider._goal_parts("put a heated apple on dining table.") == (
        "heat", "apple", "dining table")


def test_approval_scope_is_bound_to_candidate_and_budget():
    candidate_hash = "a" * 64
    phrase = approval_phrase(candidate_hash)
    text = approval_text(candidate_hash)
    assert candidate_hash in phrase and candidate_hash in text
    assert "$0.10/TASK" in phrase and "$2.00/METHOD" in phrase
    assert "$6.00/GLOBAL" in phrase and "60 planned executions" in text
    assert "64-call/task cap" in text and "no automatic retries" in text.lower()
    assert "Actor Prompt template" in text
    assert "262144-byte full-snapshot memory cap applies to CSEM" in text
    assert "Basic Strategy has no snapshot-byte cap" in text
    assert "each method injects only its own bank contents" in text
    assert "memory-capacity admission rejection leaves the prior bank unchanged" in text
    assert "missing or corrupt evidence remains a system-integrity failure" in text


def test_prompt_audit_supports_injected_network_provider_without_request():
    class InjectedProvider:
        network = True

        def complete(self, **request):
            return ActorResponse(
                "offline injected response",
                request["available_actions"][0],
                ProviderUsage(1, 1, 0, 0, 0.0),
            )

    written = []
    provider = PromptAuditProvider(InjectedProvider(), on_call=written.append)
    response = provider.complete(
        prompt="Task:\nclean some bowl",
        model="synthetic",
        temperature=0,
        max_output_tokens=10,
        task_id="synthetic",
        method="U-CSEM",
        available_actions=("look",),
    )
    assert response.action == "look"
    assert len(provider.calls) == len(written) == 1
    assert written[0]["network"] is True
    assert written[0]["prompt"] == "Task:\nclean some bowl"


def test_prompt_is_durable_before_injected_provider_failure():
    class InjectedFailureProvider:
        network = False

        def complete(self, **_request):
            raise RuntimeError("synthetic transport failure")

    prompts = []
    provider = PromptAuditProvider(
        InjectedFailureProvider(), on_prompt=prompts.append)
    with pytest.raises(RuntimeError, match="synthetic transport failure"):
        provider.complete(
            prompt="Task:\nclean some bowl",
            model="synthetic",
            temperature=0,
            max_output_tokens=10,
            task_id="synthetic",
            method="U-CSEM",
            available_actions=("look",),
        )
    assert len(prompts) == 1
    assert prompts[0]["prompt"] == "Task:\nclean some bowl"
    assert provider.calls == []


def test_pilot_hash_mismatch_fails_before_prompt_or_runner(monkeypatch, tmp_path):
    candidate_hash = "a" * 64
    called = []
    monkeypatch.setattr(
        pilot_cli, "load_and_validate_manifest",
        lambda *_args, **_kwargs: ({}, (), object()),
    )
    monkeypatch.setattr(pilot_cli, "sha256_file", lambda _path: candidate_hash)
    monkeypatch.setattr(pilot_cli, "run_paid_pilot", lambda *_args: called.append(True))
    with pytest.raises(SchemaError, match="Manifest SHA256 does not match"):
        pilot_cli.main([
            "--run-pilot",
            "--manifest", str(tmp_path / "candidate.json"),
            "--manifest-sha256", "b" * 64,
            "--pilot-output", str(tmp_path / "output"),
        ])
    assert called == []
    assert not (tmp_path / "output").exists()


def test_pilot_requires_exact_interactive_phrase_before_runner(monkeypatch, tmp_path):
    candidate_hash = "c" * 64
    phrase = approval_phrase(candidate_hash)
    captured = []

    class TTYStringIO(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(
        pilot_cli, "load_and_validate_manifest",
        lambda *_args, **_kwargs: (
            {"result_directory": "unused", "model_id": "synthetic"}, (), object()),
    )
    monkeypatch.setattr(pilot_cli, "sha256_file", lambda _path: candidate_hash)
    monkeypatch.setattr(
        pilot_cli, "run_paid_pilot",
        lambda *args: captured.append(args),
    )
    monkeypatch.setattr(pilot_cli.sys, "stdin", TTYStringIO())
    monkeypatch.setattr(pilot_cli.sys, "stdout", TTYStringIO())
    monkeypatch.setattr("builtins.input", lambda _prompt: phrase)
    monkeypatch.setitem(
        sys.modules, "litellm", SimpleNamespace(token_counter=lambda **_kwargs: 1))

    output = tmp_path / "pilot-output"
    status = pilot_cli.main([
        "--run-pilot",
        "--manifest", str(tmp_path / "candidate.json"),
        "--manifest-sha256", candidate_hash,
        "--pilot-output", str(output),
    ])
    assert status == 0
    assert len(captured) == 1
    assert captured[0][6] == phrase
    assert captured[0][7]("synthetic prompt") == 1
    assert not output.exists()
