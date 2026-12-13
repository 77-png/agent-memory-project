from dataclasses import replace

import pytest

from sa_csem_pilot.appworld_prerequisite import AuthenticationProof


PROOF = AuthenticationProof("spotify", "apis.spotify.show_current_song",
                            "source", 1, 2, 3, 4, 5, 6, True, True, True, True)
TARGET = dict(target_task="target", evaluation_line=10, task_app="spotify",
              task_endpoint="apis.spotify.show_current_song")


@pytest.mark.parametrize("changes", [
    {"endpoint_requires_token": False}, {"login_returned_token": False},
    {"argument_bound_to_login": False}, {"protected_result_observed": False},
    {"attempt_line": 3}, {"app": "venmo"},
])
def test_source_requires_complete_bound_ordered_evidence(changes):
    assert replace(PROOF, **changes).certify() is None


def test_target_evidence_can_fill_only_the_pending_requirement():
    unit = PROOF.certify()
    assert unit.apply(**TARGET) == ("Unknown", True, None)
    state, pending, payload = unit.apply(**TARGET, endpoint_requires_token=True, document_ref=9)
    assert (state, pending) == ("Compatible", False)
    assert payload["source_refs"] == [1, 2, 3, 4, 5]
    assert payload["applicability"]["endpoint"] == PROOF.endpoint


@pytest.mark.parametrize("target,expected", [
    ({"task_app": "venmo"}, ("Conflict", False, None)),
    ({"task_endpoint": "apis.spotify.next_song"}, ("Conflict", False, None)),
    ({"task_endpoint": None}, ("Unknown", False, None)),
    ({"evaluation_line": 6}, ("Unknown", False, None)),
    ({"target_task": "source"}, ("Unknown", False, None)),
])
def test_target_mismatch_missing_or_future_evidence_fails_closed(target, expected):
    assert PROOF.certify().apply(**(TARGET | target)) == expected


def test_target_document_must_be_in_current_evaluation_window():
    unit = PROOF.certify()
    for line in (5, 10, 11):
        assert unit.apply(**TARGET, endpoint_requires_token=True, document_ref=line) == (
            "Unknown", True, None)
    assert unit.apply(**TARGET, endpoint_requires_token=False, document_ref=9) == (
        "Conflict", False, None)
