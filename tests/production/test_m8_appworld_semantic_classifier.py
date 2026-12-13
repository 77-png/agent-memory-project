from tools.classify_m8_appworld_semantics import classify


def test_information_request_is_classified_without_state_rule():
    category, info, state = classify("Find and list the current ratings.")
    assert category == "information_oriented"
    assert info and not state


def test_state_mutation_is_classified_without_information_rule():
    category, info, state = classify("Update my playlist and share it.")
    assert category == "state_changing"
    assert state and not info


def test_mixed_request_fails_closed():
    category, info, state = classify("Find the playlist and update it.")
    assert category == "uncertain_mixed_or_unmatched"
    assert info and state
