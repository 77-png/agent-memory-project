from tools.alfworld_native_memory_lifecycle import PublicGoalPolicyProvider


def test_clean_target_take_outranks_container_scan():
    planner = PublicGoalPolicyProvider()
    action = planner.select_action(
        "clean-dev", "clean some bowl and put it in cabinet.",
        ["go to cabinet 10", "open cabinet 1", "take bowl 1 from cabinet 1", "look"],
        "You are at cabinet 1. In it, you see a bowl 1.")
    assert action == "take bowl 1 from cabinet 1"
    assert planner.state["clean-dev"]["holding_object"] is None


def test_heat_confirmation_then_move_target_outranks_navigation():
    planner = PublicGoalPolicyProvider()
    goal = "heat some apple and put it in countertop."
    assert planner.select_action("heat-dev", goal,
        ["take apple 2 from countertop 1", "go to countertop 2"],
        "On countertop 1, you see an apple 2.") == "take apple 2 from countertop 1"
    assert planner.select_action("heat-dev", goal, ["go to microwave 1"],
        "You pick up the apple 2 from the countertop 1.") == "go to microwave 1"
    assert planner.select_action("heat-dev", goal, ["heat apple 2 with microwave 1"],
        "You arrive at microwave 1.") == "heat apple 2 with microwave 1"
    action = planner.select_action("heat-dev", goal,
        ["go to countertop 1", "move apple 2 to countertop 2", "go to countertop 2"],
        "You heat the apple 2 using the microwave 1.")
    assert action == "move apple 2 to countertop 2"


def test_non_target_object_is_not_taken_and_operations_do_not_mix():
    planner = PublicGoalPolicyProvider()
    action = planner.select_action("clean-only", "clean some bowl and put it in cabinet.",
        ["take apple 1 from table 1", "heat bowl 1 with microwave 1", "look"],
        "You see an apple 1 and a bowl 1.")
    assert action == "look"


def test_failed_transform_is_not_committed_and_is_retried():
    planner = PublicGoalPolicyProvider(); goal = "clean some apple and put it in diningtable."
    planner.select_action("failed-clean", goal, ["take apple 1 from table 1"],
                          "On the table, you see an apple 1.")
    action = planner.select_action("failed-clean", goal, ["clean apple 1 with sinkbasin 1"],
                                   "You pick up the apple 1 from the table 1.")
    assert action == "clean apple 1 with sinkbasin 1"
    assert planner.state["failed-clean"]["transformed_operation"] is None
    action = planner.select_action("failed-clean", goal,
        ["clean apple 1 with sinkbasin 1", "move apple 1 to diningtable 1"],
        "Nothing happens.")
    assert action == "clean apple 1 with sinkbasin 1"
    assert planner.state["failed-clean"]["transformed_operation"] is None
    assert planner.state["failed-clean"]["last_confirmation"]["confirmed"] is False


def test_no_goal_action_falls_back_without_navigation_oscillation():
    planner = PublicGoalPolicyProvider(); goal = "clean some apple and put it in diningtable."
    first = planner.select_action("safe", goal, ["go to cabinet 1", "look"], "Empty room.")
    second = planner.select_action("safe", goal, ["go to cabinet 1", "look"],
                                   "You arrive at cabinet 1.")
    assert first == "go to cabinet 1"
    assert second == "look"


def test_goal_navigation_can_revisit_location_once_after_exploration():
    planner = PublicGoalPolicyProvider(); goal = "clean some apple and put it in diningtable."
    state = planner.state.setdefault("revisit", {"holding_object":"apple 1",
        "transformed_operation":None, "visited_navigation":{"go to sinkbasin 1"},
        "goal_navigation_attempts":set(), "pending_action":None,
        "confirmed_actions":[], "last_confirmation":None})
    first = planner.select_action("revisit", goal, ["go to sinkbasin 1", "look"], "At table.")
    second = planner.select_action("revisit", goal, ["go to sinkbasin 1", "look"],
                                   "Nothing happens.")
    assert first == "go to sinkbasin 1"
    assert second == "look"
    assert state["holding_object"] == "apple 1"


def test_hidden_fields_are_not_an_input_to_action_selection():
    one = PublicGoalPolicyProvider(); two = PublicGoalPolicyProvider()
    request = {"task_id":"public-only", "goal":"clean some bowl and put it in cabinet.",
               "actions":["take bowl 1 from cabinet 1", "look"],
               "observation":"You see a bowl 1."}
    assert one.select_action(request["task_id"], request["goal"], request["actions"],
                             request["observation"]) == two.select_action(
        request["task_id"], request["goal"], request["actions"], request["observation"])
    assert not hasattr(one, "expert_plan")
