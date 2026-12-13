import json
from pathlib import Path
from tools.m8_scienceworld_phase8g_native_response import select_action

ROOT=Path(__file__).resolve().parents[2]


def test_uses_only_available_action_and_public_goal():
    rows=[json.loads(x) for x in (ROOT/'artifacts/m8_scienceworld_phase8f_native/test-conductivity_457.jsonl').read_text(encoding='utf8').splitlines()]
    goal=rows[0]['goal']
    actions=['focus on paper clip','move paper clip to inventory']
    action,reason=select_action(actions,goal,set())
    assert action in actions and action=='focus on paper clip' and reason=='focus_goal_object'


def test_no_goal_focus_means_no_speculative_circuit():
    goal='Your task is to determine if paper clip is electrically conductive. The paper clip is located around the workshop.'
    action,reason=select_action(['connect battery to light bulb'],goal,set())
    assert action is None and reason=='goal_object_not_focused'


def test_each_apparatus_pair_attempted_at_most_once():
    goal='Your task is to determine if paper clip is electrically conductive. The paper clip is located around the workshop.'
    used={'focus on paper clip','connect battery anode to green light bulb'}
    actions=['connect battery cathode to green light bulb','connect green light bulb to paper clip']
    assert select_action(actions,goal,used)[0]=='connect green light bulb to paper clip'
