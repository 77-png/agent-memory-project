import json
from pathlib import Path
from experiments.m6_memory_runner.appworld_formal_evaluation import METHODS
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.appworld_formal_evaluation import validate_formal_manifest

ROOT=Path(__file__).resolve().parents[2]
def test_four_method_order_and_frozen_candidate_integrity():
 p=json.loads((ROOT/'artifacts/m8_appworld_formal_freeze/formal_100_task_candidate_manifest.json').read_text())
 assert METHODS==('No Memory','Basic Strategy Memory','ReasoningBank-Adapted','CSEM Full')
 assert len(p['task_order'])==100==len(set(p['task_order']))
 assert p['category_counts']=={'information_oriented':50,'state_changing':50}

def test_appworld_formal_runtime_keeps_reasoningbank_adapted_label():
 from experiments.m6_memory_runner.six_method_runtime import RB_METHOD
 assert RB_METHOD=='ReasoningBank-Adapted' and RB_METHOD in METHODS

def test_missing_external_bindings_fail_closed(tmp_path):
 candidate=ROOT/'artifacts/m8_appworld_formal_freeze/formal_four_method_contract_candidate.json'
 with pytest.raises(SchemaError,match='Mandatory external ACE source bindings missing'):
  validate_formal_manifest(candidate,ROOT,tmp_path)
