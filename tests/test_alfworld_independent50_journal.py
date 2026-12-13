import json
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_independent50_journal import EvidenceJournal


def test_exclusive_fsynced_records_and_unknown_event(tmp_path):
    path=tmp_path/'evidence.jsonl'
    journal=EvidenceJournal(path)
    journal.append('runtime_source_hashes', {'source.py':'a'*64})
    journal.append('usage_settlement', {'request_id':'logical-id', 'cost':'0.01'})
    with pytest.raises(SchemaError): journal.append('unrecognized', {})
    journal.close()
    assert [json.loads(x)['event'] for x in path.read_text().splitlines()] == ['runtime_source_hashes','usage_settlement']
    with pytest.raises(FileExistsError): EvidenceJournal(path)
