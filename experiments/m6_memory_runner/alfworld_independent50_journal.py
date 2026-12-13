"""Append-only fsynced evidence sink for an eventual independent-50 controller.

No provider, authorization or benchmark operations occur in this module.
"""
import json
import os
from pathlib import Path
from csem.schema import require

EVENTS = frozenset({'runtime_source_hashes','manifest_identity','runtime_configuration',
                    'empty_memory_bank','task_started','memory_formation','memory_retrieval',
                    'memory_injection','official_evaluation','usage_settlement','world_lifecycle',
                    'usage_observation','task_finished','failure','execution_complete'})


class EvidenceJournal:
    def __init__(self, path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream=self.path.open('x', encoding='utf-8', newline='\n')

    def append(self, event, payload):
        require(event in EVENTS and isinstance(payload,dict), 'Unknown evidence event')
        serialized=json.dumps({'event':event,'payload':payload}, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.stream.write(serialized+'\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        self.stream.close()
