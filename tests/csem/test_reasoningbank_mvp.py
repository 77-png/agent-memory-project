import json
import unittest

from baselines.reasoningbank.adapter import RBConfig, ReasoningBankAdapter
from baselines.reasoningbank.mocks import DeterministicHashEmbedder, FixedExtractor, FixedJudge
from baselines.reasoningbank.schema import BankEntry, MemoryItem, ProxyJudgment, trajectory_digest
from baselines.reasoningbank.store import AppendOnlyBank


def count_words(text): return len(text.split())+2


class SemanticMockEmbedder:
    model_id="mock-semantic-v1"
    def embed(self,text,task_type):
        text=text.lower()
        return (1.0 if "playlist" in text else 0.0,
                1.0 if "email" in text else 0.0, .01)


class ReasoningBankMVPTests(unittest.TestCase):
    def adapter(self, **kw):
        return ReasoningBankAdapter("owner-a", kw.get("judge",FixedJudge()), FixedExtractor(),
            kw.get("embedder",SemanticMockEmbedder()), count_words,
            kw.get("config",RBConfig(memory_tokens=4000,embedding_model="mock-semantic-v1")))

    def test_strict_schema_roundtrip_and_unknown_not_stored(self):
        item=MemoryItem("title","when","do this")
        digest=trajectory_digest("q",({"text":"visible"},))
        entry=BankEntry("id","t","q",({"text":"visible"},),digest,ProxyJudgment("success","public trace supports it"),
                        (item,),(1.0,0.0),0)
        restored=BankEntry.from_dict(json.loads(json.dumps(entry.to_dict())))
        self.assertEqual(restored,entry)
        result=self.adapter(judge=FixedJudge("unknown")).update("t","q",({"text":"visible"},))
        self.assertFalse(result["stored"])

    def test_hidden_official_fields_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"Non-actor-visible"):
            self.adapter().update("t","playlist",({"text":"visible","official_success":True},))

    def test_success_and_failure_formation_append_only(self):
        adapter=self.adapter()
        one=adapter.update("t1","playlist create",({"text":"tool result"},))
        adapter.judge=FixedJudge("failure")
        two=adapter.update("t2","email send",({"text":"tool error"},))
        self.assertTrue(one["stored"] and two["stored"])
        self.assertEqual([x.judgment.status for x in adapter.bank.entries],["success","failure"])
        with self.assertRaises(ValueError): adapter.bank.append(adapter.bank.entries[0])

    def test_t1_to_t2_top_one_retrieval_and_injection(self):
        adapter=self.adapter()
        adapter.update("t1","playlist populate songs",({"text":"public result"},))
        adapter.update("other","email colleague",({"text":"public result"},))
        context,audit=adapter.retrieve_audited("playlist add tracks")
        self.assertIn("assess whether each retrieved memory is relevant",context)
        self.assertEqual(audit["retrieved_entries"],1)
        self.assertEqual(audit["injected_items"],1)
        self.assertEqual(audit["selected"][0]["entry_id"],adapter.bank.entries[0].entry_id)

    def test_complete_items_are_not_truncated(self):
        adapter=self.adapter(config=RBConfig(memory_tokens=10,embedding_model="mock-semantic-v1"))
        adapter.update("t1","playlist",({"text":"public result"},))
        context,audit=adapter.retrieve_audited("playlist")
        self.assertEqual(context,"")
        self.assertEqual(audit["injected_items"],0)
        self.assertTrue(audit["complete_units_only"])

    def test_snapshot_owner_isolation_and_deterministic_restore(self):
        adapter=self.adapter();adapter.update("t1","playlist",({"text":"visible"},))
        wire=adapter.snapshot()
        restored=ReasoningBankAdapter.restore(wire,"owner-a",FixedJudge(),FixedExtractor(),
                    SemanticMockEmbedder(),count_words,RBConfig(embedding_model="mock-semantic-v1"))
        self.assertEqual(restored.snapshot(),wire)
        with self.assertRaises(ValueError): AppendOnlyBank.restore(wire,"owner-b")

    def test_invalid_counter_and_embedding_contract_fail_closed(self):
        adapter=ReasoningBankAdapter("o",FixedJudge(),FixedExtractor(),DeterministicHashEmbedder(),
                                    lambda text:"not-int")
        adapter.update("t","q",({"text":"visible"},))
        with self.assertRaises(TypeError): adapter.retrieve_audited("q")


if __name__=="__main__": unittest.main()
