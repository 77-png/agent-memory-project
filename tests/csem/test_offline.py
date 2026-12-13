from copy import deepcopy
from dataclasses import replace
import json
import socket
import unittest
from unittest.mock import patch

from csem.schema import MemoryEntry, SchemaError, digest
from csem.evidence import ActorView, Source, verify
from csem.task_contract import parse_public
from csem.formation import form
from csem.adaptation import adapt, pack, CONFIGS, Config
from csem.store import MemoryBank
from tests.csem.fixture_factory import make_input, load_runtime, BASE, ROOT


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.data = make_input()["memory"]

    def test_round_trip_and_digest(self):
        e = MemoryEntry(self.data)
        self.assertEqual(e.to_json(), MemoryEntry.from_json(e.to_json()).to_json())
        self.assertEqual(e.digest(), MemoryEntry.from_json(e.to_json()).digest())

    def test_mutation_isolation(self):
        e = MemoryEntry(self.data); before = e.digest()
        self.data["slots"]["source"]["historical_value"] = "changed"
        e.data["contract"].clear()
        self.assertEqual(before, e.digest())

    def test_unknown_fields(self):
        self.data["expected_accept"] = True
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_required_fields(self):
        for key in list(self.data):
            d = deepcopy(self.data); del d[key]
            with self.subTest(key=key), self.assertRaises(SchemaError): MemoryEntry(d)

    def test_bool_version_not_integer(self):
        self.data["version"] = True
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_slot_value_type(self):
        self.data["slots"]["cutoff"]["historical_value"] = "2025-02-30"
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_invalid_slot_type(self):
        self.data["slots"]["source"]["type"] = "any"
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_dangling_slot(self):
        self.data["contract"]["selection.source"]["value"] = "$missing"
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_dangling_evidence(self):
        self.data["contract"]["tool"]["evidence"] = ["missing"]
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_dangling_requirement(self):
        self.data["strategy_units"][0]["requires"].append("unknown.path")
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_missing_template_dependency(self):
        self.data["strategy_units"][0]["slots"].remove("cutoff")
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_duplicate_json_and_nonfinite(self):
        for payload in ('{"id":1,"id":2}', '{"value":NaN}', '{', 'null', '[]'):
            with self.subTest(payload=payload), self.assertRaises(SchemaError): MemoryEntry.from_json(payload)

    def test_official_label_forbidden(self):
        self.data["outcome"]["official_label_available_to_memory"] = True
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_zero_is_not_false_in_wire_schema(self):
        self.data["outcome"]["official_label_available_to_memory"] = 0
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_verified_without_evidence(self):
        self.data["state"] = "verified"
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_invalid_order_type(self):
        self.data["contract"]["order"]["value"] = "filter then add"
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_duplicate_unit_ids(self):
        self.data["strategy_units"] *= 2
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_version_lineage(self):
        self.data["lineage"]["parent_versions"] = [1]
        with self.assertRaises(SchemaError): MemoryEntry(self.data)

    def test_span_bool_forbidden(self):
        self.data["evidence"][0]["start"] = False
        with self.assertRaises(SchemaError): MemoryEntry(self.data)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.entry, self.history, self.current, self.sid = load_runtime(make_input())

    def test_valid_sources(self):
        self.assertEqual(verify(self.entry, self.history).status, "source_supported")

    def test_missing_evidence_unknown(self):
        d = self.entry.data; d["contract"]["tool"]["evidence"] = []
        self.assertEqual(verify(MemoryEntry(d), self.history).get("contract.tool").status, "unknown")

    def test_unprinted_return_not_accepted(self):
        view = ActorView(self.history.sources, frozenset())
        self.assertEqual(verify(self.entry, view).status, "unknown")

    def test_assistant_thought_not_authority(self):
        messages = [dict(role="assistant", content=s.content) for s in self.history.sources]
        view = ActorView.from_messages(self.history.sources, messages)
        self.assertEqual(verify(self.entry, view).status, "unknown")

    def test_all_forbidden_kinds_even_if_visible(self):
        for kind in ("thought", "hidden_score", "reference_answer", "unprinted_tool_return"):
            with self.subTest(kind=kind):
                sources = tuple(replace(s, kind=kind) for s in self.history.sources)
                view = ActorView(sources, self.history.visible_source_ids)
                self.assertEqual(verify(self.entry, view).status, "invalid")
                for config in CONFIGS:
                    self.assertFalse(adapt(self.entry, view, self.current, self.sid, config).accepted)

    def test_wrong_hash(self):
        d = self.entry.data; d["evidence"][0]["source_hash"] = "0" * 64
        self.assertEqual(verify(MemoryEntry(d), self.history).status, "invalid")
        with self.assertRaises(SchemaError): form(MemoryEntry(d), self.history)

    def test_wrong_span(self):
        d = self.entry.data; d["evidence"][0]["end"] += 1
        self.assertEqual(verify(MemoryEntry(d), self.history).status, "invalid")

    def test_foreign_provenance(self):
        d = self.entry.data; d["lineage"]["source_task_ids"] = ["future"]
        self.assertEqual(verify(MemoryEntry(d), self.history).status, "invalid")

    def test_wrong_target(self):
        d = self.entry.data; d["contract"]["tool"]["evidence"] = d["contract"]["mutation.op"]["evidence"]
        self.assertEqual(verify(MemoryEntry(d), self.history).get("contract.tool").status, "invalid")

    def test_quote_exists_but_semantics_wrong(self):
        d = self.entry.data; d["contract"]["tool"]["value"] = "webshop"
        self.assertEqual(verify(MemoryEntry(d), self.history).get("contract.tool").status, "unknown")

    def test_duplicate_or_unparsed_source_never_passes(self):
        for suffix in ("\nTool: spotify.", "\nperhaps this works"):
            old = self.history.sources[0]; new = replace(old, content=old.content + suffix)
            d = self.entry.data
            for ref in d["evidence"]:
                if ref["source_id"] == old.id: ref["source_hash"] = new.digest()
            d["lineage"]["source_hashes"][0] = new.digest()
            view = ActorView((new, self.history.sources[1]), self.history.visible_source_ids)
            self.assertEqual(verify(MemoryEntry(d), view).get("contract.tool").status, "unknown")

    def test_self_declared_verified_rechecked(self):
        e, _ = form(self.entry, self.history)
        self.assertEqual(e.data["state"], "verified")
        e2, report = form(e, ActorView(self.history.sources, frozenset()))
        self.assertEqual(e2.data["state"], "candidate")
        self.assertEqual(report.status, "unknown")

    def test_duplicate_source_ids(self):
        with self.assertRaises(SchemaError):
            ActorView((self.history.sources[0],) * 2, frozenset())

    def test_missing_source(self):
        report = verify(self.entry, ActorView((), frozenset()))
        self.assertEqual(report.status, "unknown")

    def test_orphan_forbidden_reference_cannot_be_hidden(self):
        d = self.entry.data
        bad = Source("bad", "history", "hidden_score", "A hidden grading result")
        d["evidence"].append(dict(id="orphan", target="contract.tool", source_id=bad.id,
            source_hash=bad.digest(), start=0, end=len(bad.content), quote=bad.content))
        view = ActorView(self.history.sources + (bad,), self.history.visible_source_ids | {bad.id})
        for config in CONFIGS:
            self.assertFalse(adapt(MemoryEntry(d), view, self.current, self.sid, config).accepted)


class AdaptationTests(unittest.TestCase):
    def test_rebind_current_values(self):
        e, h, c, sid = load_runtime(make_input(current=BASE.replace("Library A", "Library B").replace("2024-01-01", "2025-01-01")))
        result = adapt(e, h, c, sid)
        self.assertTrue(result.accepted)
        self.assertIn("Library B", result.context)
        self.assertNotIn("Library A", result.context)
        self.assertIn("2025-01-01", result.context)
        self.assertNotIn("2024-01-01", result.context)

    def test_conflict_no_injection_base_continues(self):
        args = load_runtime(make_input(current=BASE.replace("union", "intersection")))
        result = adapt(*args)
        self.assertEqual(result.decisions[0].status, "Conflict")
        self.assertEqual(result.context, "")
        self.assertTrue(result.continue_base_agent)

    def test_unknown_parse_no_injection(self):
        result = adapt(*load_runtime(make_input(current="Please guess.")))
        self.assertEqual(result.decisions[0].status, "Unknown")
        self.assertFalse(result.accepted)

    def test_unseen_current(self):
        e, h, c, sid = load_runtime(make_input())
        self.assertFalse(adapt(e, h, ActorView(c.sources, frozenset()), sid).accepted)

    def test_dependency_locality(self):
        args = load_runtime(make_input(current=BASE.replace("lt.", "ge."),
                                       selected=["tool", "selection.source", "mutation.target"]))
        self.assertTrue(adapt(*args).accepted)

    def test_lookup_no_historical_fallback(self):
        p = make_input(); p["memory"]["slots"]["source"]["binding"] = "current_public_lookup"
        for config in CONFIGS:
            self.assertFalse(adapt(*load_runtime(p), config).accepted)

    def test_no_gate_exposes_conflict_but_preserves_audit(self):
        args = load_runtime(make_input(current=BASE.replace("union", "intersection")))
        result = adapt(*args, CONFIGS[2])
        self.assertTrue(result.accepted)
        self.assertEqual(result.decisions[0].status, "Conflict")

    def test_without_evidence_does_not_mark_verified(self):
        p = make_input(); p["memory"]["contract"]["tool"]["evidence"] = []
        args = load_runtime(p)
        self.assertFalse(adapt(*args).accepted)
        self.assertTrue(adapt(*args, CONFIGS[1]).accepted)
        self.assertEqual(adapt(*args, CONFIGS[1]).decisions[0].status, "Unknown")
        self.assertEqual(form(args[0], args[1])[0].data["state"], "candidate")

    def test_pack_whole_units(self):
        result = adapt(*load_runtime(make_input()))
        n = len(result.context)
        self.assertEqual(pack([result], n - 1, len), "")
        self.assertEqual(json.loads(pack([result], n, len)), json.loads(result.context))

    def test_invalid_config(self):
        with self.assertRaises(SchemaError): Config("CSEM Full", False, False)

    def test_multiple_units_partial_acceptance(self):
        p = make_input(); d = p["memory"]
        original = d["strategy_units"][0]
        second = deepcopy(original); second["id"] = "u2"
        second["requires"] = [x for x in second["requires"] if x != "selection.operator"]
        refs = []
        for eid in second["evidence"]:
            ref = deepcopy(next(r for r in d["evidence"] if r["id"] == eid))
            ref["id"] += "b"; ref["target"] = "unit.u2"; refs.append(ref["id"]); d["evidence"].append(ref)
        second["evidence"] = refs; d["strategy_units"].append(second)
        p["current_sources"][0]["content"] = BASE.replace("union", "intersection")
        p["current_messages"][0]["content"] = p["current_sources"][0]["content"]
        result = adapt(*load_runtime(p))
        self.assertEqual([x.accepted for x in result.decisions], [False, True])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.e, self.h, self.c, self.sid = load_runtime(make_input())
        self.bank = MemoryBank("owner-a", frozenset({"history"}), 100000)

    def test_write_snapshot_restore(self):
        self.assertEqual(self.bank.write(self.e, self.h)[0], "appended")
        wire = self.bank.snapshot()
        other = MemoryBank.restore(wire, "owner-a", frozenset({"history"}), 100000, self.h)
        self.assertEqual(other.digest(), self.bank.digest())

    def test_exact_dedup(self):
        self.bank.write(self.e, self.h); before = self.bank.digest()
        self.assertEqual(self.bank.write(self.e, self.h)[0], "exact_duplicate")
        self.assertEqual(before, self.bank.digest())

    def test_foreign_snapshot(self):
        with self.assertRaises(SchemaError):
            MemoryBank.restore(self.bank.snapshot(), "owner-b", frozenset({"history"}), 100000, self.h)

    def test_future_task_rejected(self):
        bank = MemoryBank("owner", frozenset({"other"}), 100000)
        with self.assertRaises(SchemaError): bank.write(self.e, self.h)

    def test_budget_rollback(self):
        bank = MemoryBank("owner", frozenset({"history"}), 50); before = bank.digest()
        with self.assertRaises(SchemaError): bank.write(self.e, self.h)
        self.assertEqual(before, bank.digest())

    def test_same_version_conflict_not_overwritten(self):
        self.bank.write(self.e, self.h); before = self.bank.digest()
        d = self.e.data; d["intent"] = "different_intent"
        with self.assertRaises(SchemaError): self.bank.write(MemoryEntry(d), self.h)
        self.assertEqual(before, self.bank.digest())

    def test_retrieval_is_readonly(self):
        self.bank.write(self.e, self.h); before = self.bank.digest()
        self.assertTrue(self.bank.retrieve(self.h, self.c, self.sid)[0].accepted)
        self.assertEqual(before, self.bank.digest())

    def test_snapshot_registry_tampering_rejected(self):
        self.bank.write(self.e, self.h)
        wire = json.loads(self.bank.snapshot()); wire["sources"][0]["content"] += " forged"
        with self.assertRaises(SchemaError):
            MemoryBank.restore(json.dumps(wire), "owner-a", frozenset({"history"}), 100000, self.h)

    def test_source_text_counts_towards_storage_budget(self):
        self.bank.write(self.e, self.h)
        full_bytes = len(self.bank.snapshot().encode("utf-8"))
        bank = MemoryBank("owner-a", frozenset({"history"}), full_bytes - 1)
        with self.assertRaises(SchemaError): bank.write(self.e, self.h)

    def test_no_network_end_to_end(self):
        with patch.object(socket, "socket", side_effect=AssertionError("Network forbidden")), \
             patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")):
            self.bank.write(self.e, self.h)
            self.assertTrue(self.bank.retrieve(self.h, self.c, self.sid)[0].accepted)


class FixtureTests(unittest.TestCase):
    def test_input_label_separation_and_configs(self):
        inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(inputs), 30)
        for case in inputs:
            wire = json.dumps(case["input"])
            self.assertNotIn("expected_accept", wire)
            self.assertNotIn("category", wire)
            args = load_runtime(case["input"])
            for config in CONFIGS:
                result = adapt(*args, config)
                self.assertTrue(result.continue_base_agent)

    def test_labels_change_only_scoring_not_predictions(self):
        from tools.csem_offline_eval import evaluate
        inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
        labels = json.loads((ROOT / "evaluation_labels.json").read_text(encoding="utf-8"))
        flipped = deepcopy(labels)
        for label in flipped: label["expected_accept"] = not label["expected_accept"]
        self.assertEqual(evaluate(inputs, labels)["predictions"], evaluate(inputs, flipped)["predictions"])

    def test_parser_does_not_accept_wildcard_punctuation(self):
        self.assertTrue(parse_public("Tool: spotify!").issues)
        self.assertTrue(parse_public("Entity set: []\n").issues)

    def test_unmodeled_spatial_relation_is_unknown(self):
        self.assertTrue(parse_public("put a book on a desk.").issues)
        self.assertTrue(parse_public("put some book in a desk.").issues)


if __name__ == "__main__":
    unittest.main()
