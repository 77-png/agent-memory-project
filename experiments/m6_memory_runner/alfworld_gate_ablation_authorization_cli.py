"""Thin CLI for ALFWorld Gate-ablation authorization (never executes a run)."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from csem.schema import require
from .alfworld_gate_ablation_authorization import generate_authorization, validate_generation_request
from .alfworld_production_runner import TaskAccessPolicy


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("validate-only", "dry-run", "authorize"), required=True)
    p.add_argument("--source-manifest", required=True); p.add_argument("--expected-source-sha256", required=True)
    p.add_argument("--held-out-manifest", default="configs/alfworld_held_out_freeze_v1.json")
    p.add_argument("--exposure-ledger", default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    p.add_argument("--authorized-manifest"); p.add_argument("--authorization-record"); p.add_argument("--field-diff")
    p.add_argument("--authorized-at"); p.add_argument("--authorization-source-file")
    p.add_argument("--expected-authorization-source-sha256")
    return p


def main(argv=None):
    args = parser().parse_args(argv); policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    outputs = (args.authorized_manifest, args.authorization_record, args.field_diff)
    inert = tuple(str(args.source_manifest) + suffix for suffix in (".validate.manifest", ".validate.record", ".validate.diff"))
    if args.mode == "validate-only":
        require(not any(outputs) and args.authorization_source_file is None, "validate-only output drift")
        validate_generation_request(source_path=args.source_manifest, expected_source_sha256=args.expected_source_sha256,
            policy=policy, manifest_path=inert[0], record_path=inert[1], diff_path=inert[2])
        print(json.dumps({"status":"PASS","authorization_generated":False,"provider_constructed":False})); return 0
    require(all(outputs), "dry-run/authorize output paths required")
    if args.mode == "dry-run":
        require(args.authorization_source_file is None, "dry-run cannot accept approval")
        validate_generation_request(source_path=args.source_manifest, expected_source_sha256=args.expected_source_sha256,
            policy=policy, manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2])
        print(json.dumps({"status":"PASS","authorization_generated":False,"outputs_created":False})); return 0
    require(bool(args.authorized_at) and bool(args.authorization_source_file)
            and bool(args.expected_authorization_source_sha256), "authorize provenance incomplete")
    raw = Path(args.authorization_source_file).read_bytes(); digest = hashlib.sha256(raw).hexdigest()
    require(digest == args.expected_authorization_source_sha256, "Approval UTF-8 SHA256 mismatch")
    text = raw.decode("utf-8"); require(text.encode("utf-8") == raw, "Approval is not strict UTF-8")
    require(args.expected_source_sha256 in text and "$0.05" in text and "$1.50" in text and "$3.00" in text,
            "Approval omits Manifest hash or budget literals")
    result = generate_authorization(source_path=args.source_manifest,
        expected_source_sha256=args.expected_source_sha256, policy=policy,
        manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2],
        authorized_at=args.authorized_at, authorization_source=text, authorization_source_sha256=digest)
    print(json.dumps({"status":"AUTHORIZATION_GENERATED","authorization_consumed":False,**result})); return 0


if __name__ == "__main__": raise SystemExit(main())
