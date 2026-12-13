"""CLI for the Stage B Basic Strategy single-use authorization contract."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from csem.schema import require
from .alfworld_authorization_cli import _validate_authorization_text
from .alfworld_basic_strategy_authorization import generate_authorization, validate_generation_request
from .alfworld_production_runner import TaskAccessPolicy


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--mode", choices=("validate-only", "dry-run", "authorize"), required=True)
    value.add_argument("--source-manifest", required=True)
    value.add_argument("--expected-source-sha256", required=True)
    value.add_argument("--held-out-manifest", default="configs/alfworld_held_out_freeze_v1.json")
    value.add_argument("--exposure-ledger", default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    value.add_argument("--authorized-manifest")
    value.add_argument("--authorization-record")
    value.add_argument("--field-diff")
    value.add_argument("--authorized-at")
    value.add_argument("--authorization-source-file")
    value.add_argument("--expected-authorization-source-sha256")
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    outputs = (args.authorized_manifest, args.authorization_record, args.field_diff)
    inert = tuple(args.source_manifest + suffix for suffix in
                  (".validate.manifest", ".validate.record", ".validate.diff"))
    if args.mode == "validate-only":
        require(not any(outputs) and args.authorized_at is None
                and args.authorization_source_file is None, "validate-only fields forbidden")
        validate_generation_request(source_path=args.source_manifest,
            expected_source_sha256=args.expected_source_sha256, policy=policy,
            manifest_path=inert[0], record_path=inert[1], diff_path=inert[2])
        print(json.dumps({"status": "PASS", "provider_constructed": False,
                          "authorization_generated": False, "authorization_consumed": False}))
        return 0
    require(all(outputs), "dry-run/authorize require output paths")
    if args.mode == "dry-run":
        require(args.authorized_at is None and args.authorization_source_file is None,
                "dry-run authorization provenance forbidden")
        validate_generation_request(source_path=args.source_manifest,
            expected_source_sha256=args.expected_source_sha256, policy=policy,
            manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2])
        print(json.dumps({"status": "PASS", "outputs_created": False,
                          "provider_constructed": False, "authorization_generated": False}))
        return 0
    require(bool(args.authorized_at) and bool(args.authorization_source_file)
            and bool(args.expected_authorization_source_sha256), "authorize provenance incomplete")
    source, _, _ = validate_generation_request(source_path=args.source_manifest,
        expected_source_sha256=args.expected_source_sha256, policy=policy,
        manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2])
    raw = Path(args.authorization_source_file).read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    require(raw_sha == args.expected_authorization_source_sha256,
            "Authorization source file SHA256 mismatch")
    text = raw.decode("utf-8")
    require(text.encode("utf-8") == raw and args.expected_source_sha256 in text,
            "Authorization source UTF-8/Manifest binding mismatch")
    _validate_authorization_text(text, source)
    result = generate_authorization(source_path=args.source_manifest,
        expected_source_sha256=args.expected_source_sha256, policy=policy,
        manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2],
        authorized_at=args.authorized_at, authorization_source=text,
        authorization_source_sha256=raw_sha)
    print(json.dumps({"status": "AUTHORIZATION_GENERATED", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
