"""Thin CLI for the existing ALFWorld one-time authorization generator.

Validation and dry-run modes are strictly side-effect free.  ``authorize``
only creates grant artifacts; it never consumes a grant or starts execution.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re

from csem.schema import require
from .alfworld_authorization import generate_authorization, validate_generation_request
from .alfworld_production_runner import TaskAccessPolicy


def _money_literal(value, field):
    try:
        amount = Decimal(str(value)).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"Invalid {field} budget") from error
    require(amount >= 0, f"Invalid {field} budget")
    return f"${amount:.2f}"


def _validate_authorization_text(authorization_source, source):
    require(source.get("manifest_sha256_for_approval") in (None, ""),
            "Unexpected alternate approval hash field")
    limits = source.get("limits") or {}
    required = {
        "task": _money_literal(limits.get("usd_per_task"), "task"),
        "method": _money_literal(limits.get("usd_per_method"), "method"),
        "global": _money_literal(limits.get("usd_experiment"), "global"),
    }
    for level, literal in required.items():
        pattern = rf"(?<![\d.]){re.escape(literal)}(?!\d)"
        require(re.search(pattern, authorization_source) is not None,
                f"Authorization source omits literal {level} cost limit {literal}")
    return required


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate-only", "dry-run", "authorize"),
                        required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--held-out-manifest",
                        default="configs/alfworld_held_out_freeze_v1.json")
    parser.add_argument("--exposure-ledger",
                        default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    parser.add_argument("--authorized-manifest")
    parser.add_argument("--authorization-record")
    parser.add_argument("--field-diff")
    parser.add_argument("--authorized-at")
    parser.add_argument("--authorization-source")
    parser.add_argument("--authorization-source-file")
    parser.add_argument("--expected-authorization-source-sha256")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    output_paths = (args.authorized_manifest, args.authorization_record, args.field_diff)
    if args.mode == "validate-only":
        require(not any(output_paths) and args.authorized_at is None
                and args.authorization_source is None and args.authorization_source_file is None
                and args.expected_authorization_source_sha256 is None,
                "validate-only does not accept authorization output fields")
        # Use inert distinct sentinels solely to exercise the shared validator;
        # they are checked but never created.
        validate_generation_request(source_path=args.source_manifest,
            expected_source_sha256=args.expected_source_sha256, policy=policy,
            manifest_path=args.source_manifest + ".validate.manifest",
            record_path=args.source_manifest + ".validate.record",
            diff_path=args.source_manifest + ".validate.diff")
        print(json.dumps({"status": "PASS", "mode": args.mode,
            "authorization_generated": False, "authorization_consumed": False,
            "provider_constructed": False}, sort_keys=True))
        return 0
    require(all(output_paths), "dry-run/authorize require all three output paths")
    if args.mode == "dry-run":
        require(args.authorized_at is None and args.authorization_source is None
                and args.authorization_source_file is None
                and args.expected_authorization_source_sha256 is None,
                "dry-run cannot accept authorization provenance")
        validate_generation_request(source_path=args.source_manifest,
            expected_source_sha256=args.expected_source_sha256, policy=policy,
            manifest_path=args.authorized_manifest, record_path=args.authorization_record,
            diff_path=args.field_diff)
        print(json.dumps({"status": "PASS", "mode": args.mode,
            "authorization_generated": False, "authorization_consumed": False,
            "provider_constructed": False, "outputs_created": False}, sort_keys=True))
        return 0
    require(bool(args.authorized_at), "authorize requires timestamp")
    require(bool(args.authorization_source) != bool(args.authorization_source_file),
            "authorize requires exactly one authorization source input")
    # Reuse the exact pre-generation validator before interpreting approval
    # text. This is side-effect free and guarantees budget literals come from
    # the already hash-checked source contract.
    source, _, _ = validate_generation_request(source_path=args.source_manifest,
        expected_source_sha256=args.expected_source_sha256, policy=policy,
        manifest_path=args.authorized_manifest, record_path=args.authorization_record,
        diff_path=args.field_diff)
    source_sha256 = None
    if args.authorization_source_file:
        require(bool(args.expected_authorization_source_sha256),
                "Authorization source file requires expected SHA256")
        raw_source = Path(args.authorization_source_file).read_bytes()
        source_sha256 = hashlib.sha256(raw_source).hexdigest()
        require(source_sha256 == args.expected_authorization_source_sha256,
                "Authorization source file SHA256 mismatch")
        try:
            authorization_source = raw_source.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Authorization source file is not strict UTF-8") from error
        require(authorization_source.encode("utf-8") == raw_source,
                "Authorization source UTF-8 bytes are not round-trippable")
        require(args.expected_source_sha256 in authorization_source,
                "Authorization source omits approved Manifest SHA256")
    else:
        authorization_source = args.authorization_source
        require(args.expected_source_sha256 in authorization_source,
                "Authorization source omits approved Manifest SHA256")
    _validate_authorization_text(authorization_source, source)
    result = generate_authorization(source_path=args.source_manifest,
        expected_source_sha256=args.expected_source_sha256, policy=policy,
        manifest_path=args.authorized_manifest, record_path=args.authorization_record,
        diff_path=args.field_diff, authorized_at=args.authorized_at,
        authorization_source=authorization_source,
        authorization_source_sha256=source_sha256)
    if args.authorization_source_file:
        record = json.loads(Path(result["record"]).read_text(encoding="utf-8"))
        require(record.get("authorization_source") == authorization_source
                and record.get("authorization_source_sha256") == source_sha256
                and record.get("authorization_source_utf8_bytes") == len(raw_source),
                "Authorization record source round-trip mismatch")
    print(json.dumps({"status": "AUTHORIZATION_GENERATED",
        "authorization_consumed": False, "provider_constructed": False, **result},
        sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
