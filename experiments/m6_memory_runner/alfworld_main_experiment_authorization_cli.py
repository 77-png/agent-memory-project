"""Side-effect-free preview and single-use grant CLI for the ALFWorld Main Experiment."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from csem.schema import require
from .alfworld_authorization_cli import _validate_authorization_text
from .alfworld_main_experiment_authorization import generate_authorization, validate_generation_request
from .alfworld_production_runner import TaskAccessPolicy


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("validate-only","dry-run","authorize"),required=True)
    p.add_argument("--source-manifest",required=True);p.add_argument("--expected-source-sha256",required=True)
    p.add_argument("--held-out-manifest",default="configs/alfworld_held_out_freeze_v1.json")
    p.add_argument("--exposure-ledger",default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    p.add_argument("--authorized-manifest");p.add_argument("--authorization-record");p.add_argument("--field-diff")
    p.add_argument("--authorized-at");p.add_argument("--authorization-source-file")
    p.add_argument("--expected-authorization-source-sha256")
    a=p.parse_args(argv);policy=TaskAccessPolicy(a.held_out_manifest,a.exposure_ledger)
    outputs=(a.authorized_manifest,a.authorization_record,a.field_diff)
    if a.mode=="validate-only":
        require(not any(outputs) and a.authorized_at is None and a.authorization_source_file is None,
                "validate-only fields forbidden")
        inert=tuple(a.source_manifest+x for x in (".validate.manifest",".validate.record",".validate.diff"))
        validate_generation_request(source_path=a.source_manifest,expected_source_sha256=a.expected_source_sha256,
            policy=policy,manifest_path=inert[0],record_path=inert[1],diff_path=inert[2])
        print(json.dumps({"status":"PASS","provider_constructed":False,"authorization_generated":False}));return 0
    require(all(outputs),"dry-run/authorize require output paths")
    if a.mode=="dry-run":
        require(a.authorized_at is None and a.authorization_source_file is None,"dry-run provenance forbidden")
        validate_generation_request(source_path=a.source_manifest,expected_source_sha256=a.expected_source_sha256,
            policy=policy,manifest_path=outputs[0],record_path=outputs[1],diff_path=outputs[2])
        print(json.dumps({"status":"PASS","outputs_created":False,"provider_constructed":False}));return 0
    require(bool(a.authorized_at) and bool(a.authorization_source_file)
            and bool(a.expected_authorization_source_sha256),"authorize provenance incomplete")
    source,_,_=validate_generation_request(source_path=a.source_manifest,
        expected_source_sha256=a.expected_source_sha256,policy=policy,
        manifest_path=outputs[0],record_path=outputs[1],diff_path=outputs[2])
    raw=Path(a.authorization_source_file).read_bytes(); raw_sha=hashlib.sha256(raw).hexdigest()
    require(raw_sha==a.expected_authorization_source_sha256,"Authorization source SHA256 mismatch")
    text=raw.decode("utf-8");require(text.encode("utf-8")==raw and a.expected_source_sha256 in text,
                                      "Authorization source binding mismatch")
    _validate_authorization_text(text,source)
    result=generate_authorization(source_path=a.source_manifest,expected_source_sha256=a.expected_source_sha256,
        policy=policy,manifest_path=outputs[0],record_path=outputs[1],diff_path=outputs[2],
        authorized_at=a.authorized_at,authorization_source=text,authorization_source_sha256=raw_sha)
    print(json.dumps({"status":"AUTHORIZATION_GENERATED",**result},sort_keys=True));return 0


if __name__=="__main__": raise SystemExit(main())
