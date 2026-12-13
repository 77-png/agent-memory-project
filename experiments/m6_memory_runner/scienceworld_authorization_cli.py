"""Thin UTF-8-file CLI over the tested ScienceWorld authorization primitive."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path

from .scienceworld_authorization import generate_authorization,validate_pre_authorization


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("validate-only","generate"),required=True)
    parser.add_argument("--source-manifest",required=True)
    parser.add_argument("--expected-source-sha256",required=True)
    parser.add_argument("--authorized-manifest")
    parser.add_argument("--authorization-record")
    parser.add_argument("--approval-file")
    args=parser.parse_args(argv)
    source=validate_pre_authorization(args.source_manifest,args.expected_source_sha256)
    if args.mode=="validate-only":
        print(json.dumps({"status":"PASS","authorization_generated":False,
                          "authorization_consumed":False,"provider_constructed":False}))
        return 0
    if not (args.authorized_manifest and args.authorization_record):
        parser.error("generate requires authorized manifest and record")
    if source.get('schema_version')=='scienceworld-conductivity-two-task-v1':
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            parser.error('two-task generation requires a user-controlled interactive terminal')
        phrase=(f'APPROVE {args.expected_source_sha256} test-conductivity:450 test-conductivity:451 '
                '40 calls/task $1.50/task $3.00/global')
        approval=input('Review the manifest and limits; type exactly:\n'+phrase+'\n')
        if approval!=phrase:parser.error('manual approval does not match')
        approval_bytes=approval.encode('utf-8')
    else:
        if not args.approval_file:parser.error('generate requires an approval file')
        approval_bytes=Path(args.approval_file).read_bytes()
        approval=approval_bytes.decode("utf-8")
    approval_sha=hashlib.sha256(approval_bytes).hexdigest()
    authorization_id,manifest_sha=generate_authorization(
        source_path=args.source_manifest,expected_sha256=args.expected_source_sha256,
        manifest_path=args.authorized_manifest,record_path=args.authorization_record,
        approval=approval,approval_sha256=approval_sha)
    print(json.dumps({"status":"AUTHORIZATION_GENERATED","authorization_id":authorization_id,
                      "authorized_manifest_sha256":manifest_sha,"approval_sha256":approval_sha}))
    return 0


if __name__=="__main__":raise SystemExit(main())
