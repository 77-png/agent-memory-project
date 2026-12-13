"""Thin validate/generate CLI for ALFWorld formal authorization."""
import argparse,hashlib,json
from pathlib import Path
from .alfworld_formal_authorization import generate_authorization,validate_pre_authorization
from .alfworld_formal_evaluation import FormalTaskAccessPolicy

def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('validate-only','generate'),required=True);p.add_argument('--source',required=True);p.add_argument('--source-sha256',required=True)
 p.add_argument('--held-out-manifest',required=True);p.add_argument('--held-out-manifest-sha256',required=True);p.add_argument('--repo-root',default='.')
 p.add_argument('--approval-file');p.add_argument('--manifest-out');p.add_argument('--record-out');p.add_argument('--diff-out');a=p.parse_args(argv)
 policy=FormalTaskAccessPolicy(a.held_out_manifest,a.held_out_manifest_sha256)
 if a.mode=='validate-only':validate_pre_authorization(a.source,a.source_sha256,policy,a.repo_root);print(json.dumps({'status':'PASS','authorization_generated':False}));return 0
 for x in (a.approval_file,a.manifest_out,a.record_out,a.diff_out):
  if not x:raise ValueError('Generate arguments incomplete')
 raw=Path(a.approval_file).read_bytes();text=raw.decode('utf-8-sig')
 result=generate_authorization(source_path=a.source,expected_source_sha256=a.source_sha256,policy=policy,
  manifest_path=a.manifest_out,record_path=a.record_out,diff_path=a.diff_out,authorized_at='USER_APPROVED',
  authorization_source=text,authorization_source_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),repo_root=a.repo_root)
 print(json.dumps(result));return 0
if __name__=='__main__':raise SystemExit(main())
