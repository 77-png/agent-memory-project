"""Offline preflight CLI. It intentionally has no real benchmark mode."""
import argparse
import json
from pathlib import Path

from csem.appworld_adapter import METHODS
from .runner import M6Runner, RunnerConfig


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--mock-preflight",action="store_true",required=True)
    p.add_argument("--task-id",default="mock_task")
    p.add_argument("--instruction",default="Download all the songs from my Spotify song library that I have liked.")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    runner=M6Runner("m6-smoke-preflight",RunnerConfig(a.method))
    result=runner.run_task(a.task_id,a.instruction)
    payload=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if a.output: a.output.write_text(payload,encoding="utf-8")
    else: print(payload)

if __name__=="__main__": main()
