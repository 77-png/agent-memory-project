"""Rebuild results, figures, summary macros and the submission PDF. Never runs experiments."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--tex-bin", type=Path, help="Directory containing pdflatex and bibtex")
args = parser.parse_args()
def executable(name):
    if args.tex_bin:
        return str(args.tex_bin / (name + (".exe" if sys.platform=="win32" else "")))
    return shutil.which(name) or name
def invoke(*cmd):
    subprocess.run(cmd,cwd=PAPER,check=True)
invoke(sys.executable,"-B",str(PAPER/"scripts"/"update_results.py"))
invoke(sys.executable,"-B",str(PAPER/"scripts"/"import_webshop_prefix.py"))
latex = (executable("pdflatex"),"-interaction=nonstopmode","-halt-on-error","-jobname=final_report","main.tex")
invoke(*latex)
invoke(executable("bibtex"),"final_report")
invoke(*latex)
invoke(*latex)
log=(PAPER/"final_report.log").read_text(errors="replace")
for word in ("Overfull","undefined references","undefined citations","Rerun to get cross-references"):
    if word in log:
        raise RuntimeError("Final PDF review required: "+word)
