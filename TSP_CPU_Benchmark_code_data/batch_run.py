"""Serial multi-instance orchestration (never launches benchmark jobs concurrently)."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STAGES=("check", "calibrate", "tune", "final", "report")

def main():
    ap=argparse.ArgumentParser(description="Run instances and stages serially, without concurrent benchmark jobs")
    ap.add_argument("--instances",nargs="+",required=True,help="Instance names, e.g. bays29 att48")
    ap.add_argument("--stages",nargs="+",default=["check","calibrate","tune","final"],choices=STAGES)
    ap.add_argument("--config",default=str(ROOT/"config.json"))
    ap.add_argument("--budget",type=int,default=None)
    a=ap.parse_args()
    for instance in a.instances:
        for stage in a.stages:
            cmd=[sys.executable,str(ROOT/"benchmark.py"),"--config",str(Path(a.config).expanduser().resolve()),"--stage",stage,"--instance",instance]
            if a.budget is not None:cmd.extend(["--budget",str(a.budget)])
            print("\n"+"="*75,flush=True)
            print(f"instance={instance} stage={stage} (one process at a time)",flush=True)
            subprocess.run(cmd,cwd=str(ROOT),check=True)
    print("All requested jobs completed.")

if __name__=="__main__":main()
