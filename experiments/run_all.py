"""Run every CPU experiment in order, then rebuild the report.

    python run_all.py              # Logistic Regression (about 10 min on a laptop)
    python run_all.py --xgb        # also XGBoost (pip install xgboost; much slower)

BERT (06_bert.py) needs a GPU and the external set (05) needs collected data;
run those separately.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print(f"\n=== python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xgb", action="store_true")
    a = ap.parse_args()
    run("01_audit.py")
    run("02_clean.py")
    run("03_attacks.py")
    run("04_etld1.py")
    if a.xgb:
        run("02_clean.py", "--models", "lr", "xgb", "--seeds", "1337")
        run("03_attacks.py", "--models", "lr", "xgb", "--attack-seeds", "1337")
    if (HERE.parent / "data" / "external" / "benign.csv").exists():
        run("05_external.py")
    run("make_report.py")


if __name__ == "__main__":
    main()
