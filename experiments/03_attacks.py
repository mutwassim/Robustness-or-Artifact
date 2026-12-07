"""Experiment 3 - Per-class robustness re-analysis (RQ4).

For every attack family and depth, reports per class:
  * phishing recall  - share of mutated phishing URLs still caught (evasion)
  * benign accuracy  - share of mutated benign URLs still called safe
                       (for identity-altering attacks this is the share of
                       lookalike domains accepted as safe)
and the aggregate accuracy the base paper reports.

Attack seed 1337 reproduces the research notebook exactly; seeds 1-4 give the
spread caused by the random choices inside the operators.

    python 03_attacks.py                  # Logistic Regression
    python 03_attacks.py --models lr xgb  # also XGBoost (pip install xgboost)
"""
import argparse
import random

import numpy as np

from common import (MAIN_SEED, SEEDS, TextModel, Timer, available_kinds,
                    load_urls, metrics, save, split)
from attacks import DEPTHS, FAMILIES, IDENTITY, mutate_url  # noqa: E402 (path set by common)

NAMES = {("lr", "original"): "LR original URL", ("lr", "host_only"): "LR host-only",
         ("xgb", "original"): "XGBoost original URL", ("xgb", "host_only"): "XGBoost host-only"}


def run_attacks(models, test, rng):
    """Notebook order: clean, then each family x depth, one shared RNG."""
    y = test["label"].to_numpy()
    conditions = [("clean", 0, test["URL"])]
    for fam in FAMILIES:
        for d in DEPTHS:
            conditions.append((fam, d, test["URL"].map(lambda u: mutate_url(u, fam, d, rng))))
    conditions.append(("template", 1, test["URL"].map(lambda u: mutate_url(u, "template", 1, rng))))
    rows = []
    for fam, d, urls in conditions:
        row = {"family": fam, "depth": d, "identity": IDENTITY.get(fam, "-")}
        for name, m in models.items():
            r = metrics(y, m.predict(urls))
            row[name] = {k: r[k] for k in ("accuracy", "phish_recall", "benign_acc")}
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lr"], choices=["lr", "xgb"])
    ap.add_argument("--attack-seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    kinds = available_kinds(args.models)

    with Timer("Loading data"):
        df = load_urls()
    train, _, test = split(df, MAIN_SEED)

    models = {}
    for kind in kinds:
        for view in ("original", "host_only"):
            with Timer(f"Training {NAMES[(kind, view)]}"):
                models[NAMES[(kind, view)]] = TextModel(kind, view).fit(train["URL"], train["label"])

    runs = {}
    for s in args.attack_seeds:
        with Timer(f"Attacks with seed {s}"):
            runs[s] = run_attacks(models, test, random.Random(s))

    main_rows = runs[MAIN_SEED] if MAIN_SEED in runs else next(iter(runs.values()))
    spread = []
    for i, row in enumerate(main_rows):
        entry = {"family": row["family"], "depth": row["depth"]}
        for name in models:
            for metric in ("accuracy", "phish_recall", "benign_acc"):
                vals = [runs[s][i][name][metric] for s in runs]
                entry[f"{name}|{metric}"] = {"mean": round(float(np.mean(vals)), 4),
                                             "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}
        spread.append(entry)

    y = test["label"].to_numpy()
    save("03_attacks" + ("" if kinds == ["lr"] else "_" + "_".join(kinds)), {
        "models_run": kinds, "split_seed": MAIN_SEED, "attack_seeds": sorted(runs),
        "test_n": int(len(y)), "test_phishing_n": int(y.sum()), "test_benign_n": int((y == 0).sum()),
        "phishing_prevalence": round(float(y.mean()), 4),
        "main": main_rows, "across_attack_seeds": spread,
    })
    for row in main_rows:
        cells = "  ".join(f"{n.split()[1] if n.startswith('LR') else n}: acc={v['accuracy']:.4f} "
                          f"phR={v['phish_recall']:.4f} bA={v['benign_acc']:.4f}"
                          for n, v in row.items() if isinstance(v, dict))
        print(f"  {row['family']:9s} d{row['depth']}  {cells}")


if __name__ == "__main__":
    main()
