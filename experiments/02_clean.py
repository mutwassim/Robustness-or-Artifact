"""Experiment 2 - Clean test results with statistics (RQ1, RQ3).

Main split (seed 1337): template rule vs. trained models on the original URL
and on the template-neutral host-only view, with bootstrap 95% CIs, exact
McNemar tests and Wilson CIs for the hard-phishing subset. Then the same
comparison over five split seeds (mean and standard deviation).

    python 02_clean.py                    # Logistic Regression
    python 02_clean.py --models lr xgb    # also XGBoost (pip install xgboost)
"""
import argparse

import numpy as np

from common import (MAIN_SEED, SEEDS, TextModel, Timer, available_kinds,
                    bootstrap_ci, load_urls, mcnemar, metrics, save, split,
                    wilson)

NAMES = {("lr", "original"): "LR original URL", ("lr", "host_only"): "LR host-only",
         ("xgb", "original"): "XGBoost original URL", ("xgb", "host_only"): "XGBoost host-only"}


def evaluate_seed(df, seed, kinds, with_stats):
    train, _, test = split(df, seed)
    y = test["label"].to_numpy()
    rule = (~test["template"]).astype(int).to_numpy()
    hard = ((test["label"] == 1) & test["template"]).to_numpy()  # phishing that looks benign

    out = {"split_sizes": [len(train), len(df) - len(train) - len(test), len(test)],
           "hard_phishing_n": int(hard.sum()), "models": {}}

    def record(name, pred, score=None):
        res = metrics(y, pred, score)
        k = int(pred[hard].sum())
        res["hard_phish_recall"] = round(k / hard.sum(), 4) if hard.sum() else None
        if with_stats:
            res.update(bootstrap_ci(y, pred, score))
            res["hard_phish_recall_ci"] = wilson(k, int(hard.sum()))
        out["models"][name] = res
        return pred

    preds = {"Template rule": record("Template rule", rule)}
    for kind in kinds:
        for view in ("original", "host_only"):
            name = NAMES[(kind, view)]
            with Timer(f"  seed {seed}: {name}"):
                m = TextModel(kind, view, seed).fit(train["URL"], train["label"])
                score = m.proba(test["URL"])
                preds[name] = record(name, (score >= 0.5).astype(int), score)

    if with_stats:
        out["mcnemar"] = {f"Template rule vs {n}": mcnemar(y, rule, p)
                          for n, p in preds.items() if n != "Template rule"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lr"], choices=["lr", "xgb"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    kinds = available_kinds(args.models)

    with Timer("Loading data"):
        df = load_urls()

    main_res = evaluate_seed(df, MAIN_SEED, kinds, with_stats=True)

    per_seed = {MAIN_SEED: main_res}
    for seed in args.seeds:
        if seed != MAIN_SEED:
            per_seed[seed] = evaluate_seed(df, seed, kinds, with_stats=False)

    summary = {}
    for name in main_res["models"]:
        summary[name] = {}
        for metric in ("accuracy", "f1", "auroc", "phish_recall", "benign_acc", "hard_phish_recall"):
            vals = [r["models"][name].get(metric) for r in per_seed.values()]
            vals = [v for v in vals if v is not None]
            if vals:
                summary[name][metric] = {"mean": round(float(np.mean(vals)), 4),
                                         "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}

    save("02_clean" + ("" if kinds == ["lr"] else "_" + "_".join(kinds)), {
        "models_run": kinds, "main_seed": MAIN_SEED, "seeds": sorted(per_seed),
        "main": main_res, "across_seeds": summary,
        "per_seed": {str(s): {n: {k: r["models"][n][k] for k in ("accuracy", "f1", "auroc") if k in r["models"][n]}
                              for n in r["models"]} for s, r in per_seed.items()},
    })
    for name, r in main_res["models"].items():
        print(f"  {name:22s} acc={r['accuracy']} {r.get('accuracy_ci')}  hard={r['hard_phish_recall']}")


if __name__ == "__main__":
    main()
