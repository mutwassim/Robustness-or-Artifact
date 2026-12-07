"""Experiment 5 - External, debiased evaluation (RQ5).

Trains on the PhiUSIIL host-disjoint training split, then tests on an external
set whose benign URLs have realistic structure (paths, subdomains, http and
https) and whose phishing URLs were collected after PhiUSIIL. Because benign
URLs here do have paths, all six of the base paper's attack families, plus
template mimicry, can be evaluated fairly.

Input: data/external/benign.csv and data/external/phishing.csv, one column
"URL" each. Build them with collect_external.py, or supply your own.

    python 05_external.py
    python 05_external.py --models lr xgb
"""
import argparse
import random
import sys

import pandas as pd

from common import (MAIN_SEED, ROOT, TextModel, Timer, available_kinds,
                    bootstrap_ci, load_urls, metrics, save, split)
from attacks import (DEPTHS, FAMILIES, IDENTITY, PATH_FAMILIES,  # noqa: E402
                     TEMPLATE_REGEX, mutate_url)
from url_utils import normalize_url  # noqa: E402

EXT = ROOT / "data" / "external"
NAMES = {("lr", "original"): "LR original URL", ("lr", "host_only"): "LR host-only",
         ("xgb", "original"): "XGBoost original URL", ("xgb", "host_only"): "XGBoost host-only"}


def load_external():
    frames = []
    for name, label in (("benign.csv", 0), ("phishing.csv", 1)):
        path = EXT / name
        if not path.exists():
            sys.exit(f"Missing {path.relative_to(ROOT)}. Run collect_external.py first.")
        f = pd.read_csv(path)[["URL"]].dropna()
        f["label"] = label
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["URL"] = df["URL"].map(normalize_url)
    df = df.drop_duplicates(subset="URL").reset_index(drop=True)
    df["template"] = df["URL"].str.match(TEMPLATE_REGEX)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lr"], choices=["lr", "xgb"])
    args = ap.parse_args()
    kinds = available_kinds(args.models)

    ext = load_external()
    y = ext["label"].to_numpy()
    phiusiil = load_urls()
    train, _, _ = split(phiusiil, MAIN_SEED)
    # Drop external URLs whose host appears in PhiUSIIL training data
    seen = set(train["host"])
    ext_host = ext["URL"].str.extract(r"^[a-z]+://([^/?#:]+)")[0].fillna("")
    overlap = int(ext_host.isin(seen).sum())
    keep = ~ext_host.isin(seen)
    ext, y = ext[keep].reset_index(drop=True), y[keep.to_numpy()]

    models = {}
    for kind in kinds:
        for view in ("original", "host_only"):
            with Timer(f"Training {NAMES[(kind, view)]} on PhiUSIIL"):
                models[NAMES[(kind, view)]] = TextModel(kind, view).fit(train["URL"], train["label"])

    rule = (~ext["template"]).astype(int).to_numpy()
    clean = {"Template rule": {**metrics(y, rule), **bootstrap_ci(y, rule)}}
    for name, m in models.items():
        score = m.proba(ext["URL"])
        pred = (score >= 0.5).astype(int)
        clean[name] = {**metrics(y, pred, score), **bootstrap_ci(y, pred, score)}

    rng = random.Random(MAIN_SEED)
    rows = []
    for fam in FAMILIES + PATH_FAMILIES:
        for d in DEPTHS:
            urls = ext["URL"].map(lambda u: mutate_url(u, fam, d, rng))
            row = {"family": fam, "depth": d, "identity": IDENTITY[fam]}
            for name, m in models.items():
                r = metrics(y, m.predict(urls))
                row[name] = {k: r[k] for k in ("accuracy", "phish_recall", "benign_acc")}
            rows.append(row)
    urls = ext["URL"].map(lambda u: mutate_url(u, "template", 1, rng))
    row = {"family": "template", "depth": 1, "identity": "preserving"}
    for name, m in models.items():
        r = metrics(y, m.predict(urls))
        row[name] = {k: r[k] for k in ("accuracy", "phish_recall", "benign_acc")}
    rows.append(row)

    save("05_external" + ("" if kinds == ["lr"] else "_" + "_".join(kinds)), {
        "models_run": kinds,
        "external_n": int(len(ext)), "external_phishing_n": int(y.sum()), "external_benign_n": int((y == 0).sum()),
        "dropped_hosts_seen_in_training": overlap,
        "benign_template_share": round(float(ext.loc[ext.label == 0, "template"].mean()), 4),
        "clean": clean, "attacks": rows,
    })
    for n, r in clean.items():
        print(f"  {n:22s} acc={r['accuracy']} phR={r['phish_recall']} bA={r['benign_acc']}")


if __name__ == "__main__":
    main()
