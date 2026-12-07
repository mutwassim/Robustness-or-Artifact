"""Experiment 1 - Benchmark audit (RQ2).

* Structural differences between benign and phishing URLs.
* The one-line template rule on the host-disjoint test split, with CIs.
* Single-feature separability of PhiUSIIL's 50 engineered numeric features
  (no training: threshold-free AUROC of each raw feature on its own).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (Timer, add_registered_domain, bootstrap_ci, host_only,
                    load_raw, load_urls, metrics, save, split)


def share(mask, df):
    return {"benign": round(float(mask[df.label == 0].mean()), 4),
            "phishing": round(float(mask[df.label == 1].mean()), 4)}


def main():
    with Timer("Loading data"):
        raw = load_raw()
        df = load_urls()

    structure = {
        "template_https_www_no_path": share(df["template"], df),
        "https_scheme": share(df["URL"].str.startswith("https://"), df),
        "has_path_or_query": share(df["URL"].str.match(r"^[a-z]+://[^/?#]+[/?#].+"), df),
        "starts_with_www": share(df["host"].str.startswith("www."), df),
    }

    # Host label counts after removing 'www' (notebook cell 15A)
    nlab = df["URL"].map(lambda u: len(host_only(u).split("."))).clip(upper=5)
    labels_dist = {int(k): share(nlab == k, df) for k in sorted(nlab.unique())}

    # Real subdomains below the registered domain (notebook cell 16)
    bare = df["URL"].map(host_only)
    dfp, _ = add_registered_domain(df, include_private=True)
    structure["real_subdomain_icann_plus_private_suffixes"] = share(bare != dfp["regdom"], df)
    df, psl_source = add_registered_domain(df)  # ICANN only (tldextract default)
    structure["real_subdomain_icann_suffixes"] = share(bare != df["regdom"], df)

    # Rule baseline on the main host-disjoint test split
    _, _, test = split(df)
    y = test["label"].to_numpy()
    rule = (~test["template"]).astype(int).to_numpy()
    rule_res = {**metrics(y, rule), **bootstrap_ci(y, rule)}

    # Single-feature separability of the 50 numeric features
    with Timer("Single-feature AUROC for every numeric feature"):
        numeric = raw.drop(columns=["label"]).select_dtypes(include=[np.number])
        rows = []
        for col in numeric.columns:
            auc = roc_auc_score(raw["label"], numeric[col])
            rows.append({"feature": col, "auroc": round(float(max(auc, 1 - auc)), 4),
                         "direction": "higher = phishing" if auc >= 0.5 else "lower = phishing"})
        feats = pd.DataFrame(rows).sort_values("auroc", ascending=False)

    usi = raw["URLSimilarityIndex"]
    usi_rule = (usi < 100).astype(int)
    leakage = {
        "n_features": int(len(feats)),
        "n_auroc_ge_0.99": int((feats.auroc >= 0.99).sum()),
        "n_auroc_ge_0.95": int((feats.auroc >= 0.95).sum()),
        "n_auroc_ge_0.90": int((feats.auroc >= 0.90).sum()),
        "top_features": feats.head(15).to_dict("records"),
        "url_similarity_index_rule": {
            "rule": "phishing if URLSimilarityIndex < 100",
            "benign_with_value_100": round(float((usi[raw.label == 0] == 100).mean()), 4),
            "phishing_with_value_100": round(float((usi[raw.label == 1] == 100).mean()), 4),
            **metrics(raw["label"].to_numpy(), usi_rule.to_numpy()),
        },
        "note": "Computed on all raw rows; AUROC of each feature alone, no model.",
    }

    save("01_audit", {
        "rows_raw": int(len(raw)), "rows_dedup": int(len(df)),
        "phishing_share": round(float(df.label.mean()), 4),
        "structure": structure, "host_labels_after_www_removed": labels_dist,
        "registered_domain_source": psl_source,
        "rule_baseline_test": rule_res, "feature_leakage": leakage,
    })
    print(f"  Template share: {structure['template_https_www_no_path']}")
    print(f"  Rule on test: acc={rule_res['accuracy']} {rule_res['accuracy_ci']}")
    print(f"  Features with single-feature AUROC >= 0.99: {leakage['n_auroc_ge_0.99']}/50")


if __name__ == "__main__":
    main()
