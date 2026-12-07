"""Experiment 4 - Registered-domain (eTLD+1) leakage check.

1. Counts registered domains shared between the host-disjoint splits (the
   base paper reports 1,359 / 1,387 / 700 for train-val / train-test / val-test).
2. Re-runs the main comparison on a split that is disjoint by registered
   domain, so no site appears in both training and test data.

Needs tldextract (pip install tldextract) or PSL_FILE pointing to a
public_suffix_list.dat file.
"""
import random

from common import (MAIN_SEED, TextModel, Timer, add_registered_domain,
                    bootstrap_ci, load_urls, mcnemar, metrics, save, split,
                    wilson)
from attacks import mutate_url  # noqa: E402 (path set by common)


def evaluate(train, test, label):
    y = test["label"].to_numpy()
    hard = ((test["label"] == 1) & test["template"]).to_numpy()
    rule = (~test["template"]).astype(int).to_numpy()
    out = {"split_sizes": [len(train), len(test)], "hard_phishing_n": int(hard.sum()), "models": {}}
    preds = {"Template rule": rule}
    out["models"]["Template rule"] = {**metrics(y, rule), **bootstrap_ci(y, rule)}
    for view, name in (("original", "LR original URL"), ("host_only", "LR host-only")):
        with Timer(f"  {label}: {name}"):
            m = TextModel("lr", view).fit(train["URL"], train["label"])
            score = m.proba(test["URL"])
            pred = (score >= 0.5).astype(int)
            k = int(pred[hard].sum())
            mimic = test["URL"].map(lambda u: mutate_url(u, "template", 1, random.Random(0)))
            out["models"][name] = {
                **metrics(y, pred, score), **bootstrap_ci(y, pred, score),
                "hard_phish_recall": round(k / hard.sum(), 4) if hard.sum() else None,
                "hard_phish_recall_ci": wilson(k, int(hard.sum())),
                "template_attack_phish_recall": round(float(m.predict(mimic)[y == 1].mean()), 4),
            }
            preds[name] = pred
    out["mcnemar_rule_vs_lr_original"] = mcnemar(y, rule, preds["LR original URL"])
    return out


def main():
    with Timer("Loading data and registered domains"):
        df, source = add_registered_domain(load_urls())

    train, val, test = split(df, MAIN_SEED, group_col="host")
    sets = {"train": set(train.regdom), "val": set(val.regdom), "test": set(test.regdom)}
    overlap = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
        "test_urls_with_regdom_seen_in_train": int(test.regdom.isin(sets["train"]).sum()),
        "base_paper_reported": {"train_val": 1359, "train_test": 1387, "val_test": 700},
    }

    host_split = evaluate(train, test, "host-disjoint")
    rtrain, rval, rtest = split(df, MAIN_SEED, group_col="regdom")
    assert not (set(rtrain.regdom) & set(rtest.regdom)), "registered-domain leak"
    regdom_split = evaluate(rtrain, rtest, "registered-domain-disjoint")

    save("04_etld1", {"registered_domain_source": source, "unique_registered_domains": int(df.regdom.nunique()),
                      "host_split_overlap": overlap, "host_disjoint": host_split,
                      "registered_domain_disjoint": regdom_split})
    print(f"  Shared registered domains (host split): {overlap}")
    for label, res in (("host", host_split), ("regdom", regdom_split)):
        for n, r in res["models"].items():
            print(f"  {label:6s} {n:16s} acc={r['accuracy']} {r['accuracy_ci']}")


if __name__ == "__main__":
    main()
