"""CI check: recompute the headline numbers and compare them with results/.

Fails (exit 1) if any number differs from the committed results by more than
the tolerance, so a change to data loading, splitting, the model or the
attacks cannot silently change the paper's results. About 1 minute.
"""
import json
import random
import sys

from common import RESULTS, TextModel, Timer, load_urls, metrics, split
from attacks import mutate_url  # noqa: E402

TOL = 0.0005


def main():
    clean = json.loads((RESULTS / "02_clean.json").read_text(encoding="utf-8"))["main"]
    audit = json.loads((RESULTS / "01_audit.json").read_text(encoding="utf-8"))
    attacks = json.loads((RESULTS / "03_attacks.json").read_text(encoding="utf-8"))["main"]

    with Timer("Recomputing"):
        df = load_urls()
        train, _, test = split(df)
        y = test["label"].to_numpy()
        rule = (~test["template"]).astype(int).to_numpy()
        lr = TextModel("lr", "original").fit(train["URL"], train["label"])
        mimic = test["URL"].map(lambda u: mutate_url(u, "template", 1, random.Random(0)))
        got = {
            "rows_dedup": len(df),
            "template_share_benign": float(df.loc[df.label == 0, "template"].mean()),
            "template_share_phishing": float(df.loc[df.label == 1, "template"].mean()),
            "rule_accuracy": metrics(y, rule)["accuracy"],
            "lr_accuracy": metrics(y, lr.predict(test["URL"]))["accuracy"],
            "lr_template_attack_phish_recall": float(lr.predict(mimic)[y == 1].mean()),
        }
    want = {
        "rows_dedup": audit["rows_dedup"],
        "template_share_benign": audit["structure"]["template_https_www_no_path"]["benign"],
        "template_share_phishing": audit["structure"]["template_https_www_no_path"]["phishing"],
        "rule_accuracy": clean["models"]["Template rule"]["accuracy"],
        "lr_accuracy": clean["models"]["LR original URL"]["accuracy"],
        "lr_template_attack_phish_recall": next(r for r in attacks if r["family"] == "template")["LR original URL"]["phish_recall"],
    }
    failed = False
    for k, w in want.items():
        ok = abs(got[k] - w) <= (0 if k == "rows_dedup" else TOL)
        failed |= not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {k}: expected {w}, got {round(got[k], 4)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
