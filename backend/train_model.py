from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import argparse

from url_utils import host_only_frame, normalize_url, normalize_frame

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "backend" / "models"
BUNDLES = {
    # The original-URL model reproduced from the base paper (learns the template)
    "original": ("model_bundle.joblib", "Original URL (char TF-IDF + LR)"),
    # Template-neutral model: host only, every 'www' label removed
    "host_only": ("host_only_bundle.joblib", "Template-neutral host-only (char TF-IDF + LR)"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=list(BUNDLES), help="train just one of the two bundles")
args = ap.parse_args()

# 1. Load and flip labels (1 = phishing), exactly as in the notebook
local_csv = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
if local_csv.exists():
    print(f"Loading {local_csv.relative_to(ROOT)}...")
    raw = pd.read_csv(local_csv, encoding="utf-8-sig")
    df = raw[["URL"]].copy()
    df["label"] = 1 - raw["label"].astype(int).values
else:
    print("Downloading PhiUSIIL dataset (UCI id 967)...")
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=967)
    df = data.data.features[["URL"]].copy()
    df["label"] = 1 - data.data.targets["label"].values
df["URL"] = df["URL"].map(normalize_url)
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
df["host"] = df["URL"].map(lambda u: urlsplit(u).hostname or "")
print("Rows:", len(df), "| Phishing share:", round(df["label"].mean(), 4))

# 2. Same host-disjoint split as the notebook
gss = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=1337)
train_idx, rest_idx = next(gss.split(df, groups=df["host"]))
rest = df.iloc[rest_idx]
gss = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=1337)
val_i, test_i = next(gss.split(rest, groups=rest["host"]))
train, val, test = df.iloc[train_idx], rest.iloc[val_i], rest.iloc[test_i]
print("Split sizes (train, val, test):", len(train), len(val), len(test))

# 3. One pipeline per view: clean URL -> [host only] -> char TF-IDF -> LR
def build(view):
    steps = [("normalize", FunctionTransformer(normalize_frame))]
    if view == "host_only":
        steps.append(("host_only", FunctionTransformer(host_only_frame)))
    steps += [
        ("tfidf", ColumnTransformer([
            ("url", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3), "URL"),
        ])),
        ("model", LogisticRegression(C=1.0, max_iter=1000)),
    ]
    return Pipeline(steps)


for view, (filename, title) in BUNDLES.items():
    if args.only and view != args.only:
        continue
    print(f"Training {title} (this can take a few minutes)...")
    pipeline = build(view).fit(train[["URL"]], train["label"])

    pred = pipeline.predict(test[["URL"]])
    proba = pipeline.predict_proba(test[["URL"]])[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(test["label"], pred), 4),
        "f1": round(f1_score(test["label"], pred), 4),
        "auroc": round(roc_auc_score(test["label"], proba), 4),
        "train_rows": len(train),
        "test_rows": len(test),
    }
    print("Test metrics:", metrics)

    # 4. Save the bundle
    bundle = {
        "pipeline": pipeline,
        "features": ["URL"],
        "task": "classification",
        "class_names": {0: "Legitimate", 1: "Phishing"},
        "model_version": "1.0" if view == "original" else "1.0-host-only",
        "view": view,
        "title": title,
        "metrics": metrics,
    }
    out = MODELS / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")

    # 5. Known-good checks
    for url in ["https://www.southbankmosaics.com", "http://login-apple.com/verify"]:
        p = pipeline.predict_proba(pd.DataFrame({"URL": [url]}))[0, 1]
        print(f"  {url} -> {'Phishing' if p >= 0.5 else 'Legitimate'} (phishing prob {p:.4f})")
