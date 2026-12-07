"""Shared data loading, splitting, models and statistics for all experiments.

Every experiment script imports from here, so preprocessing, splits and
metrics are identical across the paper's tables and the web application.
"""
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from attacks import TEMPLATE_REGEX, host_only  # noqa: E402
from url_utils import normalize_url  # noqa: E402

DATA_CSV = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
RESULTS = ROOT / "results"
MAIN_SEED = 1337
SEEDS = (1337, 1, 2, 3, 4)
# XGBoost device: "auto" (default) tries the NVIDIA GPU and falls back to the CPU.
# Force one with the environment variable XGB_DEVICE=cuda or XGB_DEVICE=cpu.
XGB_DEVICE = os.environ.get("XGB_DEVICE", "auto")
DEVICE_USED = {}  # filled when a model trains; saved with every result file


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_raw():
    """All PhiUSIIL rows with every column; label inverted so 1 = phishing."""
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
        df["label"] = 1 - df["label"].astype(int)
    else:  # e.g. GitHub Actions: download from UCI
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=967)
        df = data.data.features.copy()
        df["label"] = 1 - data.data.targets["label"].values
    return df


def load_urls():
    """Normalised, deduplicated URL table used by every URL experiment."""
    df = load_raw()[["URL", "label"]].copy()
    df["URL"] = df["URL"].map(normalize_url)
    df = df.drop_duplicates(subset="URL").reset_index(drop=True)
    df["host"] = df["URL"].map(lambda u: urlsplit(u).hostname or "")
    df["template"] = df["URL"].str.match(TEMPLATE_REGEX)
    return df


def split(df, seed=MAIN_SEED, group_col="host"):
    """Group-disjoint 70/15/15 split (the notebook's procedure)."""
    gss = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_idx, rest_idx = next(gss.split(df, groups=df[group_col]))
    rest = df.iloc[rest_idx]
    gss = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed)
    val_i, test_i = next(gss.split(rest, groups=rest[group_col]))
    return df.iloc[train_idx], rest.iloc[val_i], rest.iloc[test_i]


# --------------------------------------------------------------------------
# Registered domain (eTLD+1)
# --------------------------------------------------------------------------
def is_ip(host):
    import ipaddress
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _psl_extractor(include_private=False):
    """Return host -> registered domain (eTLD+1).

    Uses tldextract's bundled list when installed; otherwise parses a Public
    Suffix List file given in the PSL_FILE environment variable.
    include_private=False (tldextract's default) uses only ICANN suffixes, so
    free-hosting names such as user.github.io count as subdomains of github.io.
    """
    try:
        import tldextract
        ext = tldextract.TLDExtract(suffix_list_urls=(),  # bundled snapshot, offline
                                    include_psl_private_domains=include_private)

        def registered(host):
            if is_ip(host):
                return host
            r = ext(host)
            dom = getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain
            return dom or host
        return registered, f"tldextract {tldextract.__version__}" + (" (ICANN + private)" if include_private else " (ICANN only)")
    except ImportError:
        pass
    path = os.environ.get("PSL_FILE")
    if not path or not Path(path).exists():
        raise RuntimeError("Install tldextract, or set PSL_FILE to a public_suffix_list.dat")

    def to_ascii(rule):
        try:
            return ".".join(l.encode("idna").decode("ascii") if l != "*" else l
                            for l in rule.split("."))
        except Exception:
            return rule
    rules, exceptions, wildcards = set(), set(), set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "===BEGIN PRIVATE DOMAINS===" in line and not include_private:
            break
        if not line or line.startswith("//"):
            continue
        rule = line.split()[0]
        if rule.startswith("!"):
            exceptions.add(to_ascii(rule[1:]))
        elif rule.startswith("*."):
            wildcards.add(to_ascii(rule[2:]))
        else:
            rules.add(to_ascii(rule))

    def suffix_len(labels):
        best = 1  # implicit "*" rule
        for i in range(len(labels)):
            cand, n = ".".join(labels[i:]), len(labels) - i
            if cand in exceptions:
                return n - 1  # exception rules win
            if cand in rules:
                best = max(best, n)
            if i + 1 < len(labels) and ".".join(labels[i + 1:]) in wildcards:
                best = max(best, n)
        return best

    def registered(host):
        if is_ip(host):
            return host
        labels = host.split(".")
        sl = suffix_len(labels)
        return ".".join(labels[-(sl + 1):]) if len(labels) > sl else host
    return registered, f"Public Suffix List file {Path(path).name}" + (" (ICANN + private)" if include_private else " (ICANN only)")


def add_registered_domain(df, include_private=False):
    reg, source = _psl_extractor(include_private)
    df = df.copy()
    df["regdom"] = df["host"].map(lambda h: reg(h) if h else "")
    return df, source


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)


VIEWS = {
    "original": lambda s: s,                 # full normalised URL
    "host_only": lambda s: s.map(host_only),  # template-neutral
}


class TextModel:
    """Char 3-5-gram TF-IDF + a classifier on one URL view."""

    def __init__(self, kind="lr", view="original", seed=MAIN_SEED):
        self.kind, self.view, self.seed = kind, view, seed
        self.vec = vectorizer()
        if kind == "lr":
            self.clf = LogisticRegression(C=1.0, max_iter=1000)
        elif kind == "xgb":
            self.clf = self._xgb("cpu" if XGB_DEVICE == "cpu" else "cuda")
        else:
            raise ValueError(kind)

    def _matrix(self, X):
        # XGBoost stores features as float32 internally, so converting first
        # gives identical predictions with half the memory (avoids bad_malloc).
        return X.astype(np.float32) if self.kind == "xgb" else X

    def _xgb(self, device):
        from xgboost import XGBClassifier  # optional dependency
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             tree_method="hist", device=device,
                             random_state=self.seed, n_jobs=-1)

    def fit(self, urls, y):
        X = self._matrix(self.vec.fit_transform(VIEWS[self.view](urls)))
        if self.kind != "xgb":
            self.clf.fit(X, y)
            return self
        try:
            self.clf.fit(X, y)
            DEVICE_USED[f"xgboost_{self.view}"] = self.clf.get_params()["device"]
        except Exception as exc:  # no CUDA build/driver, or GPU out of memory
            if XGB_DEVICE == "cuda":
                raise
            print(f"  [gpu unavailable, using cpu] {str(exc).splitlines()[0][:120]}")
            self.clf = self._xgb("cpu")
            self.clf.fit(X, y)
            DEVICE_USED[f"xgboost_{self.view}"] = "cpu"
        print(f"  XGBoost trained on: {DEVICE_USED[f'xgboost_{self.view}']}")
        return self

    def proba(self, urls):
        return self.clf.predict_proba(self._matrix(self.vec.transform(VIEWS[self.view](urls))))[:, 1]

    def predict(self, urls):
        return (self.proba(urls) >= 0.5).astype(int)


def available_kinds(requested):
    kinds = []
    for k in requested:
        if k == "xgb":
            try:
                import xgboost  # noqa: F401
            except ImportError:
                print("  [skip] xgboost not installed: pip install xgboost")
                continue
        kinds.append(k)
    return kinds


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def metrics(y, pred, score=None):
    out = {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
           "phish_recall": float(pred[y == 1].mean()),
           "benign_acc": float(1 - pred[y == 0].mean()), "n": int(len(y))}
    if score is not None:
        out["auroc"] = roc_auc_score(y, score)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def bootstrap_ci(y, pred, score=None, n_boot=1000, seed=MAIN_SEED):
    """Percentile 95% CIs for accuracy, F1 and AUROC over test-set resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    acc, f1, auc = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        acc.append(accuracy_score(y[i], pred[i]))
        f1.append(f1_score(y[i], pred[i]))
        if score is not None:
            auc.append(roc_auc_score(y[i], score[i]))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    out = {"accuracy_ci": ci(acc), "f1_ci": ci(f1)}
    if score is not None:
        out["auroc_ci"] = ci(auc)
    return out


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on the discordant pairs of two classifiers."""
    a_right, b_right = pred_a == y, pred_b == y
    b01 = int(np.sum(a_right & ~b_right))   # A right, B wrong
    b10 = int(np.sum(~a_right & b_right))   # A wrong, B right
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": float(p)}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, float(centre - half)), 4), round(min(1.0, float(centre + half)), 4)]


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def save(name, payload):
    RESULTS.mkdir(exist_ok=True)
    payload = {"experiment": name, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
               **({"device": dict(DEVICE_USED)} if DEVICE_USED else {}), **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  -> {path.relative_to(ROOT)}")
    return path


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        print(f"{self.label}...", flush=True)

    def __exit__(self, *a):
        print(f"  done in {time.time() - self.t:.0f}s", flush=True)
