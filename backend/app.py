from pathlib import Path
import random

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from attacks import DEPTHS, EXTRA_FAMILIES, FAMILIES, IDENTITY, PATH_FAMILIES, mutate_url

BASE = Path(__file__).resolve().parent
BUNDLE = joblib.load(BASE / "models/model_bundle.joblib")
MODEL = BUNDLE["pipeline"]
FEATURES = BUNDLE["features"]          # ["URL"]
TASK = BUNDLE.get("task", "classification")
CLASS_NAMES = BUNDLE["class_names"]    # {0: "Legitimate", 1: "Phishing"}
MAX_URL_LENGTH = 2048

# Both models from the paper: the original-URL model (learns PhiUSIIL's benign
# template) and the template-neutral host-only model. The second is optional
# so the API still starts if only the original bundle is present.
MODELS = {"original": {"pipeline": MODEL,
                       "title": BUNDLE.get("title", "Original URL (char TF-IDF + LR)"),
                       "version": BUNDLE.get("model_version")}}
_host_path = BASE / "models/host_only_bundle.joblib"
if _host_path.exists():
    _hb = joblib.load(_host_path)
    MODELS["host_only"] = {"pipeline": _hb["pipeline"], "title": _hb["title"],
                           "version": _hb.get("model_version")}

ATTACK_FAMILIES = FAMILIES + EXTRA_FAMILIES + PATH_FAMILIES
ATTACK_NOTES = {
    "subdomain": "Prepends sensitive subdomain words. Keeps the registered domain.",
    "typo": "Swaps, drops or duplicates letters in the main domain label. Creates a lookalike domain.",
    "tldswap": "Replaces the top-level domain. Creates a lookalike domain.",
    "homoglyph": "Replaces letters with Cyrillic look-alikes (IDNA-encoded). Creates a lookalike domain.",
    "template": "Rewrites the URL to PhiUSIIL's benign template https://www.<host>. Keeps the domain.",
    "padding": "Appends trust words to the path. Keeps the domain.",
    "path": "Appends sensitive path segments. Keeps the domain.",
}
DISCLAIMER = ("Research/teaching prototype only. This model relies heavily on URL "
              "templates and misses many phishing URLs that look like normal homepages. "
              "Do not use it to make real security decisions.")

app = Flask(__name__)


def score(url):
    """Predictions from every loaded model for one URL."""
    frame = pd.DataFrame([[url]], columns=FEATURES)
    out = {}
    for key, m in MODELS.items():
        proba = m["pipeline"].predict_proba(frame)[0]
        label = int(proba.argmax())
        out[key] = {"title": m["title"], "prediction": CLASS_NAMES[label],
                    "is_phishing": bool(label == 1),
                    "phishing_probability": round(float(proba[1]), 4)}
    return out


def validate_url(data):
    """Return (url, None) or (None, error response)."""
    if not isinstance(data, dict):
        return None, (jsonify(error="Expected a JSON object"), 400)
    url = data.get("URL")
    if not isinstance(url, str) or not url.strip():
        return None, (jsonify(error="URL must be a non-empty string"), 400)
    if len(url) > MAX_URL_LENGTH:
        return None, (jsonify(error=f"URL longer than {MAX_URL_LENGTH} characters"), 400)
    return url, None


@app.get("/health")
def health():
    return jsonify(status="ok", features=len(FEATURES), task=TASK,
                   model_version=BUNDLE.get("model_version"),
                   models=list(MODELS), attack_families=list(ATTACK_FAMILIES))


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400

    missing = [f for f in FEATURES if f not in data]
    extra = [f for f in data if f not in FEATURES]
    if missing or extra:
        return jsonify(error="Input schema mismatch",
                       missing=missing, extra=extra), 400

    url, err = validate_url(data)
    if err:
        return err

    frame = pd.DataFrame([[url]], columns=FEATURES)
    try:
        proba = MODEL.predict_proba(frame)[0]
        label = int(proba.argmax())
        return jsonify(
            prediction=CLASS_NAMES[label],
            is_phishing=bool(label == 1),
            phishing_probability=round(float(proba[1]), 4),
            probabilities=[round(float(p), 4) for p in proba],
            task=TASK,
            model_version=BUNDLE.get("model_version"),
            models=score(url),
            disclaimer=DISCLAIMER,
        )
    except (ValueError, TypeError) as exc:
        return jsonify(error="Invalid input", detail=str(exc)), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction processing failed"), 500


@app.post("/attack")
def attack():
    """Apply one of the paper's attacks to a URL and score both versions.

    Body: {"URL": "...", "family": "subdomain", "depth": 1, "seed": 1337}
    Uses the exact mutation code of the research experiments (attacks.py).
    """
    data = request.get_json(silent=True)
    url, err = validate_url(data)
    if err:
        return err
    family = data.get("family")
    if family not in ATTACK_FAMILIES:
        return jsonify(error=f"family must be one of {list(ATTACK_FAMILIES)}"), 400
    depth = data.get("depth", 1)
    if family != "template" and depth not in DEPTHS:
        return jsonify(error=f"depth must be one of {list(DEPTHS)}"), 400
    seed = data.get("seed", 1337)
    if not isinstance(seed, int):
        return jsonify(error="seed must be an integer"), 400

    try:
        mutated = mutate_url(url, family, depth, random.Random(seed))
        if len(mutated) > MAX_URL_LENGTH:
            return jsonify(error="Mutated URL is too long"), 400
        return jsonify(
            family=family, depth=depth if family != "template" else None, seed=seed,
            identity=IDENTITY[family], note=ATTACK_NOTES[family],
            original={"URL": url, "models": score(url)},
            mutated={"URL": mutated, "models": score(mutated)},
            disclaimer=DISCLAIMER,
        )
    except (ValueError, TypeError) as exc:
        return jsonify(error="Invalid input", detail=str(exc)), 400
    except Exception:
        app.logger.exception("Attack failed")
        return jsonify(error="Attack processing failed"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
