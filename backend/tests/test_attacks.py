"""Tests for the shared attack operators and the /attack endpoint."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import app  # noqa: E402
from attacks import (DEPTHS, FAMILIES, IDENTITY, host_only,  # noqa: E402
                     mutate_url, template_mimic)

PHISH = "http://login-apple.com/verify"
SAFE = "https://www.southbankmosaics.com"


def test_operators_are_deterministic_for_a_seed():
    for fam in FAMILIES + ("padding", "path"):
        for d in DEPTHS:
            a = mutate_url(SAFE, fam, d, random.Random(7))
            b = mutate_url(SAFE, fam, d, random.Random(7))
            assert a == b


def test_subdomain_keeps_registered_domain():
    out = mutate_url(SAFE, "subdomain", 2, random.Random(1337))
    assert out.endswith(".www.southbankmosaics.com")
    assert out.count(".") == SAFE.count(".") + 2


def test_template_mimic_produces_benign_template():
    assert template_mimic(PHISH) == "https://www.login-apple.com"
    assert template_mimic(SAFE) == SAFE


def test_host_only_removes_every_www_label():
    assert host_only("https://www.a.www.example.com/x?y=1") == "a.example.com"


def test_identity_labels_cover_all_families():
    for fam in FAMILIES + ("template", "padding", "path"):
        assert IDENTITY[fam] in ("preserving", "altering")


def test_health_lists_both_models():
    body = app.test_client().get("/health").get_json()
    assert body["models"] == ["original", "host_only"]


def test_predict_returns_both_models():
    body = app.test_client().post("/predict", json={"URL": PHISH}).get_json()
    assert set(body["models"]) == {"original", "host_only"}
    assert body["prediction"] == body["models"]["original"]["prediction"]


def test_template_attack_fools_original_model_only():
    """The paper's causal test of the shortcut, end to end through the API."""
    body = app.test_client().post("/attack", json={"URL": PHISH, "family": "template"}).get_json()
    assert body["mutated"]["URL"] == "https://www.login-apple.com"
    assert body["original"]["models"]["original"]["prediction"] == "Phishing"
    assert body["mutated"]["models"]["original"]["prediction"] == "Legitimate"
    assert body["mutated"]["models"]["host_only"]["prediction"] == "Phishing"


def test_attack_rejects_bad_input():
    c = app.test_client()
    assert c.post("/attack", json={"URL": PHISH, "family": "nope"}).status_code == 400
    assert c.post("/attack", json={"URL": PHISH, "family": "typo", "depth": 7}).status_code == 400
    assert c.post("/attack", json={"URL": PHISH, "family": "typo", "seed": "x"}).status_code == 400
    assert c.post("/attack", json={"URL": " ", "family": "typo"}).status_code == 400
    assert c.post("/attack", data="x", content_type="application/json").status_code == 400
