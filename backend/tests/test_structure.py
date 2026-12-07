from pathlib import Path


def test_source_files_exist():
    root = Path(__file__).resolve().parents[2]
    assert (root / "backend/app.py").exists()
    assert (root / "backend/url_utils.py").exists()
    assert (root / "backend/models/model_bundle.joblib").exists()
    assert (root / "frontend/package.json").exists()
    assert (root / "README.md").exists()


def test_research_artifacts_exist():
    root = Path(__file__).resolve().parents[2]
    assert (root / "backend/attacks.py").exists()
    assert (root / "backend/models/host_only_bundle.joblib").exists()
    for name in ("01_audit", "02_clean", "03_attacks", "04_etld1"):
        assert (root / f"results/{name}.json").exists(), name
    assert (root / "frontend/public/results.json").exists()