# Robustness or Artifact?

[![Full-stack CI](https://github.com/mutwassim/Robustness-or-Artifact/actions/workflows/ci.yml/badge.svg)](https://github.com/mutwassim/Robustness-or-Artifact/actions/workflows/ci.yml)
[![Deploy to GitHub Pages](https://github.com/mutwassim/Robustness-or-Artifact/actions/workflows/pages.yml/badge.svg)](https://github.com/mutwassim/Robustness-or-Artifact/actions/workflows/pages.yml)

**Re-examining adversarial URL perturbation results on the PhiUSIIL phishing dataset, with a full-stack demo of the reproduced model.**

We reproduce a 2026 phishing URL detection study and show its results come from a dataset flaw: every safe URL in PhiUSIIL is a bare `https://www` homepage. A one-line rule scores 99.6%, matching trained models; real URL-only accuracy is about 86%, and the reported attack robustness hides real weaknesses. We propose fairer ways to test phishing detectors.

This repository also packages the reproduced **character TF-IDF + Logistic Regression** model as a web application: a Flask REST API, an Angular interface, automated tests with GitHub Actions, and a static demo on GitHub Pages.

**Live static demo:** https://mutwassim.github.io/Robustness-or-Artifact/

> **Status:** Work in progress. Reproduction, core analysis and the web application are complete; statistical validation and extension to more models are ongoing.

---

## Contents

- [Background](#background)
- [Key findings](#key-findings)
- [Reproduction of the original paper](#reproduction-of-the-original-paper)
- [Method](#method)
- [Reproduce the results](#reproduce-the-results)
- [Web application](#web-application)
- [Run locally](#run-locally)
- [Tests and CI/CD](#tests-and-cicd)
- [API reference](#api-reference)
- [Repository structure](#repository-structure)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [Authors](#authors)

---

## Background

This project starts from the following paper:

> Ahamed, T., Kakon, S. C., Al Farid, F., Uddin, J., & Abdul Karim, H. B. (2026).
> *An integrated evaluation protocol for adversarial robustness, generalization, and explanation stability in URL-based phishing detection.*
> Frontiers in Computer Science, 8, 1834407. https://doi.org/10.3389/fcomp.2026.1834407

The paper trains phishing URL classifiers on the **PhiUSIIL** dataset, reports 99.6–99.8% accuracy, and shows that the models collapse under simple URL changes such as adding a `login.` subdomain.

**Dataset:** PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024), UCI Machine Learning Repository, id 967, licensed CC BY 4.0.
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

---

## Key findings

| # | Finding | Evidence |
|---|---------|----------|
| 1 | The benign class is a single template | 100% of safe URLs match `https://www.domain.tld` with no path, vs 1.03% of phishing URLs |
| 2 | A trivial rule nearly matches the published models | Regex rule: **0.9958** accuracy vs Logistic Regression 0.9957 (McNemar p = 0.83, no difference) and XGBoost 0.9971 (p = 1.1 × 10⁻⁵: XGBoost is better, by 0.13 points) |
| 3 | Models mostly learned the template | The original model catches only **29.7%** of phishing URLs that look like the template |
| 4 | Real URL-only signal is much weaker | Template-neutral model: **0.8647** accuracy, 0.9159 AUROC |
| 5 | Apparent robustness is blindness to lookalikes | Under TLD-swap and typo attacks, lookalike domains of safe sites are accepted as safe 100% of the time |
| 6 | The subdomain collapse is a false-alarm cascade | Phishing recall stays at 1.00 while safe-URL accuracy drops to 0.0003; real subdomains appear in 2.88% of safe vs 54.34% of phishing URLs |
| 7 | A real evasion attack is hidden | Moving phishing domains to `.com/.net/.org/.co` lowers template-neutral phishing recall from 0.7254 to 0.6142 |
| 8 | Typosquatting goes undetected | Typo variants of legitimate domains are accepted as safe by both models |

| 9 | The rule and Logistic Regression are statistically indistinguishable; XGBoost adds little | LR: 46 vs 43 discordant pairs, p = 0.83, and 0.9958 ± 0.0002 for both over 5 seeds. XGBoost beats the rule on 74 vs 29 URLs, yet still misses 49% of template-like phishing (recall 0.51 [0.43, 0.59], n = 145) |
| 10 | **Template mimicry defeats the model (new attack)** | Rewriting phishing URLs as `https://www.<same host>` drops phishing recall from 0.9895 to **0.1759**: 82% evade without changing the domain. The template-neutral model is unaffected (0.7254) |
| 11 | Host-disjoint splits still leak registered domains | 7,667 of 34,354 test URLs share a registered domain with training. On a registered-domain-disjoint split the rule beats the model (0.9954 vs 0.9938, McNemar p = 8.5 × 10⁻⁷) and template mimicry lets 91% of phishing through |
| 12 | A page feature leaks the label too | `URLSimilarityIndex` = 100 for 100% of safe vs 0.78% of phishing rows; that single comparison scores 0.9967 accuracy |

All numbers come from `experiments/` on the host-disjoint test split (n = 34,354), with bootstrap 95% CIs and 5 seeds; full tables in [`results/REPORT.md`](results/REPORT.md). XGBoost, BERT and the external debiased set are run with the same scripts (see [Reproduce the results](#reproduce-the-results)).

---

## Reproduction of the original paper

| Model | Our test accuracy | Paper (95% CI) |
|-------|-------------------|----------------|
| XGBoost | 0.9972 | 0.9974 [0.9968, 0.9979] |
| Logistic Regression | 0.9957 | 0.9962 [0.9956, 0.9968] |

Our subdomain-attack results (0.469 / 0.414 / 0.410 at depths 1–3) also reproduce the paper's reported collapse (0.490 / 0.436 / 0.432).

---

## Method

- **Data:** PhiUSIIL URLs only. Labels inverted so that `1 = phishing`. URLs normalised (NFKC, control-character removal, lowercased scheme and host, IDNA encoding) and deduplicated, giving 235,358 URLs.
- **Split:** host-disjoint 70 / 15 / 15 using `GroupShuffleSplit` (seed 1337): 164,901 / 36,103 / 34,354.
- **Features:** character 3–5-gram TF-IDF (`min_df = 3`).
- **Models:** Logistic Regression (L2, C = 1.0) and XGBoost (300 trees, depth 6, learning rate 0.1), matching the paper.
- **Template-neutral input ("host-only"):** keeps only the host and removes every `www` label, so safe and phishing URLs share the same form.
- **Attacks:** subdomain injection, typo, TLD swap and homoglyph at depths 1–3, implemented from the paper's description. Padding and path attacks cannot be evaluated fairly on PhiUSIIL, because no safe URL has a path.
- **Metrics:** accuracy, F1 and AUROC, plus per-class phishing recall (evasion) and benign accuracy (false alarms).

---

## Reproduce the results

Every number in the paper and in the web app's **Research results** tab is produced by the scripts in [`experiments/`](experiments/README.md) and stored in `results/*.json`:

```powershell
python -m pip install -r experiments/requirements.txt
python experiments/run_all.py     # audit, clean results with CIs, attacks, eTLD+1 check, report (~10 min)
```

| Script | What it produces |
| --- | --- |
| `01_audit.py` | Benign/phishing structure, template rule, single-feature leakage |
| `02_clean.py` | Rule vs. models, bootstrap CIs, McNemar, Wilson CI, 5 seeds |
| `03_attacks.py` | Per-class robustness for every attack family and depth, plus template mimicry |
| `04_etld1.py` | Registered-domain leakage and a registered-domain-disjoint split |
| `05_external.py` | External debiased test set (after `collect_external.py`); all six attack families |
| `06_bert.py` | BERT-base per-class robustness (GPU) |
| `make_report.py` | `results/REPORT.md` (paper tables) and `frontend/public/results.json` (web app) |

The attack operators live in `backend/attacks.py` and are shared by the experiments and the API, so the web app's Attack playground applies exactly the mutations behind the tables. CI re-computes the headline numbers on every push (`experiments/check_reproduction.py`) and fails if any of them drift.

---

## Web application

The deployed model is the **original-URL Logistic Regression** from the analysis, retrained by `backend/train_model.py` with exactly the notebook's preprocessing and split. It reproduces the notebook's test results exactly.

| Item | Value |
| --- | --- |
| Input | 1 field: `URL` (string, max 2,048 characters) |
| Pipeline | URL normalisation → char 3–5-gram TF-IDF → Logistic Regression, saved as one scikit-learn `Pipeline` |
| Artifact | `backend/models/model_bundle.joblib` (6.2 MB) |
| Output | `Legitimate` / `Phishing` + phishing probability |
| Test results | Accuracy 0.9957 · F1 0.9947 · AUROC 0.9988 |
| Second model | Template-neutral host-only LR (`host_only_bundle.joblib`): accuracy 0.8647 · F1 0.8147 · AUROC 0.916 |

The interface has three tabs:

- **Check a URL**: both models' verdicts for any URL.
- **Attack playground**: apply any attack from the paper (subdomain, typo, TLD swap, homoglyph, padding, path, template mimicry) at depth 1–3 and see whether each model's verdict changes. Try the preset *Phishing URL + template mimicry*.
- **Research results**: the paper's key numbers, read from `results.json`. This tab also works on the static GitHub Pages site.

### Architecture

```
Browser (Angular form, http://localhost:4200)
      │  POST /api/predict  {"URL": "..."}
      ▼
Angular dev proxy  ──►  Flask API (http://127.0.0.1:5000)
                         │  validate → normalise → TF-IDF → Logistic Regression
                         ▼
                   JSON prediction  ──►  Angular result panel

Git push ──► GitHub Actions: backend tests + Angular build
         └─► GitHub Pages: static Angular interface only
```

> **Deployment boundary:** GitHub Pages hosts the Angular interface only. It cannot run Python or the model, so on the public site the prediction button is disabled with a notice. Live predictions run only when Flask and Angular are started locally.

---

## Run locally

### Requirements

- Python 3.11, Node.js 26, npm 12, Git
- Commands below are for Windows PowerShell

### One-time setup (project root)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
cd frontend; npm install; cd ..
npm install -g @angular/cli
```

The trained model bundle is already in the repository. To retrain it from scratch:

```powershell
python -m pip install ucimlrepo
python backend\train_model.py
```

### Start the app (two terminals)

**Terminal 1 – Flask API (project root):**
```powershell
.\venv\Scripts\Activate.ps1
python backend\app.py
```

**Terminal 2 – Angular (frontend folder):**
```powershell
cd frontend
ng serve --open --proxy-config proxy.conf.json
```

Open http://localhost:4200, paste a URL or click an example, and select **Run local prediction**.

### Run with Docker Compose

Requires Docker Desktop (running). From the project root:

```powershell
docker compose up --build        # build both images and start them
docker compose up -d             # or start in the background
docker compose ps                # both containers should show Up / healthy
docker compose down              # stop and remove the containers
```

Open http://localhost:4200. Nginx serves the built Angular app and forwards `/api/*` to the Flask container (`backend:5000`), the same contract as `proxy.conf.json` in local development. The Flask API is also published at http://localhost:5000/health.

| File | Purpose |
| --- | --- |
| `backend/Dockerfile` | Python 3.11 image with pinned requirements, `app.py`, `url_utils.py` and the model bundle |
| `frontend/Dockerfile` | Multi-stage: Node 26 builds Angular, Nginx serves it |
| `frontend/nginx.conf` | Serves the app and proxies `/api/` to the backend |
| `compose.yaml` | Runs both services; the frontend starts once the backend health check passes |
| `*/.dockerignore` | Keeps `node_modules`, `venv`, caches, tests and Git metadata out of the build context |

The full dataset (`data/`) is never copied into an image; only the trained model bundle is.

### Running the research analysis

Open `phishing_xgboost_bert.ipynb` (Google Colab recommended, GPU for BERT) and run all cells. Requirements: Python 3.9+, about 8 GB RAM, and:

```bash
pip install ucimlrepo xgboost scikit-learn pandas tldextract transformers accelerate
```

Quick check of the template rule:

```python
import pandas as pd
from ucimlrepo import fetch_ucirepo

data = fetch_ucirepo(id=967)
df = data.data.features[['URL']].copy()
df['label'] = 1 - data.data.targets['label'].values   # 1 = phishing

tmpl = df['URL'].str.match(r'^https://www\.[^/?#]+/?$')
print(pd.crosstab(df['label'], tmpl, normalize='index'))
```

The benign row (label 0) shows about 100% in the `True` column.

---

## Tests and CI/CD

```powershell
python -m pytest -q backend\tests      # 7 automated tests (no server needed)
python backend\test_pipeline.py        # direct model inference from the saved bundle
python backend\test_api.py             # live API request (Flask must be running)
```

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` – Full-stack CI | Push / pull request to `main`, manual | Python 3.11: install pinned requirements, run all backend tests. Node 26: `npm ci`, Angular build, upload build artifact. Docker: `docker compose build`, start the stack, and smoke-test the UI, `/api/health` and `/api/predict` through the Nginx proxy |
| `pages.yml` – Deploy to GitHub Pages | Push to `main`, manual | Build Angular with `--base-href /Robustness-or-Artifact/` and deploy to GitHub Pages |

---

## API reference

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | `/health` | none | `status`, `features`, `task`, `model_version`, `models`, `attack_families` |
| POST | `/predict` | `{"URL": "https://..."}` | `prediction`, `is_phishing`, `phishing_probability`, `probabilities` [Legitimate, Phishing], `models` (both models' verdicts), `disclaimer` |
| POST | `/attack` | `{"URL": "...", "family": "template", "depth": 1, "seed": 1337}` | `original` and `mutated` URL with both models' verdicts, `identity` (preserving / altering), `note` |

Invalid input (not JSON, missing or extra keys, empty URL, URL over 2,048 characters) returns **HTTP 400** with an error message.

Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict `
  -ContentType "application/json" -Body '{"URL":"http://login-apple.com/verify"}'
```

---

## Repository structure

```
.
├── backend/
│   ├── app.py                  # Flask API (/health, /predict)
│   ├── url_utils.py            # URL normalisation used in training and inference
│   ├── attacks.py              # Attack operators shared by experiments/ and the API
│   ├── train_model.py          # Retrains and saves the model bundle
│   ├── make_payload.py         # Builds test_payload.json from sample_inputs.csv
│   ├── test_pipeline.py        # Direct inference check
│   ├── test_api.py             # Live API check
│   ├── test_payload.json
│   ├── requirements.txt
│   ├── models/model_bundle.joblib        # original-URL model
│   ├── models/host_only_bundle.joblib    # template-neutral model
│   └── tests/                  # pytest suite (API + structure)
├── experiments/                # Scripts that produce every result (see experiments/README.md)
├── results/                    # *.json results + REPORT.md (paper tables)
├── frontend/                   # Angular app: URL check, attack playground, research results
├── data/sample_inputs.csv      # Non-sensitive example URLs
├── docs/                       # Environment record and model inventory
├── .github/workflows/          # ci.yml, pages.yml
├── phishing_xgboost_bert.ipynb # Research notebook
├── Robustness_or_Artifact_Research_Proposal.docx
└── README.md
```

The full dataset is downloaded with `ucimlrepo` and is not stored in the repository.

---

## Roadmap

- [x] Reproduce the paper's clean results and subdomain collapse
- [x] Audit benign-class structure and build the rule baseline
- [x] Template-neutral evaluation and hard-phishing subset
- [x] Per-class attack analysis (Logistic Regression)
- [x] Package the model as a Flask API with an Angular interface, CI and GitHub Pages
- [x] Bootstrap confidence intervals, McNemar tests and multiple seeds
- [x] Registered-domain (eTLD+1) disjoint split check
- [x] Template-mimicry attack and single-feature leakage audit
- [x] Experiments as scripts with JSON results, shared attack code, CI reproduction check
- [x] Web app: both models, attack playground, research results tab
- [ ] Per-class analysis for XGBoost (`--models lr xgb`) and BERT (`06_bert.py`, GPU): scripts ready
- [ ] Debiased benign URL set with realistic paths and subdomains (`collect_external.py`: script ready)
- [ ] Re-run all six attack families on the debiased set (`05_external.py`: script ready)
- [ ] Paper, preprint and submission

---

## Limitations

**Research**
- The host-only input discards path information, so its results are a lower bound, not the best achievable accuracy.
- The hard-phishing subset is small (n = 145).
- For TLD-swap, typo and homoglyph attacks, a "benign" label on a modified safe URL is not well defined; we read those results as acceptance of lookalike domains.
- Attack operators are our own implementation of the paper's description.
- Statistical results cover Logistic Regression; XGBoost and BERT runs use the same scripts and are pending.

**Web application**
- The demo is a **research and teaching prototype, not a security tool**. The deployed model inherits the template bias described above: it misses about 70% of phishing URLs that look like a bare `https://www.` homepage. Do not use it to make real security decisions.
- The Flask server is a development server bound to localhost; it is not hardened for public deployment.
- The GitHub Pages site is static and cannot make predictions.

---

## Acknowledgements

The benign-template pattern in PhiUSIIL was first noted in independent public code audits, including
[phish-drift](https://github.com/awesomedudeworld13/phish-drift),
[phishing-url-detection](https://github.com/ollivianguy/phishing-url-detection),
[phishguard](https://github.com/yuvraj1624/phishguard) and
[phishing-url-classifier](https://github.com/Panshul-mishra/phishing-url-classifier).
Our work independently verifies and quantifies it and examines its effect on published robustness results.

We thank the authors of the original paper and of the PhiUSIIL dataset for making their work publicly available.

---

## Citation

If you use this work, please cite the original paper and dataset:

```bibtex
@article{ahamed2026integrated,
  title   = {An integrated evaluation protocol for adversarial robustness, generalization, and explanation stability in URL-based phishing detection},
  author  = {Ahamed, Tanvir and Kakon, Shawon Chakrabarty and Al Farid, Fahmid and Uddin, Jia and Abdul Karim, Hezerul Bin},
  journal = {Frontiers in Computer Science},
  volume  = {8},
  pages   = {1834407},
  year    = {2026},
  doi     = {10.3389/fcomp.2026.1834407}
}

@article{prasad2024phiusiil,
  title   = {PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning},
  author  = {Prasad, Arvind and Chandra, Shalini},
  journal = {Computers \& Security},
  pages   = {103545},
  year    = {2024},
  doi     = {10.1016/j.cose.2023.103545}
}
```

A citation for this project will be added once the paper is available.

---

## Authors

- Mutwassim Haider — Air University Islamabad / Creative Technologies
- Supervisor: Sir Ali Javid Peerzada