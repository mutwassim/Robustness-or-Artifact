# Experiments

Every number in the paper comes from these scripts. Each one writes a JSON file
to `results/`; `make_report.py` turns those files into the paper's tables
(`results/REPORT.md`) and the web app's Results tab (`frontend/public/results.json`).
The attack code is shared with the Flask API (`backend/attacks.py`), so the
Attack playground in the web app applies exactly the mutations behind the tables.

## Run

```powershell
python -m pip install -r experiments/requirements.txt
python experiments/run_all.py          # 01-04 + report, about 10 minutes on a laptop CPU
```

The dataset is read from `data/PhiUSIIL_Phishing_URL_Dataset.csv` if present,
otherwise downloaded from UCI (id 967).

| Script | Research question | Output |
|---|---|---|
| `01_audit.py` | RQ2: benign/phishing structure, template rule, single-feature leakage of the 50 page features | `results/01_audit.json` |
| `02_clean.py` | RQ1, RQ3: rule vs. models on the original and template-neutral views; bootstrap 95% CIs, exact McNemar, Wilson CI for the hard-phishing subset, 5 split seeds | `results/02_clean.json` |
| `03_attacks.py` | RQ4: per-class results for every attack family and depth, plus template mimicry; 5 attack seeds | `results/03_attacks.json` |
| `04_etld1.py` | Leakage: registered domains shared across the host-disjoint split; re-run on a registered-domain-disjoint split | `results/04_etld1.json` |
| `05_external.py` | RQ5: external, debiased test set; all six attack families including padding and path | `results/05_external.json` |
| `06_bert.py` | RQ4 for BERT-base (GPU) | `results/06_bert_*.json` |
| `make_report.py` | Tables and web summary from `results/` | `results/REPORT.md`, `frontend/public/results.json` |
| `check_reproduction.py` | CI: recomputes the headline numbers and fails on any drift | exit code |

## Still to run (need resources this repository cannot include)

```powershell
pip install xgboost
python experiments/02_clean.py --models lr xgb --seeds 1337
python experiments/03_attacks.py --models lr xgb --attack-seeds 1337

python experiments/collect_external.py --sites 1500 --links-per-site 5   # needs internet
python experiments/05_external.py

# Google Colab with a GPU:
pip install torch transformers accelerate
python experiments/06_bert.py
python experiments/06_bert.py --view host_only

python experiments/make_report.py
```

## Using an NVIDIA GPU

XGBoost uses the GPU automatically when one is available (`pip install xgboost`
on Windows already includes CUDA support) and falls back to the CPU otherwise.
Force a device with `$env:XGB_DEVICE="cuda"` or `$env:XGB_DEVICE="cpu"` in
PowerShell. The device used is saved in each result file. GPU and CPU training
can differ in the last decimal place, so report which one produced the numbers.

BERT needs the CUDA build of PyTorch:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers accelerate
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and your GPU's name.

## Reproducibility notes

* Split: `GroupShuffleSplit` 70/15/15 grouped by host, seed 1337, reproducing the
  research notebook exactly (164,901 / 36,103 / 34,354 URLs).
* Attack seed 1337 reproduces the notebook's attack tables exactly. Seeds 1-4
  measure the spread caused by random choices inside the operators.
* Registered domains: `tldextract` with its bundled Public Suffix List
  (ICANN suffixes, its default), or set `PSL_FILE` to a `public_suffix_list.dat`.
  The results in `results/04_etld1.json` record which list was used; a
  different snapshot can shift the overlap counts slightly.
* Package versions are pinned in `backend/requirements.txt` and
  `experiments/requirements.txt`. Results were produced with scikit-learn 1.9.1.
* The template-neutral view keeps only the host and removes every `www` label
  (`attacks.host_only`). The notebook's cell 13 stripped only a leading `www.`;
  both give the same test accuracy (0.8647) on the main split.
