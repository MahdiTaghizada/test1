# ComplaintRouter

Reads a bank customer's complaint and predicts the product team that should handle it
(11 teams: credit reporting, debt collection, mortgages, cards, accounts, loans, ...).
If the calibrated confidence clears a threshold, the complaint is routed automatically;
otherwise a person decides. DLE-AI-202, Track 3. The spec (idea submission) and the team manual are kept in a local `docs/` folder, not in Git.

| Part | Module | Owner |
|---|---|---|
| Data: download, cleaning, dedup, time split | `complaintrouter/data/` | Ətayi Rəşad |
| Models: baseline, DistilBERT, ModernBERT | `baseline.py`, `train.py` | Qəribli Sənan |
| Evaluation: metrics, calibration, ablations, plots | `calibration.py`, `evaluate.py` | Orucov Bəhmən |
| Deployment: ONNX int8, API, Streamlit, Docker | `export_onnx.py`, `inference.py`, `benchmark.py`, `api.py`, `app/`, `Dockerfile` | Tağızadə Məhdi |

## Pipeline

```
CFPB CSV ─► prepare ─► {train 2017–23, val 2024, test 2025–26}.parquet
                         │
          ┌──────────────┼──────────────────┐
     baseline (CPU)  DistilBERT (GPU)  ModernBERT (GPU)      each writes runs/<name>/predictions_{val,test}.npz
          └──────────────┼──────────────────┘
                     evaluate  ─► T and threshold fitted on val, metrics on test, reports/comparison.md
                         │
                    export_onnx ─► models/router (int8 ONNX + tokenizer + config) ─► FastAPI / Streamlit / Docker (CPU)
```

## How to run and train

You train on the team GPU server and serve the finished model on a laptop or in Docker.
GPU work goes only through Slurm (see the team manual). Heavy CPU work (data preparation, the
baseline) also runs as Slurm jobs, because the notebook has only 6 GB of RAM.

### 1. One-time setup on the server

Connect the WireGuard tunnel, open the team's JupyterLab link (from the team access file),
then File → New → Terminal:

```bash
cd /data/teams/team3
git clone https://github.com/DL-AI-Academy/ComplaintRouter.git
cd ComplaintRouter

pip install torch --index-url https://download.pytorch.org/whl/cu128   # must be cu128; plain `pip install torch` fails with "driver too old"
pip install -e ".[train,dev]"
pytest -q                                                              # should print "42 passed"
```

- The repo is private: when `git clone` asks for a password, use a GitHub personal access token
  (ideally a fine-grained one for this repo only). Don't store it in the team folder, which every member can read.
- The team venv is shared, so only one person needs to do the installs.

### 2. Pipeline (each step is a Slurm job, run in order)

| # | Command | Runs on | Time | Output |
|---|---|---|---|---|
| 1 | `sbatch slurm/prepare_data.sh` | CPU | ~1–2 h | `data/processed/*.parquet`, `stats.json` |
| 2 | `sbatch slurm/baseline.sh` | CPU | ~20–40 min | `runs/baseline/` |
| 3 | `sbatch slurm/smoke_test.sh` | debug GPU slice | ~10 min | `runs/smoke/` |
| 4 | `sbatch slurm/train_distilbert.sh` | fast GPU slice | ~1.5 h | `runs/distilbert/` |
| 5 | `sbatch slurm/train_modernbert.sh` | fast GPU slice | ~4 h | `runs/modernbert/` |
| 6 | `sbatch slurm/evaluate.sh` | CPU | a few min | `reports/comparison.md` + plots |
| 7 | `sbatch slurm/export.sh runs/modernbert` | CPU | ~2–4 h | `models/router/` + benchmark results |
| 7b | `sbatch slurm/export.sh runs/distilbert models/router_distilbert` | CPU | ~1–2 h | the same for DistilBERT, to compare speed |

The times are estimates from the proposal.

- **After step 1, check `data/processed/stats.json`.** It shows how many complaints landed in
  each split and each team. If a team is near zero, a CFPB product name didn't match
  `complaintrouter/labels.py` and needs adding before you train.
- **Step 3 is a quick test:** DistilBERT on 2,000 complaints for a few minutes. If it fails,
  fix that before spending GPU hours on steps 4 and 5.
- **Submit from a terminal where the team venv is active** (Slurm copies that environment), or
  set `VENV=/path/to/venv`. Logs go to `logs/<job>-<id>.out`.
- **The team gets one fast GPU slice at a time.** Tell teammates before submitting. To queue
  ModernBERT to start automatically after DistilBERT:
  ```bash
  JOB=$(sbatch --parsable slurm/train_distilbert.sh)
  sbatch --dependency=afterany:$JOB slurm/train_modernbert.sh
  ```
- **Runs trained before the prediction-order fix** wrote val/test logits that don't line up with
  the labels. Rewrite them with `sbatch slurm/repredict.sh runs/distilbert runs/modernbert`
  (debug slice, < 30 min), then rerun step 6.
- **If a training job ends as `TIMEOUT`** (8-hour limit), submit the same script again. It
  resumes from the last checkpoint in `runs/<name>/checkpoints` (saved every 2000 steps).
- **Budget:** the plan is ~10 GPU-hours of the team's 145 h.
- **`/data/teams/team3` is not backed up:** copy `reports/` and `models/router/` off the server.
- **If the CPU-only jobs (steps 1, 2, 6, 7) are rejected**, the server may require a GPU on every
  job. Add `#SBATCH --gres=gpu:1g.20gb:1` to the script to use the debug slice. The manual
  asks to keep debug-slice jobs under 30 minutes, which data preparation may exceed, so check
  with the admins first.

### 3. Watching jobs

```bash
squeue --me                          # R = running, PD = waiting (with the reason)
tail -f logs/cr-modernbert-<JOBID>.out
sacct -X -S 2026-11-23               # finished jobs and how they ended
scancel <JOBID>
```

### 4. Results

- `reports/comparison.md` puts the baseline, DistilBERT and ModernBERT side by side: macro-F1,
  calibration error before and after temperature scaling, the share routed automatically at
  95% precision, and each model's gain over the baseline (ModernBERT target: +3 points).
- `reports/<run>.png`: reliability diagram, coverage-vs-precision curve and confusion matrix.
- `models/router/benchmark_model.json`: CPU latency (target < 100 ms), model size and memory.

### 5. Ablations

Extra flags pass through the scripts. Give each run its own `--run` name so it doesn't overwrite another:

```bash
sbatch slurm/train_modernbert.sh --max-length 256 --run runs/modernbert_256
sbatch slurm/train_distilbert.sh --class-weights --run runs/distilbert_cw
sbatch slurm/evaluate.sh runs/baseline runs/distilbert runs/distilbert_cw runs/modernbert runs/modernbert_256
```

| Ablation | Flag |
|---|---|
| Input length 256 vs 512 (ModernBERT) | `--max-length 256 --run runs/modernbert_256` |
| Class-weighted loss | `--class-weights` |
| Training-set size (learning curve) | `--train-limit 50000` |
| Baseline with char n-grams / balanced weights | `baseline.py --char-features 200000` / `--class-weight balanced` |

Every run writes the same prediction files, so `python -m complaintrouter.evaluate runs/*` compares them all.

## Data and labels

Source: the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (CC0).
`prepare.py` keeps complaints with a narrative received on or after 2017-04-24 (when the
current product taxonomy started). It drops texts under 30 characters and removes duplicate
texts across the whole set before splitting, keeping the earliest one. Duplicates are matched
ignoring case, spacing, punctuation and `XXXX` redactions. It then samples 300k / 50k / 50k
from the time windows (`--train-size 0` keeps everything).

CFPB product names changed over time, so `labels.py` maps them to 11 stable teams:

| Label | CFPB products |
|---|---|
| credit_reporting | Credit reporting (all variants), except credit repair |
| debt_management | Debt or credit management; *Credit repair services* sub-product (moved here by CFPB in 2024) |
| debt_collection | Debt collection |
| mortgage | Mortgage |
| credit_card | Credit card; "Credit card or prepaid card" with a credit-card sub-product |
| prepaid_card | Prepaid card; "Credit card or prepaid card" with a prepaid/gift/payroll/benefit sub-product |
| checking_savings | Checking or savings account; Bank account or service |
| student_loan | Student loan |
| vehicle_loan | Vehicle loan or lease |
| money_transfer | Money transfer, virtual currency, or money service |
| personal_loan | Payday, title, personal or advance loan |

## Metrics

`evaluate.py` reports on the **test** set:
- **macro-F1**: the main metric. Target: ModernBERT at least 3 points above the baseline.
- **Auto-routing share at 95% precision.** The temperature and the threshold are both fitted
  on **validation**; the threshold is the lowest confidence at which the auto-routed validation
  complaints are still ≥95% correct. Test then reports the share routed and the precision it really got.
- **ECE** (15 bins) before and after temperature scaling.
- `benchmark.py`: **CPU latency** per complaint (p50/p95, batch 1, 1 thread; target < 100 ms),
  model size and memory, for both int8 and fp32.

## Serving

First copy the exported model folder off the server (for example, download it from JupyterLab)
into `models/` in your local repo. `models/` is git-ignored, so it doesn't come through Git.
The served model is DistilBERT int8 (`models/router_distilbert/`): it matches ModernBERT int8 on
macro-F1 at about a third of the latency. Only `model.onnx`, `tokenizer.json` and
`router_config.json` are needed.

The API and Streamlit look for the model in `MODEL_DIR` (default `models/router`). Run every
command from the repo root, and set the variables in **each** terminal: PowerShell's `$env:`
only applies to the terminal you type it in.

Streamlit Community Cloud installs the serving dependencies from the root `requirements.txt`,
which installs the project's `serve` extra.

Windows PowerShell:
```powershell
pip install -e ".[serve]"

# terminal 1: the API
$env:MODEL_DIR = "models/router_distilbert"
uvicorn complaintrouter.api:app --port 8000

# terminal 2: the Streamlit page, using the API
$env:API_URL = "http://localhost:8000"
streamlit run app/streamlit_app.py

# or, without the API: Streamlit loads the model itself
$env:MODEL_DIR = "models/router_distilbert"
streamlit run app/streamlit_app.py
```

Test the API from PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/route -ContentType "application/json" `
  -Body '{"text": "I was charged twice on my credit card and the bank refused my dispute."}'
```

Linux / macOS:
```bash
pip install -e ".[serve]"
MODEL_DIR=models/router_distilbert uvicorn complaintrouter.api:app --port 8000
curl -X POST localhost:8000/route -H "Content-Type: application/json" \
     -d '{"text": "I was charged twice on my credit card and the bank refused my dispute."}'
API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

Docker builds the image from `models/router/` (see the `Dockerfile`), so first copy the model
you want to serve there, then:
```bash
docker compose up --build                     # API on :8000, Streamlit on :8501
```

If you see `No such file or directory: 'models\router\router_config.json'`, `MODEL_DIR` isn't
set in that terminal: set it as above, or copy the model folder to `models/router/`.

Response:
```json
{"label": "credit_card", "team": "Credit cards", "confidence": 0.97, "decision": "auto",
 "threshold": 0.81, "top": [{"label": "credit_card", "team": "Credit cards", "probability": 0.97}, ...],
 "latency_ms": 31.2}
```

The serving image needs no torch: it uses onnxruntime, `tokenizers` and numpy.

## Development

```bash
pip install -e ".[data,dev]" onnx onnxruntime tokenizers fastapi
pytest -q
```
The tests cover the label mapping, dedup and time splits on a synthetic CFPB-format CSV,
temperature scaling, ECE and thresholds, the baseline-to-evaluation path, the API, and ONNX
inference on a tiny hand-built model. GPU training is tested on the cluster with `slurm/smoke_test.sh`.

The team access file (`docs/README-team3.md`) holds the VPN private key and access token. `docs/` is in `.gitignore`: never commit it.
