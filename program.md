# D_AR_01 Autonomous Research Program

This file is the operating protocol for the agent working on `D_AR_01`.

## Core Principle

`train.py` is the only file the agent is expected to modify during experiments.

`prepare.py` is fixed infrastructure (dataset + loaders + evaluation helpers) — treat as read-only.

---

## Runtime Topology

Two valid execution targets:

1. **Local M4 Pro (MPS)** — preferred for development and iteration. `train.py` auto-selects MPS.
2. **Colab GPU (CUDA)** — for maximum throughput benchmark runs.

MPS runs are valid experiments. The agent must not refuse to run because CUDA is absent.

---

## One-Time Setup (Run Once Per Machine)

```bash
pip install -e .
python colab_bootstrap.py --prepare --run-tag <tag>
```

This installs deps, downloads the dataset, verifies the accelerator, creates the experiment branch, and initializes `results.tsv`.

---

## Setup for Each New Experiment Branch

```bash
git checkout -b d_ar_01/<tag>
```

Initialize `results.tsv` if missing:

```tsv
commit	val_accuracy	val_macro_f1	peak_vram_gb	status	description
```

Run baseline without code edits first:

```bash
python train.py > run.log 2>&1
```

---

## Objective

Primary: maximize `val_accuracy`.
Tie-breaker: maximize `val_macro_f1`.
Soft constraint: keep `peak_vram_mb` reasonable, prefer simpler changes when gains are comparable.

---

## Allowed and Forbidden Changes

Allowed:
- Any architecture / optimizer / training-loop changes inside `train.py`
- Hyperparameter and schedule changes inside `train.py`

Forbidden (unless human explicitly asks):
- Editing `prepare.py`
- Reintroducing Streamlit or inference UI code
- Running CPU-only experiments and treating them as valid results

---

## Output Contract

Every `python train.py` run must end with these summary lines:

```
val_accuracy:     <float>
val_macro_f1:     <float>
val_loss:         <float>
peak_vram_mb:     <float>
training_seconds: <float>
```

If any line is missing, treat the run as a crash.

---

## Logging Rules (`results.tsv`)

Columns:
```
commit  val_accuracy  val_macro_f1  peak_vram_gb  status  description
```

Status values: `keep` / `discard` / `crash`

Crash defaults: `val_accuracy = 0.0000`, `val_macro_f1 = 0.0000`, `peak_vram_gb = 0.0`

---

## Autonomous Experiment Loop

Loop forever until interrupted by human:

1. Read current best commit/metrics from `results.tsv`.
2. Implement exactly one focused idea in `train.py`.
3. Commit.
4. Run:
   ```bash
   python train.py > run.log 2>&1
   ```
5. Parse metrics from `run.log`.
6. Append result row to `results.tsv`.
7. Decision:
   - Better metric → keep commit and continue from it.
   - Worse or equal → mark `discard` and reset to previous best commit.

---

## Failure Handling

If run crashes:
1. Inspect tail: `tail -n 80 run.log`
2. If trivial bug (typo/import) → fix and rerun once.
3. If fundamentally unstable (OOM/divergence) → log `crash`, revert, move on.

Timeout rule: any run > 15 minutes wall-clock is treated as failure.

---

## Cleanup (After All Experiments Are Done)

When the human signals the session is complete, remind them to run:

```bash
python colab_bootstrap.py --cleanup
```

This frees ~5.5 GB of dataset cache. Do NOT run this during the experiment loop.

---

## Agent Behavior Requirement

Do not stop to ask "should I continue?" once the loop starts.
Continue proposing and testing ideas autonomously until the human interrupts.
