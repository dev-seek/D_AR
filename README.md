# D_AR_01

Autonomous visual entailment research loop — SNLI-VE + Flickr30k.

## What This Does

Given an image and a hypothesis sentence, classify: **entailment / neutral / contradiction**.

Model: ViT-base (image) + BERT-base (text) fused with cross-attention → 3-class output.

Training runs for a fixed 5-minute budget. The agent iterates on `train.py` to maximize `val_accuracy`.

---

## First-Time Setup

```bash
pip install -e .
python colab_bootstrap.py --prepare --run-tag run-001 --run-baseline
```

That one command:
1. Installs dependencies
2. Downloads the dataset (see below — ~7GB total, one-time only)
3. Verifies MPS / CUDA
4. Creates experiment branch `d_ar_01/run-001`
5. Runs the baseline training and logs results to `results.tsv`

---

## Dataset — What Gets Downloaded and Where

```
~/.cache/d_ar_01/
├── flickr30k_images/     # 31,000 JPEG images (~4.5 GB) — downloaded once, never again
├── snli_ve_ready/        # processed HF dataset in Arrow format (~1 GB)
└── metadata.json         # split sizes and paths
```

**Where it comes from:**
- **Flickr30k images** — 3 multipart archives from GitHub (~4.5 GB total). Downloaded, combined, extracted, archives deleted. Final footprint: ~4.5 GB.
- **SNLI-VE annotations** — JSON lines from HuggingFace Hub (~100 MB). Labels: entailment / neutral / contradiction, each tied to a Flickr30k image ID.
- **Model weights** — ViT-base + BERT-base cached by HuggingFace in `~/.cache/huggingface/` (~600 MB).

**Total disk needed:** ~7 GB free space (peak ~9 GB during extraction, then drops to ~7 GB).

**After first run:** `train.py` loads entirely from cache. No re-downloads ever.

---

## Running Experiments

```bash
# One experiment
python train.py > run.log 2>&1

# Check results
grep "^val_accuracy:\|^val_macro_f1:" run.log
```

Results are logged to `results.tsv`.

---

## Freeing Disk Space (After You're Done)

The dataset cache is ~5.5 GB. Run this once when all experiments are complete:

```bash
python colab_bootstrap.py --cleanup
```

This deletes `~/.cache/d_ar_01/` (images + processed dataset). It prints exactly how much space is freed.
Model weights (`~/.cache/huggingface/`, ~600 MB) are kept — shared across projects. Delete manually if needed.

**Do NOT run cleanup between experiments** — the agent loop needs the dataset on disk. Only run it at the very end.

---

## Starting the Agent Loop

Point Claude Code at this folder and say: **"start the agent loop as defined in program.md"**.

The agent will:
1. Read `results.tsv` for current best
2. Edit `train.py` with one focused improvement
3. Run training
4. Log result
5. Keep or revert based on metrics
6. Repeat until you interrupt

The only file the agent should ever edit is `train.py`.

---

## File Reference

```
train.py              # model + training loop — agent edits this
prepare.py            # dataset download, dataloaders, eval — read-only
program.md            # agent operating protocol
colab_bootstrap.py    # setup helper (works locally and on Colab)
pyproject.toml        # dependencies
results.tsv           # experiment log (gitignored, created at runtime)
run.log               # latest training output (gitignored)
```

---

## Device Support

- **Apple Silicon (M4 Pro / MPS)** — auto-detected, training works out of the box
- **CUDA GPU** — auto-detected, faster (~3-4x vs MPS for this model)
- **CPU** — set `DAR01_ALLOW_CPU=1` for debugging only, not for real runs
