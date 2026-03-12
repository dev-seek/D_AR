"""
Bootstrap / teardown helper for D_AR_01.

Local MPS usage:
    python colab_bootstrap.py --prepare --run-tag run-001 --run-baseline

Colab CUDA usage:
    python colab_bootstrap.py --mount-drive --prepare --run-tag run-001 --run-baseline

After you are done with all experiments, free disk space:
    python colab_bootstrap.py --cleanup
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TextIO


RESULTS_HEADER = "commit\tval_accuracy\tval_macro_f1\tpeak_vram_gb\tstatus\tdescription\n"
SUMMARY_PATTERNS = {
    "val_accuracy": re.compile(r"^val_accuracy:\s*([0-9]*\.?[0-9]+)\s*$", re.MULTILINE),
    "val_macro_f1": re.compile(r"^val_macro_f1:\s*([0-9]*\.?[0-9]+)\s*$", re.MULTILINE),
    "peak_vram_mb": re.compile(r"^peak_vram_mb:\s*([0-9]*\.?[0-9]+)\s*$", re.MULTILINE),
}


def _default_cache_dir() -> str:
    """Return Colab Drive path when in Colab, local ~/.cache path otherwise."""
    try:
        import google.colab  # type: ignore  # noqa: F401
        return "/content/drive/MyDrive/d_ar_01_cache"
    except ImportError:
        return str(Path.home() / ".cache" / "d_ar_01")


def run(cmd: list[str], env: dict[str, str], stdout: TextIO | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env, stdout=stdout, stderr=subprocess.STDOUT if stdout else None)


def capture(cmd: list[str], env: dict[str, str]) -> str:
    completed = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    return completed.stdout.strip()


def is_git_repo(env: dict[str, str]) -> bool:
    try:
        return capture(["git", "rev-parse", "--is-inside-work-tree"], env) == "true"
    except Exception:
        return False


def ensure_branch(env: dict[str, str], run_tag: str, branch_prefix: str) -> str:
    branch_name = f"{branch_prefix}/{run_tag}"
    exists = subprocess.run(
        ["git", "show-ref", "--verify", f"refs/heads/{branch_name}"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if exists.returncode == 0:
        raise RuntimeError(f"Branch already exists: {branch_name}")
    run(["git", "checkout", "-b", branch_name], env=env)
    return branch_name


def ensure_results_file(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(RESULTS_HEADER, encoding="utf-8")
        print(f"Initialized results file: {path}")
        return
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    expected = RESULTS_HEADER.rstrip("\n")
    if first_line != expected:
        raise RuntimeError(f"{path} exists but does not match expected header: {expected}")


def parse_summary(log_path: Path) -> dict[str, float]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    metrics: dict[str, float] = {}
    for key, pattern in SUMMARY_PATTERNS.items():
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"Missing summary line for {key} in {log_path}")
        metrics[key] = float(match.group(1))
    return metrics


def current_commit(env: dict[str, str]) -> str:
    if is_git_repo(env):
        return capture(["git", "rev-parse", "--short", "HEAD"], env=env)
    return "nogit"


def append_result(path: Path, commit: str, metrics: dict[str, float], description: str, status: str) -> None:
    peak_vram_gb = metrics["peak_vram_mb"] / 1024.0
    row = (
        f"{commit}\t"
        f"{metrics['val_accuracy']:.4f}\t"
        f"{metrics['val_macro_f1']:.4f}\t"
        f"{peak_vram_gb:.1f}\t"
        f"{status}\t"
        f"{description}\n"
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row)
    print(f"Logged metrics to: {path}")


def maybe_mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore
    except Exception:
        print("google.colab not available; skipping drive mount.")
        return
    drive.mount("/content/drive", force_remount=False)


def _dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / 1024 ** 3


def cleanup_cache(cache_dir: Path) -> None:
    """Delete dataset cache to free disk space. Run after all experiments are complete."""
    if not cache_dir.exists():
        print(f"Cache dir not found, nothing to delete: {cache_dir}")
        return
    size_gb = _dir_size_gb(cache_dir)
    print(f"Deleting cache: {cache_dir}  ({size_gb:.1f} GB)")
    shutil.rmtree(cache_dir)
    print(f"Done. Freed ~{size_gb:.1f} GB.")
    print()
    print("Note: HuggingFace model weights (~600 MB) live in ~/.cache/huggingface/")
    print("      Delete that folder too if you want to free model weight storage.")


def verify_accelerator(env: dict[str, str]) -> None:
    run(
        [
            sys.executable,
            "-c",
            "import torch; "
            "cuda = torch.cuda.is_available(); "
            "mps = torch.backends.mps.is_available(); "
            "print('cuda:', cuda); "
            "print('mps:', mps); "
            "print('gpu:', torch.cuda.get_device_name(0) if cuda else ('MPS' if mps else 'NONE — CPU only'))",
        ],
        env=env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap or clean up D_AR_01")
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive (Colab only).")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=(
            "Override cache dir. "
            "Defaults to ~/.cache/d_ar_01 locally, "
            "or /content/drive/MyDrive/d_ar_01_cache on Colab."
        ),
    )
    parser.add_argument("--prepare", action="store_true", help="Download dataset and build cache.")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip install -e .")
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Experiment tag. Creates git branch d_ar_01/<tag> when git is available.",
    )
    parser.add_argument(
        "--branch-prefix",
        type=str,
        default="d_ar_01",
        help="Branch prefix used with --run-tag. Default: d_ar_01",
    )
    parser.add_argument(
        "--skip-branch",
        action="store_true",
        help="Do not create a git branch even when --run-tag is provided.",
    )
    parser.add_argument(
        "--run-baseline",
        action="store_true",
        help="Run train.py once after setup and log baseline metrics to results.tsv.",
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default="results.tsv",
        help="Path to results TSV file. Default: results.tsv",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete dataset cache to free disk space. Run after all experiments are complete.",
    )
    args = parser.parse_args()

    cache_dir_str = args.cache_dir if args.cache_dir else _default_cache_dir()

    # --cleanup is a standalone action — no training setup needed
    if args.cleanup:
        cleanup_cache(Path(cache_dir_str))
        return

    if args.mount_drive:
        maybe_mount_drive()

    env = os.environ.copy()
    env["DAR01_CACHE_DIR"] = cache_dir_str
    print(f"DAR01_CACHE_DIR={env['DAR01_CACHE_DIR']}")

    project_dir = Path(__file__).resolve().parent
    os.chdir(project_dir)
    results_path = (project_dir / args.results_file).resolve()

    if not args.skip_install:
        run([sys.executable, "-m", "pip", "install", "-e", "."], env=env)

    if args.prepare:
        run([sys.executable, "prepare.py", "--cache-dir", env["DAR01_CACHE_DIR"]], env=env)

    verify_accelerator(env)

    git_ready = is_git_repo(env)
    if args.run_tag:
        if args.skip_branch:
            print(f"Skipping branch creation for run tag: {args.run_tag}")
        elif git_ready:
            branch_name = ensure_branch(env=env, run_tag=args.run_tag, branch_prefix=args.branch_prefix)
            print(f"Created experiment branch: {branch_name}")
        else:
            print(f"Skipping branch creation for run tag '{args.run_tag}': not a git repo.")

    ensure_results_file(results_path)

    if args.run_baseline:
        log_path = project_dir / "run.log"
        with log_path.open("w", encoding="utf-8") as handle:
            run([sys.executable, "train.py"], env=env, stdout=handle)
        metrics = parse_summary(log_path)
        description = "baseline" if not args.run_tag else f"baseline ({args.run_tag})"
        append_result(
            path=results_path,
            commit=current_commit(env),
            metrics=metrics,
            description=description,
            status="keep",
        )

    print("\nBootstrap complete.")
    if args.run_baseline:
        print("Baseline logged. Start the agent loop.")
    else:
        print("Next: python train.py > run.log 2>&1")


if __name__ == "__main__":
    main()
