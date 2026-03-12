"""
One-time data preparation for D_AR_01 experiments.

This script adapts the SNLI-VE setup logic from your Colab notebook into a
reusable Python module:
1) Download SNLI-VE annotations from Hugging Face.
2) Download and unpack Flickr30k images from a public multipart mirror.
3) Build a validated HF dataset with robust image-id mapping.
4) Expose runtime dataloader + evaluation utilities used by train.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict

import requests
import torch
from datasets import Features, Image as HFImage, ClassLabel, Value, load_dataset, load_from_disk
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoTokenizer

# ---------------------------------------------------------------------------
# Fixed constants (read-only for fair comparisons)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300  # seconds (5 minutes)
MAX_TEXT_LEN = 128
NUM_CLASSES = 3
LABEL_NAMES = ["entailment", "neutral", "contradiction"]

VISION_MODEL_NAME = "google/vit-base-patch16-224"
TEXT_MODEL_NAME = "bert-base-uncased"

# ---------------------------------------------------------------------------
# Local cache layout
# ---------------------------------------------------------------------------

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "d_ar_01"
CACHE_DIR = Path(os.environ.get("DAR01_CACHE_DIR", str(DEFAULT_CACHE_DIR))).expanduser()
RAW_DIR = CACHE_DIR / "raw"
IMAGES_DIR = CACHE_DIR / "flickr30k_images"
DATASET_DIR = CACHE_DIR / "snli_ve_ready"
METADATA_PATH = CACHE_DIR / "metadata.json"

FLICKR_PART_URLS = [
    "https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part00",
    "https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part01",
    "https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part02",
]

LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}


def set_cache_dir(cache_dir: Path) -> None:
    global CACHE_DIR, RAW_DIR, IMAGES_DIR, DATASET_DIR, METADATA_PATH
    CACHE_DIR = cache_dir.expanduser()
    RAW_DIR = CACHE_DIR / "raw"
    IMAGES_DIR = CACHE_DIR / "flickr30k_images"
    DATASET_DIR = CACHE_DIR / "snli_ve_ready"
    METADATA_PATH = CACHE_DIR / "metadata.json"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _download_file(url: str, target: Path, timeout: int = 60) -> None:
    if target.exists():
        return
    tmp = target.with_suffix(target.suffix + ".tmp")
    print(f"Downloading {target.name} ...")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(target)


def _count_images(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def _find_image_dir(base_dir: Path) -> Path:
    candidates = [base_dir / "flickr30k_images", base_dir / "flickr30k" / "images"]
    for candidate in candidates:
        if candidate.exists() and _count_images(candidate) > 1000:
            return candidate
    for root, _dirs, files in os.walk(base_dir):
        count = sum(1 for f in files if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"})
        if count > 1000:
            return Path(root)
    raise FileNotFoundError("Unable to find extracted Flickr30k image directory.")


def _download_and_unpack_flickr30k(keep_archives: bool = False) -> Path:
    existing = _count_images(IMAGES_DIR)
    if existing > 1000:
        print(f"Images already available: {existing} files at {IMAGES_DIR}")
        return IMAGES_DIR

    _ensure_dir(RAW_DIR)
    part_paths = []
    for url in FLICKR_PART_URLS:
        part_path = RAW_DIR / Path(url).name
        _download_file(url, part_path)
        part_paths.append(part_path)

    zip_path = RAW_DIR / "flickr30k.zip"
    if not zip_path.exists():
        print("Combining multipart Flickr30k archive ...")
        with open(zip_path, "wb") as out:
            for part in part_paths:
                with open(part, "rb") as inp:
                    shutil.copyfileobj(inp, out, length=1024 * 1024)

    print("Extracting Flickr30k images ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)

    extracted_dir = _find_image_dir(RAW_DIR)
    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    shutil.move(str(extracted_dir), str(IMAGES_DIR))

    parent = extracted_dir.parent
    if parent != RAW_DIR and parent.exists() and parent.name == "flickr30k":
        shutil.rmtree(parent, ignore_errors=True)

    if not keep_archives:
        for part_path in part_paths:
            part_path.unlink(missing_ok=True)
        zip_path.unlink(missing_ok=True)

    print(f"Images ready: {_count_images(IMAGES_DIR)} files at {IMAGES_DIR}")
    return IMAGES_DIR


def _locate_annotation_files() -> Dict[str, str]:
    print("Locating SNLI-VE annotation files from Hugging Face ...")
    dataset_path = snapshot_download(
        repo_id="HuggingFaceM4/SNLI-VE",
        repo_type="dataset",
        allow_patterns="*.jsonl",
    )

    def pick(pattern: str) -> str:
        matches = glob.glob(os.path.join(dataset_path, "**", pattern), recursive=True)
        if not matches:
            raise FileNotFoundError(f"Missing annotation file for pattern: {pattern}")
        return matches[0]

    paths = {
        "train": pick("*train.jsonl"),
        "validation": pick("*dev.jsonl"),
        "test": pick("*test.jsonl"),
    }
    print(f"Annotations ready under: {dataset_path}")
    return paths


def _build_image_map(image_dir: Path) -> Dict[str, str]:
    image_map = {}
    for filename in os.listdir(image_dir):
        suffix = Path(filename).suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png"}:
            image_map[Path(filename).stem] = filename
    if not image_map:
        raise RuntimeError(f"No image files found in {image_dir}")
    return image_map


def _build_dataset(
    image_dir: Path,
    annotations: Dict[str, str],
    max_train: int | None = None,
    max_validation: int | None = None,
    max_test: int | None = None,
):
    print("Building dataset object ...")
    raw_dataset = load_dataset("json", data_files=annotations)

    if max_train:
        raw_dataset["train"] = raw_dataset["train"].select(range(min(max_train, len(raw_dataset["train"]))))
    if max_validation:
        raw_dataset["validation"] = raw_dataset["validation"].select(
            range(min(max_validation, len(raw_dataset["validation"])))
        )
    if max_test:
        raw_dataset["test"] = raw_dataset["test"].select(range(min(max_test, len(raw_dataset["test"]))))

    image_map = _build_image_map(image_dir)
    all_columns = raw_dataset["train"].column_names

    def format_example(example):
        img_id = str(example.get("Flickr30K_ID", ""))
        real_filename = image_map.get(img_id)
        image_path = str(image_dir / real_filename) if real_filename else None

        raw_label = example.get("gold_label", "-")
        if isinstance(raw_label, str):
            label_id = LABEL_MAP.get(raw_label.lower(), -1)
        else:
            try:
                label_id = int(raw_label)
            except (TypeError, ValueError):
                label_id = -1

        if not image_path:
            label_id = -1

        return {
            "image": image_path,
            "premise": str(example.get("sentence1", "")),
            "hypothesis": str(example.get("sentence2", "")),
            "label": label_id,
        }

    dataset = raw_dataset.map(format_example, remove_columns=all_columns, desc="Formatting examples")
    dataset = dataset.filter(lambda x: x["label"] != -1, desc="Filtering invalid entries")

    if len(dataset["train"]) == 0:
        raise RuntimeError("Train split is empty after filtering. Check image download/mapping.")

    features = Features(
        {
            "image": HFImage(),
            "premise": Value("string"),
            "hypothesis": Value("string"),
            "label": ClassLabel(names=LABEL_NAMES),
        }
    )
    dataset = dataset.cast(features)
    return dataset


def prepare_dataset(
    keep_archives: bool = False,
    skip_image_download: bool = False,
    max_train: int | None = None,
    max_validation: int | None = None,
    max_test: int | None = None,
) -> None:
    _ensure_dir(CACHE_DIR)
    image_dir = IMAGES_DIR
    if not skip_image_download:
        image_dir = _download_and_unpack_flickr30k(keep_archives=keep_archives)
    elif _count_images(IMAGES_DIR) == 0:
        raise FileNotFoundError("Image download skipped but no cached images were found.")

    annotations = _locate_annotation_files()
    dataset = _build_dataset(
        image_dir=image_dir,
        annotations=annotations,
        max_train=max_train,
        max_validation=max_validation,
        max_test=max_test,
    )

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    dataset.save_to_disk(DATASET_DIR)

    metadata = {
        "cache_dir": str(CACHE_DIR),
        "images_dir": str(IMAGES_DIR),
        "dataset_dir": str(DATASET_DIR),
        "train_size": len(dataset["train"]),
        "validation_size": len(dataset["validation"]),
        "test_size": len(dataset["test"]),
        "labels": LABEL_NAMES,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Done. Dataset prepared.")
    print(json.dumps(metadata, indent=2))


# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------


def load_prepared_dataset():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Prepared dataset not found at {DATASET_DIR}. Run `python prepare.py` first.")
    return load_from_disk(str(DATASET_DIR))


@lru_cache(maxsize=1)
def get_processors():
    image_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    return image_processor, tokenizer


@dataclass
class VEBatchCollator:
    image_processor: object
    tokenizer: object
    max_text_len: int = MAX_TEXT_LEN

    def __call__(self, examples):
        images = [example["image"] for example in examples]
        hypotheses = [example["hypothesis"] for example in examples]
        labels = torch.tensor([int(example["label"]) for example in examples], dtype=torch.long)

        pixel_values = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        tokens = self.tokenizer(
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "labels": labels,
        }


def make_dataloaders(
    train_batch_size: int,
    eval_batch_size: int,
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_validation_samples: int | None = None,
):
    dataset = load_prepared_dataset()
    if max_train_samples:
        dataset["train"] = dataset["train"].select(range(min(max_train_samples, len(dataset["train"]))))
    if max_validation_samples:
        dataset["validation"] = dataset["validation"].select(
            range(min(max_validation_samples, len(dataset["validation"])))
        )

    image_processor, tokenizer = get_processors()
    collator = VEBatchCollator(image_processor=image_processor, tokenizer=tokenizer, max_text_len=MAX_TEXT_LEN)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        dataset["train"],
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        dataset["validation"],
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    return train_loader, val_loader


def _macro_f1(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor) -> float:
    f1_scores = []
    for idx in range(NUM_CLASSES):
        tp_i = float(tp[idx].item())
        fp_i = float(fp[idx].item())
        fn_i = float(fn[idx].item())
        precision_den = tp_i + fp_i
        recall_den = tp_i + fn_i
        precision = tp_i / precision_den if precision_den > 0 else 0.0
        recall = tp_i / recall_den if recall_den > 0 else 0.0
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2.0 * precision * recall / (precision + recall))
    return float(sum(float(v) for v in f1_scores) / NUM_CLASSES)


@torch.no_grad()
def evaluate_metrics(model, dataloader, device, max_batches: int | None = None, autocast_dtype=torch.float16):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    total_examples = 0
    total_correct = 0
    num_batches = 0

    tp = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    fp = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    fn = torch.zeros(NUM_CLASSES, dtype=torch.float64)

    use_amp = device.type == "cuda"

    for batch in dataloader:
        if max_batches is not None and num_batches >= max_batches:
            break

        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        amp_ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype) if use_amp else nullcontext()
        with amp_ctx:
            logits = model(pixel_values, input_ids, attention_mask)
            loss = criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)
        total_loss += float(loss.item()) * labels.size(0)
        total_examples += labels.size(0)
        total_correct += int((preds == labels).sum().item())
        num_batches += 1

        for idx in range(NUM_CLASSES):
            p = preds == idx
            t = labels == idx
            tp[idx] += float((p & t).sum().item())
            fp[idx] += float((p & ~t).sum().item())
            fn[idx] += float((~p & t).sum().item())

    accuracy = (total_correct / total_examples) if total_examples else 0.0
    avg_loss = (total_loss / total_examples) if total_examples else 0.0
    macro_f1 = _macro_f1(tp, fp, fn) if total_examples else 0.0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "examples": total_examples,
        "batches": num_batches,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare SNLI-VE + Flickr30k for D_AR_01")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override cache dir. Example for Colab persistence: /content/drive/MyDrive/d_ar_01_cache",
    )
    parser.add_argument("--keep-archives", action="store_true", help="Keep downloaded Flickr multipart archives.")
    parser.add_argument("--skip-image-download", action="store_true", help="Skip Flickr download and use cached images.")
    parser.add_argument("--max-train", type=int, default=None, help="Optional cap for train split size.")
    parser.add_argument("--max-validation", type=int, default=None, help="Optional cap for validation split size.")
    parser.add_argument("--max-test", type=int, default=None, help="Optional cap for test split size.")
    args = parser.parse_args()

    if args.cache_dir:
        set_cache_dir(Path(args.cache_dir))
        os.environ["DAR01_CACHE_DIR"] = str(CACHE_DIR)

    print(f"Using cache dir: {CACHE_DIR}")

    prepare_dataset(
        keep_archives=args.keep_archives,
        skip_image_download=args.skip_image_download,
        max_train=args.max_train,
        max_validation=args.max_validation,
        max_test=args.max_test,
    )


if __name__ == "__main__":
    main()
