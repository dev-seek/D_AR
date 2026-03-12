"""
D_AR_01 training script.

This is the only file intended for agent iteration.
It keeps your app2.py architecture ideas but removes UI/MPS/inference concerns.
"""

from __future__ import annotations

import os
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from prepare import (
    TIME_BUDGET,
    CACHE_DIR,
    VISION_MODEL_NAME,
    TEXT_MODEL_NAME,
    make_dataloaders,
    evaluate_metrics,
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit directly)
# ---------------------------------------------------------------------------

# Data
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 0
EVAL_MAX_BATCHES = 200
MAX_TRAIN_SAMPLES = None
MAX_VALIDATION_SAMPLES = None

# Model
FUSION_TYPE = "attention"  # concat, multiply, add, attention
FREEZE_MODE = "partial"  # full, partial, none
NUM_LAYERS_TO_FREEZE = 10
HIDDEN_DIM = 512
DROPOUT_RATE = 0.3
DEPTH = 1
ATTN_HEADS = 8

# Optimization
ENCODER_LR = 2e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.1
MIN_LR_FRAC = 0.1
LOG_EVERY = 10
REQUIRE_CUDA = False  # MPS (Apple Silicon) is supported; set True only to enforce Colab GPU runs


@dataclass
class ModelConfig:
    vision_model_name: str = VISION_MODEL_NAME
    text_model_name: str = TEXT_MODEL_NAME
    hidden_dim: int = HIDDEN_DIM
    dropout_rate: float = DROPOUT_RATE
    depth: int = DEPTH
    fusion_type: str = FUSION_TYPE
    freeze_mode: str = FREEZE_MODE
    num_layers_to_freeze: int = NUM_LAYERS_TO_FREEZE
    attention_heads: int = ATTN_HEADS


class SwiGLUMLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, dropout_rate: float = 0.3):
        super().__init__()
        self.w12 = nn.Linear(in_features, hidden_features * 2)
        self.w3 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        hidden = self.dropout(hidden)
        return self.w3(hidden)


def _freeze_n_layers(model: nn.Module, n: int):
    if hasattr(model, "embeddings"):
        for param in model.embeddings.parameters():
            param.requires_grad = False
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        layers = model.encoder.layer
        n = min(n, len(layers))
        for idx in range(n):
            for param in layers[idx].parameters():
                param.requires_grad = False


class VisualEntailmentModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.fusion_type = cfg.fusion_type

        self.vit = AutoModel.from_pretrained(cfg.vision_model_name)
        self.bert = AutoModel.from_pretrained(cfg.text_model_name)

        self._apply_freezing(cfg.freeze_mode, cfg.num_layers_to_freeze)

        vit_hidden = self.vit.config.hidden_size
        bert_hidden = self.bert.config.hidden_size

        if self.fusion_type == "concat":
            fused_dim = vit_hidden + bert_hidden
            self.text_projection = None
            self.vision_projection = None
            self.cross_attention = None
        elif self.fusion_type in {"multiply", "add", "attention"}:
            target_dim = max(vit_hidden, bert_hidden)
            self.vision_projection = None if vit_hidden == target_dim else nn.Linear(vit_hidden, target_dim)
            self.text_projection = None if bert_hidden == target_dim else nn.Linear(bert_hidden, target_dim)
            fused_dim = target_dim
            if self.fusion_type == "attention":
                self.cross_attention = nn.MultiheadAttention(
                    embed_dim=target_dim,
                    num_heads=cfg.attention_heads,
                    batch_first=True,
                )
            else:
                self.cross_attention = None
        else:
            raise ValueError(f"Unsupported fusion_type: {self.fusion_type}")

        depth = max(1, cfg.depth)
        fusion_layers = []
        in_features = fused_dim
        for _ in range(depth):
            fusion_layers.append(nn.Linear(in_features, cfg.hidden_dim))
            fusion_layers.append(nn.LayerNorm(cfg.hidden_dim))
            fusion_layers.append(nn.GELU())
            fusion_layers.append(nn.Dropout(cfg.dropout_rate))
            in_features = cfg.hidden_dim
        self.fusion_head = nn.Sequential(*fusion_layers)

        self.classifier_head = SwiGLUMLP(
            in_features=cfg.hidden_dim,
            hidden_features=max(32, cfg.hidden_dim // 2),
            out_features=3,
            dropout_rate=cfg.dropout_rate,
        )

    def _apply_freezing(self, mode: str, num_layers: int):
        mode = mode.lower()
        if mode == "full":
            for param in self.vit.parameters():
                param.requires_grad = False
            for param in self.bert.parameters():
                param.requires_grad = False
        elif mode == "partial":
            _freeze_n_layers(self.vit, num_layers)
            _freeze_n_layers(self.bert, num_layers)
        elif mode == "none":
            pass
        else:
            raise ValueError(f"Unsupported freeze_mode: {mode}")

    def _project_embeddings(self, vit_tensor: torch.Tensor, bert_tensor: torch.Tensor):
        if self.vision_projection is not None:
            vit_tensor = self.vision_projection(vit_tensor)
        if self.text_projection is not None:
            bert_tensor = self.text_projection(bert_tensor)
        return vit_tensor, bert_tensor

    def forward(self, pixel_values, input_ids, attention_mask):
        vit_outputs = self.vit(pixel_values=pixel_values)
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        vit_cls = vit_outputs.last_hidden_state[:, 0, :]
        bert_cls = bert_outputs.last_hidden_state[:, 0, :]

        if self.fusion_type == "concat":
            base_fused = torch.cat((vit_cls, bert_cls), dim=1)
        elif self.fusion_type == "multiply":
            vit_cls, bert_cls = self._project_embeddings(vit_cls, bert_cls)
            base_fused = torch.mul(vit_cls, bert_cls)
        elif self.fusion_type == "add":
            vit_cls, bert_cls = self._project_embeddings(vit_cls, bert_cls)
            base_fused = torch.add(vit_cls, bert_cls)
        elif self.fusion_type == "attention":
            vit_tokens = vit_outputs.last_hidden_state
            text_query = bert_cls.unsqueeze(1)
            vit_tokens, text_query_2d = self._project_embeddings(vit_tokens, text_query)
            attended, _ = self.cross_attention(query=text_query_2d, key=vit_tokens, value=vit_tokens)
            base_fused = attended.squeeze(1)
        else:
            raise RuntimeError("Invalid fusion mode at runtime.")

        deep_fused = self.fusion_head(base_fused)
        logits = self.classifier_head(deep_fused)
        return logits


def _count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _lr_multiplier(progress: float) -> float:
    if progress < WARMUP_RATIO and WARMUP_RATIO > 0:
        return progress / WARMUP_RATIO
    decay_progress = (progress - WARMUP_RATIO) / max(1e-8, 1.0 - WARMUP_RATIO)
    decay_progress = min(max(decay_progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    return MIN_LR_FRAC + (1.0 - MIN_LR_FRAC) * cosine


def _build_optimizer(model: nn.Module):
    encoder_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("vit.") or name.startswith("bert."):
            encoder_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": ENCODER_LR})
    if head_params:
        param_groups.append({"params": head_params, "lr": HEAD_LR})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def main():
    t_start = time.time()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    allow_cpu_override = os.environ.get("DAR01_ALLOW_CPU", "0") == "1"
    has_accelerator = torch.cuda.is_available() or torch.backends.mps.is_available()
    if REQUIRE_CUDA and not has_accelerator and not allow_cpu_override:
        raise RuntimeError(
            "CUDA or MPS GPU is required for D_AR_01 training. "
            "On Apple Silicon, ensure PyTorch nightly or 2.x is installed. "
            "For CPU-only debugging, set DAR01_ALLOW_CPU=1."
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    cfg = ModelConfig()

    print(f"Device: {device}")
    print(f"Dataset cache: {CACHE_DIR}")
    print(f"Model config: {asdict(cfg)}")

    train_loader, val_loader = make_dataloaders(
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        max_train_samples=MAX_TRAIN_SAMPLES,
        max_validation_samples=MAX_VALIDATION_SAMPLES,
    )

    model = VisualEntailmentModel(cfg).to(device)
    total_params, trainable_params = _count_params(model)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    optimizer = _build_optimizer(model)
    criterion = nn.CrossEntropyLoss()

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    # GradScaler is only useful for CUDA fp16; disabled (no-op) on MPS/CPU
    _scaler_cls = getattr(torch.amp, "GradScaler", torch.cuda.amp.GradScaler)
    scaler = _scaler_cls("cuda", enabled=use_amp and amp_dtype == torch.float16) if device.type == "cuda" else _scaler_cls(enabled=False)

    print(f"Time budget: {TIME_BUDGET}s")
    train_iter = iter(train_loader)
    t_train_start = time.time()
    training_seconds = 0.0
    step = 0
    smooth_loss = None

    while training_seconds < TIME_BUDGET:
        step_t0 = time.time()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        progress = min(training_seconds / TIME_BUDGET, 1.0)
        lrm = _lr_multiplier(progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm

        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            logits = model(pixel_values, input_ids, attention_mask)
            loss = criterion(logits, labels)

        if torch.isnan(loss):
            raise RuntimeError("Training diverged: loss is NaN.")

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

        step_dt = time.time() - step_t0
        training_seconds += step_dt
        step += 1

        loss_value = float(loss.item())
        if smooth_loss is None:
            smooth_loss = loss_value
        else:
            smooth_loss = 0.9 * smooth_loss + 0.1 * loss_value

        if step % LOG_EVERY == 0:
            remaining = max(0.0, TIME_BUDGET - training_seconds)
            print(
                f"step {step:05d} | loss {smooth_loss:.4f} | lrm {lrm:.3f} | "
                f"dt {step_dt:.3f}s | remaining {remaining:.1f}s"
            )

    if device.type == "cuda":
        torch.cuda.synchronize()

    val_metrics = evaluate_metrics(
        model=model,
        dataloader=val_loader,
        device=device,
        max_batches=EVAL_MAX_BATCHES,
        autocast_dtype=amp_dtype,
    )

    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0.0
    t_end = time.time()

    print("---")
    print(f"val_accuracy:      {val_metrics['accuracy']:.4f}")
    print(f"val_macro_f1:      {val_metrics['macro_f1']:.4f}")
    print(f"val_loss:          {val_metrics['loss']:.4f}")
    print(f"training_seconds:  {training_seconds:.1f}")
    print(f"total_seconds:     {t_end - t_start:.1f}")
    print(f"peak_vram_mb:      {peak_vram_mb:.1f}")
    print(f"num_steps:         {step}")
    print(f"num_params_M:      {total_params / 1e6:.2f}")
    print(f"trainable_params_M:{trainable_params / 1e6:.2f}")
    print(f"device:            {device.type}")
    print(f"eval_examples:     {val_metrics['examples']}")
    print(f"eval_batches:      {val_metrics['batches']}")


if __name__ == "__main__":
    main()
