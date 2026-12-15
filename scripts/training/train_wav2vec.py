#!/usr/bin/env python3
"""
Fine-tune Wav2Vec2 (`airesearch/wav2vec2-large-xlsr-53-th`) on ThaiSER.

Project 2 Upgrades:
- Supports `majority_emo` (via `dataset_manifest.json` or cleaned folder) alongside `assigned_emo`.
- On-the-fly Call-Center Data Augmentation (`--augment`): Gaussian noise, gain jitter,
  mild speed/pitch shift, and 8 kHz telephone bandpass simulation.
- 4 GB VRAM safe mode (RTX 3050 Laptop): AMP FP16, Gradient Checkpointing, Dynamic Padding,
  and Gradient Accumulation (also scales cleanly to RTX 2060 Super / Colab / Jupyter GPU).
- Optional inverse-frequency `--class_weights` for imbalanced `majority_emo` classes.
- Exports Confusion Matrix, Per-Class F1, Class Distribution JSON, and 300 DPI diagnostic plot.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

try:
    from scipy.signal import butter, filtfilt

    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# --- CONFIGURATION ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "Dataset", "ThaiSER_cleaned")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "experiments")
MODELS_PATH = os.path.join(PROJECT_ROOT, "Models")
DEFAULT_MODEL_NAME = "airesearch/wav2vec2-large-xlsr-53-th"

SAMPLE_RATE = 16000
CLASSES = ["Angry", "Frustrated", "Happy", "Neutral", "Sad"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}


def get_actor_id(filename: str) -> str:
    match = re.search(r"actor(\d+)", filename, flags=re.IGNORECASE)
    return match.group(1) if match else "unknown"


def detect_mic(filename: str) -> str:
    lower = filename.lower()
    if "_clip_" in lower:
        return "clip"
    if "_middle_" in lower:
        return "middle"
    if "_con_" in lower:
        return "con"
    return "unknown"


def load_raw_audio(filepath: str, max_samples: int) -> np.ndarray:
    wav, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    return wav.astype(np.float32, copy=False)


def simulate_telephone_bandpass(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Simulate 8 kHz PSTN / call-center phone audio (300-3400 Hz bandpass + 8kHz resample)."""
    if len(wav) < 32:
        return wav
    out = wav
    if HAS_SCIPY:
        nyq = 0.5 * sr
        b, a = butter(4, [300.0 / nyq, 3400.0 / nyq], btype="band")
        out = filtfilt(b, a, out).astype(np.float32)
    # Downsample to 8 kHz and restore to 16 kHz via fast linear interpolation
    down = out[::2]
    x_old = np.linspace(0.0, 1.0, num=len(down), endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=len(out), endpoint=True)
    return np.interp(x_new, x_old, down).astype(np.float32)


def augment_waveform(wav: np.ndarray, rng: np.random.Generator, max_samples: int) -> np.ndarray:
    """Call-center domain augmentation applied on-the-fly to training waveforms only."""
    out = wav.copy()

    # 1. Mild speed/pitch perturbation (0.94x - 1.06x) via fast resampling
    if rng.random() < 0.35 and len(out) > 400:
        rate = float(rng.uniform(0.94, 1.06))
        new_len = max(160, min(max_samples, int(len(out) / rate)))
        x_old = np.linspace(0.0, 1.0, num=len(out), endpoint=True)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=True)
        out = np.interp(x_new, x_old, out).astype(np.float32)

    # 2. Telephone 8 kHz bandpass simulation (closes studio ThaiSER -> Thai-H2H gap)
    if rng.random() < 0.50:
        out = simulate_telephone_bandpass(out, SAMPLE_RATE)

    # 3. Random gain scaling
    if rng.random() < 0.60:
        gain = float(rng.uniform(0.70, 1.30))
        out = out * gain

    # 4. Additive Gaussian background noise (SNR 15 - 30 dB)
    if rng.random() < 0.55:
        sig_power = float(np.mean(out * out)) + 1e-9
        snr_db = float(rng.uniform(15.0, 30.0))
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=len(out)).astype(np.float32)
        out = out + noise

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def normalize_subset(subset: str) -> str:
    if subset in ["sentence", "script"]:
        return "sentence"
    if subset in ["improvisation", "imp"]:
        return "improvisation"
    if subset == "both":
        return "both"
    return subset


def prepare_dataset(
    subset: str = "both",
    data_dir: str | None = None,
    mic: str = "all",
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Build actor-disjoint 80/20 train/val splits from either dataset_manifest.json or folder tree."""
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    if subset in ["sentence", "script"]:
        sessions = {"script"}
    elif subset in ["improvisation", "imp"]:
        sessions = {"imp"}
    elif subset == "both":
        sessions = {"script", "imp"}
    else:
        raise ValueError(
            f"Unknown subset: '{subset}'. Must be one of ['sentence', 'improvisation', 'both', 'script', 'imp']."
        )

    actor_data: dict[str, list[tuple[str, int]]] = {}
    data_path = Path(data_dir)
    manifest_file = data_path if data_path.is_file() else data_path / "dataset_manifest.json"

    if manifest_file.is_file():
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        for item in payload.get("samples", []):
            if item.get("session") not in sessions:
                continue
            if mic != "all" and item.get("mic") != mic:
                continue
            emo = item.get("emotion")
            if emo not in CLASS_TO_IDX:
                continue
            actor = str(item.get("actor") or get_actor_id(item.get("filename", "")))
            actor_data.setdefault(actor, []).append((item["path"], CLASS_TO_IDX[emo]))
    else:
        for session in sorted(sessions):
            for cname in CLASSES:
                folder = os.path.join(data_dir, session, cname)
                if not os.path.exists(folder):
                    continue
                label = CLASS_TO_IDX[cname]
                files = sorted(glob.glob(os.path.join(folder, "*.flac")))
                for fpath in files:
                    fname = os.path.basename(fpath)
                    if mic != "all" and detect_mic(fname) != mic:
                        continue
                    actor = get_actor_id(fname)
                    actor_data.setdefault(actor, []).append((fpath, label))

    actors = sorted(actor_data.keys())
    if not actors:
        raise ValueError(f"No audio files found in {data_dir} for sessions={sorted(sessions)}, mic={mic}")

    rng = random.Random(seed)
    rng.shuffle(actors)

    val_size = max(1, int(len(actors) * 0.2))
    val_actors = set(actors[:val_size])
    train_actors = set(actors[val_size:])

    train_files = [item for a in sorted(train_actors) for item in actor_data[a]]
    val_files = [item for a in sorted(val_actors) for item in actor_data[a]]
    return train_files, val_files


class ThaiSERWav2VecDataset(Dataset):
    def __init__(
        self,
        file_list: list[tuple[str, int]],
        max_samples: int,
        augment: bool = False,
        seed: int = 42,
    ):
        self.file_list = file_list
        self.max_samples = max_samples
        self.augment = augment
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        filepath, label = self.file_list[idx]
        wav = load_raw_audio(filepath, max_samples=self.max_samples)
        if self.augment:
            rng = np.random.default_rng(self.base_seed + idx + random.randint(0, 10**6))
            wav = augment_waveform(wav, rng=rng, max_samples=self.max_samples)
        return wav, label


class DynamicPadCollator:
    """Dynamically pads each batch only to the longest clip in that batch (saves VRAM & time)."""

    def __init__(self, feature_extractor: Any, max_samples: int):
        self.feature_extractor = feature_extractor
        self.max_samples = max_samples

    def __call__(self, batch: list[tuple[np.ndarray, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wavs = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        inputs = self.feature_extractor(
            wavs,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            max_length=self.max_samples,
            truncation=True,
            return_attention_mask=True,
            do_normalize=True,
        )
        return inputs.input_values, inputs.attention_mask, labels


def compute_class_weights(file_list: list[tuple[str, int]], device: torch.device) -> torch.Tensor:
    counts = Counter(label for _, label in file_list)
    total = sum(counts.values())
    weights = []
    for idx in range(len(CLASSES)):
        c = max(1, counts.get(idx, 1))
        weights.append(total / (len(CLASSES) * c))
    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return tensor / tensor.mean()


def save_diagnostic_plot(
    cm: list[list[int]],
    train_dist: dict[str, int],
    val_dist: dict[str, int],
    title: str,
    save_path: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    cm_arr = np.array(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1.0))

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(CLASSES)))
    ax1.set_yticks(range(len(CLASSES)))
    ax1.set_xticklabels(CLASSES, rotation=25, ha="right")
    ax1.set_yticklabels(CLASSES)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")
    ax1.set_title("Normalized Confusion Matrix (Val)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            pct = cm_norm[i, j] * 100.0
            cnt = int(cm_arr[i, j])
            color = "white" if cm_norm[i, j] > 0.55 else "#111111"
            ax1.text(j, i, f"{pct:.1f}%\n({cnt})", ha="center", va="center", fontsize=8.5, color=color)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(len(CLASSES))
    width = 0.36
    t_vals = [train_dist.get(c, 0) for c in CLASSES]
    v_vals = [val_dist.get(c, 0) for c in CLASSES]
    ax2.bar(x - width / 2, t_vals, width, label="Train", color="#1D3557")
    ax2.bar(x + width / 2, v_vals, width, label="Val", color="#457B9D")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax2.set_ylabel("Samples")
    ax2.set_title("Class Distribution (Actor-Disjoint Split)")
    ax2.legend()
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Wav2Vec2 on ThaiSER dataset (Project 2)")
    parser.add_argument(
        "--subset",
        choices=["sentence", "improvisation", "both", "script", "imp"],
        default="both",
        help="Dataset subset to train on (default: both)",
    )
    parser.add_argument(
        "--label_source",
        choices=["assigned_emo", "majority_emo"],
        default="majority_emo",
        help="Tag for label source used in filenames/results (default: majority_emo)",
    )
    parser.add_argument(
        "--mic",
        choices=["all", "con", "clip", "middle"],
        default="all",
        help="Optional mic channel filter ('con' = 1x unique utterances, 3x faster)",
    )
    parser.add_argument(
        "--data_dir",
        default=DEFAULT_DATA_DIR,
        help=f"Cleaned dataset dir or dataset_manifest.json path (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--model_name",
        default=DEFAULT_MODEL_NAME,
        help=f"HuggingFace model name or local path (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs (default: 5)")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-step batch size (default: 2 for 4GB VRAM)")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (default: 8 -> eff batch 16)")
    parser.add_argument("--learning_rate", type=float, default=1.5e-5, help="Peak learning rate (default: 1.5e-5)")
    parser.add_argument("--max_sec", type=float, default=6.0, help="Max audio duration in seconds (default: 6.0)")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers (default: 2)")
    parser.add_argument("--augment", action="store_true", help="Enable call-center Data Augmentation (noise/pitch/8kHz phone)")
    parser.add_argument("--class_weights", action="store_true", help="Use inverse-frequency class weights in CrossEntropyLoss")
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True, help="Enable AMP FP16 on CUDA (default: True)")
    parser.add_argument("--no_fp16", dest="fp16", action="store_false", help="Disable AMP FP16")
    parser.add_argument("--grad_checkpointing", dest="grad_checkpointing", action="store_true", default=True, help="Enable gradient checkpointing (default: True)")
    parser.add_argument("--no_grad_checkpointing", dest="grad_checkpointing", action="store_false", help="Disable gradient checkpointing")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help=f"Experiment output dir (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--models_dir", default=MODELS_PATH, help=f"Checkpoint directory (default: {MODELS_PATH})")
    parser.add_argument("--save_model", action="store_true", default=True)
    parser.add_argument("--no_save_model", dest="save_model", action="store_false")
    parser.add_argument("--dry_run", action="store_true", help="Run only 1 train step and 1 val step to verify pipeline")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint (.pt) to resume from")
    parser.add_argument("--start_epoch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> dict[str, Any] | None:
    args = parse_args()
    norm_subset = normalize_subset(args.subset)
    max_samples = int(SAMPLE_RATE * args.max_sec)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.fp16 and device.type == "cuda")

    run_tag = f"{norm_subset}_{args.label_source}"
    if args.augment:
        run_tag += "_aug"
    if args.mic != "all":
        run_tag += f"_{args.mic}"

    print("=" * 72)
    print("Wav2Vec2 Speech Emotion Recognition (Project 2)")
    print(f"Model Name   : {args.model_name}")
    print(f"Run Tag      : {run_tag}")
    print(f"Data Dir     : {args.data_dir}")
    print(f"Device       : {device} (PyTorch {torch.__version__}) | AMP FP16: {use_amp}")
    print(f"Grad Ckpt    : {args.grad_checkpointing} | Augment: {args.augment} | Class Weights: {args.class_weights}")
    print(f"Epochs       : {args.epochs} | Batch: {args.batch_size} x {args.grad_accum} (eff={args.batch_size * args.grad_accum}) | LR: {args.learning_rate}")
    print(f"Max Audio    : {args.max_sec:.1f}s | Dry Run: {args.dry_run}")
    print("=" * 72)

    train_files, val_files = prepare_dataset(
        subset=args.subset,
        data_dir=args.data_dir,
        mic=args.mic,
        seed=args.seed,
    )
    train_dist = {CLASSES[k]: v for k, v in sorted(Counter(lbl for _, lbl in train_files).items())}
    val_dist = {CLASSES[k]: v for k, v in sorted(Counter(lbl for _, lbl in val_files).items())}
    print(f"Train samples: {len(train_files):,} -> {train_dist}")
    print(f"Val samples  : {len(val_files):,} -> {val_dist}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_name)
    collator = DynamicPadCollator(feature_extractor, max_samples=max_samples)

    train_dataset = ThaiSERWav2VecDataset(train_files, max_samples=max_samples, augment=args.augment, seed=args.seed)
    val_dataset = ThaiSERWav2VecDataset(val_files, max_samples=max_samples, augment=False, seed=args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )

    model = AutoModelForAudioClassification.from_pretrained(
        args.model_name,
        num_labels=len(CLASSES),
        label2id=CLASS_TO_IDX,
        id2label=IDX_TO_CLASS,
    )
    try:
        model.freeze_feature_encoder()
    except AttributeError:
        model.freeze_feature_extractor()

    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    model.to(device)

    class_weight_tensor = compute_class_weights(train_files, device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.models_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    best_model_path = os.path.join(args.models_dir, f"best_wav2vec_{run_tag}_{timestamp}.pt")
    canonical_best_path = os.path.join(args.models_dir, f"best_wav2vec_{run_tag}.pt")
    last_ckpt_path = os.path.join(args.models_dir, f"last_wav2vec_{run_tag}.pt")

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_metrics: dict[str, Any] | None = None

    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception as exc:
                    print(f"Warning: Could not load optimizer state: {exc}")
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            best_val_f1 = ckpt.get("best_val_f1", -1.0)
            best_metrics = ckpt.get("best_metrics")
            start_epoch = ckpt.get("epoch", 0) + 1
        else:
            model.load_state_dict(ckpt)
            start_epoch = 1

    if args.start_epoch is not None:
        start_epoch = args.start_epoch

    num_epochs = start_epoch if args.dry_run else args.epochs
    total_optim_steps = max(1, (len(train_loader) // max(1, args.grad_accum)) * max(1, num_epochs - start_epoch + 1))
    warmup_steps = max(1, int(total_optim_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]")
        for step_idx, (input_values, attention_mask, labels) in enumerate(pbar, start=1):
            input_values = input_values.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_values=input_values, attention_mask=attention_mask)
                logits = outputs.logits
                raw_loss = criterion(logits, labels)
                loss = raw_loss / max(1, args.grad_accum)

            scaler.scale(loss).backward()

            if step_idx % max(1, args.grad_accum) == 0 or step_idx == len(train_loader) or args.dry_run:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            batch_n = labels.size(0)
            train_loss += raw_loss.item() * batch_n
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += batch_n
            pbar.set_postfix({"loss": f"{raw_loss.item():.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

            if args.dry_run:
                print("  [Dry Run] Finished 1 train step.")
                break

        train_loss /= max(1, total)
        train_acc = (correct / max(1, total)) * 100.0

        # Validation
        model.eval()
        val_loss = 0.0
        val_total = 0
        val_preds: list[int] = []
        val_labels: list[int] = []

        with torch.no_grad():
            for input_values, attention_mask, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [Val]  "):
                input_values = input_values.to(device, non_blocking=True)
                attention_mask = attention_mask.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_values=input_values, attention_mask=attention_mask)
                    logits = outputs.logits
                    raw_loss = criterion(logits, labels)

                val_loss += raw_loss.item() * labels.size(0)
                val_total += labels.size(0)
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                val_labels.extend(labels.cpu().tolist())

                if args.dry_run:
                    print("  [Dry Run] Finished 1 val step.")
                    break

        val_loss /= max(1, val_total)
        acc = float(accuracy_score(val_labels, val_preds)) if val_labels else 0.0
        macro_prec = float(precision_score(val_labels, val_preds, average="macro", zero_division=0)) if val_labels else 0.0
        macro_rec = float(recall_score(val_labels, val_preds, average="macro", zero_division=0)) if val_labels else 0.0
        macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0)) if val_labels else 0.0

        prec_pc = precision_score(val_labels, val_preds, average=None, labels=list(range(len(CLASSES))), zero_division=0)
        rec_pc = recall_score(val_labels, val_preds, average=None, labels=list(range(len(CLASSES))), zero_division=0)
        f1_pc = f1_score(val_labels, val_preds, average=None, labels=list(range(len(CLASSES))), zero_division=0)
        cm = confusion_matrix(val_labels, val_preds, labels=list(range(len(CLASSES)))).tolist()

        per_class = {
            cname: {
                "precision": round(float(prec_pc[idx]), 4),
                "recall": round(float(rec_pc[idx]), 4),
                "f1_score": round(float(f1_pc[idx]), 4),
            }
            for idx, cname in enumerate(CLASSES)
        }

        print(f"\nEpoch {epoch}/{num_epochs} Summary ({run_tag}):")
        print(f"  Train Loss : {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss   : {val_loss:.4f} | Val Acc  : {acc * 100:.2f}% | Macro F1: {macro_f1:.4f}")
        for cname, m in per_class.items():
            print(f"    {cname:12s}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1_score']:.4f}")

        # Select best checkpoint by Macro-F1 (tie-break by val_loss)
        is_better = (macro_f1 > best_val_f1) or (abs(macro_f1 - best_val_f1) < 1e-6 and val_loss < best_val_loss)
        if is_better or best_metrics is None:
            best_val_f1 = macro_f1
            best_val_loss = val_loss
            best_metrics = {
                "model": "wav2vec2",
                "subset": norm_subset,
                "label_source": args.label_source,
                "mic": args.mic,
                "augment": args.augment,
                "class_weights": args.class_weights,
                "model_name": args.model_name,
                "best_epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc / 100.0, 4),
                "val_loss": round(val_loss, 4),
                "accuracy": round(acc, 4),
                "precision": round(macro_prec, 4),
                "recall": round(macro_rec, 4),
                "f1_score": round(macro_f1, 4),
                "per_class": per_class,
                "confusion_matrix": {"labels": CLASSES, "matrix": cm},
                "train_class_distribution": train_dist,
                "val_class_distribution": val_dist,
            }
            if args.save_model and not args.dry_run:
                torch.save(model.state_dict(), best_model_path)
                torch.save(model.state_dict(), canonical_best_path)
                best_metrics["model_path"] = canonical_best_path
                print(f"  Saved best model -> {canonical_best_path}")

        if args.save_model and not args.dry_run:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_f1": best_val_f1,
                    "best_metrics": best_metrics,
                },
                last_ckpt_path,
            )

    if best_metrics is not None and not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)
        json_path = os.path.join(args.output_dir, f"wav2vec_{run_tag}_results.json")
        plot_path = os.path.join(args.output_dir, f"wav2vec_{run_tag}_diagnostics.png")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(best_metrics, fh, indent=2, ensure_ascii=False)
        save_diagnostic_plot(
            cm=best_metrics["confusion_matrix"]["matrix"],
            train_dist=train_dist,
            val_dist=val_dist,
            title=f"Wav2Vec2 ({run_tag}) — Acc {best_metrics['accuracy']*100:.2f}% | Macro-F1 {best_metrics['f1_score']*100:.2f}%",
            save_path=plot_path,
        )
        print(f"Saved results JSON -> {json_path}")
        print(f"Saved diagnostic plot -> {plot_path}")

    return best_metrics


if __name__ == "__main__":
    main()
