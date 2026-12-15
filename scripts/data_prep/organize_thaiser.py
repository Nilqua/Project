#!/usr/bin/env python3
"""
Prepare ThaiSER dataset for SER training using either `assigned_emo` (Project 1 baseline)
or `majority_emo` (Project 2 human-perceived majority vote).

Supports:
- Building a clean symlink/copy directory tree (`script/` and `imp/` x 5 emotions).
- Writing a portable `dataset_manifest.json` (zero symlinks required; works on NTFS/exFAT drives).
- Saving `class_distribution.json` with per-session counts, skipped non-consensus counts,
  and an `assigned_emo` vs `majority_emo` cross-tabulation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

CORE_EMOTIONS: tuple[str, ...] = ("Angry", "Frustrated", "Happy", "Neutral", "Sad")
SESSIONS: tuple[str, ...] = ("script", "imp")

EMOTION_ALIASES: dict[str, str] = {
    "angry": "Angry",
    "ang": "Angry",
    "frustrated": "Frustrated",
    "fru": "Frustrated",
    "happy": "Happy",
    "hap": "Happy",
    "neutral": "Neutral",
    "neu": "Neutral",
    "sad": "Sad",
}


def normalize_emotion(raw: Any) -> str | None:
    """Normalize raw ThaiSER emotion label to one of the 5 core emotions, or None if tie/other."""
    if raw is None:
        return None
    if isinstance(raw, list):
        if len(raw) != 1:
            return None
        raw = raw[0]
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in {"none", "other", "no agreement", "no_agreement", "tie", "unclear", "n/a"}:
        return None
    return EMOTION_ALIASES.get(cleaned)


def detect_mic(filename: str) -> str:
    """Detect ThaiSER microphone channel from filename."""
    lower = filename.lower()
    if "_clip_" in lower:
        return "clip"
    if "_middle_" in lower:
        return "middle"
    if "_con_" in lower:
        return "con"
    return "unknown"


def detect_actor_id(filename: str) -> str:
    """Extract actor ID digits from ThaiSER filename."""
    import re

    match = re.search(r"actor(\d+)", filename, flags=re.IGNORECASE)
    return match.group(1) if match else "unknown"


def resolve_thaiser_dir(dataset_dir: Path, explicit_thaiser_dir: Path | None) -> Path:
    if explicit_thaiser_dir is not None:
        return explicit_thaiser_dir
    candidates = [
        dataset_dir / "ThaiSER",
        dataset_dir.parent.parent / "Dataset_local" / "ThaiSER",
    ]
    for cand in candidates:
        if (cand / "emotion_label.json").is_file():
            return cand
    return candidates[0]


def organize_dataset(
    dataset_dir: Path,
    thaiser_dir: Path | None = None,
    output_dir: Path | None = None,
    label_source: str = "majority_emo",
    mic: str = "all",
    mode: str = "symlink",
) -> dict[str, Any]:
    resolved_thaiser = resolve_thaiser_dir(dataset_dir, thaiser_dir)
    label_path = resolved_thaiser / "emotion_label.json"
    if not label_path.is_file():
        raise FileNotFoundError(
            f"ThaiSER emotion_label.json not found at: {label_path}. "
            "Mount Hard D or pass --thaiser_dir explicitly."
        )

    if output_dir is None:
        folder_name = "ThaiSER_cleaned" if label_source == "assigned_emo" else "ThaiSER_cleaned_majority"
        if mic != "all":
            folder_name = f"{folder_name}_{mic}"
        output_dir = dataset_dir / folder_name

    with label_path.open("r", encoding="utf-8") as fh:
        labels_db: dict[str, list[dict[str, Any]]] = json.load(fh)

    output_dir.mkdir(parents=True, exist_ok=True)
    if mode in ("symlink", "copy"):
        for session in SESSIONS:
            for emo in CORE_EMOTIONS:
                (output_dir / session / emo).mkdir(parents=True, exist_ok=True)

    flac_files = sorted(resolved_thaiser.glob("**/*.flac"))
    print(f"Found {len(flac_files):,} .flac files in {resolved_thaiser}")
    print(f"Label source: {label_source} | Mic filter: {mic} | Mode: {mode}")

    counts: Counter[tuple[str, str]] = Counter()
    skipped: Counter[str] = Counter()
    crosstab: dict[str, Counter[str]] = {emo: Counter() for emo in CORE_EMOTIONS}
    manifest_entries: list[dict[str, Any]] = []

    for src_path in flac_files:
        fname = src_path.name

        if "_script" in fname:
            session = "script"
        elif "_impro" in fname:
            session = "imp"
        else:
            skipped["unknown_session"] += 1
            continue

        file_mic = detect_mic(fname)
        if mic != "all" and file_mic != mic:
            skipped["mic_filtered"] += 1
            continue

        lookup_name = fname.replace("_clip_", "_con_").replace("_middle_", "_con_")
        meta_list = labels_db.get(lookup_name, [])
        if not meta_list:
            skipped["missing_metadata"] += 1
            continue

        meta = meta_list[0]
        assigned_norm = normalize_emotion(meta.get("assigned_emo"))
        majority_norm = normalize_emotion(meta.get("majority_emo"))

        if assigned_norm is not None:
            crosstab[assigned_norm][majority_norm or "Skipped/NonConsensus"] += 1

        chosen_emo = assigned_norm if label_source == "assigned_emo" else majority_norm
        if chosen_emo is None:
            skipped[f"non_core_or_tie_{label_source}"] += 1
            continue

        if mode in ("symlink", "copy"):
            dest_dir = output_dir / session / chosen_emo
            dest_file = dest_dir / fname
            if dest_file.is_symlink() or dest_file.exists():
                dest_file.unlink()
            if mode == "symlink":
                rel_target = os.path.relpath(src_path, start=dest_dir)
                dest_file.symlink_to(rel_target)
            else:
                shutil.copy2(src_path, dest_file)

        manifest_entries.append(
            {
                "path": str(src_path.resolve()),
                "filename": fname,
                "session": session,
                "actor": detect_actor_id(fname),
                "mic": file_mic,
                "emotion": chosen_emo,
                "assigned_emo": assigned_norm,
                "majority_emo": majority_norm,
            }
        )
        counts[(session, chosen_emo)] += 1

    per_session_summary = {
        session: {emo: counts[(session, emo)] for emo in CORE_EMOTIONS}
        for session in SESSIONS
    }
    total_per_emotion = {
        emo: sum(counts[(s, emo)] for s in SESSIONS) for emo in CORE_EMOTIONS
    }
    summary = {
        "thaiser_dir": str(resolved_thaiser),
        "output_dir": str(output_dir),
        "label_source": label_source,
        "mic": mic,
        "mode": mode,
        "total_included": len(manifest_entries),
        "total_per_emotion": total_per_emotion,
        "per_session": per_session_summary,
        "skipped": dict(skipped),
        "assigned_vs_majority_crosstab": {
            emo: dict(cnt) for emo, cnt in crosstab.items()
        },
    }

    manifest_path = output_dir / "dataset_manifest.json"
    summary_path = output_dir / "class_distribution.json"
    manifest_path.write_text(
        json.dumps(
            {
                "label_source": label_source,
                "mic": mic,
                "thaiser_dir": str(resolved_thaiser),
                "total": len(manifest_entries),
                "samples": manifest_entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nThaiSER dataset prepared successfully ({label_source})!")
    print(f"Output dir : {output_dir}")
    print(f"Manifest   : {manifest_path} ({len(manifest_entries):,} samples)")
    print(f"Summary    : {summary_path}")
    for session in SESSIONS:
        print(f"\n--- [{session.upper()}] ---")
        for emo in CORE_EMOTIONS:
            print(f"  {emo:12s}: {counts[(session, emo)]:,}")
    if skipped:
        print("\n--- [SKIPPED] ---")
        for reason, cnt in sorted(skipped.items()):
            print(f"  {reason:30s}: {cnt:,}")
    return summary


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Prepare ThaiSER dataset (assigned_emo or majority_emo)")
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=base_dir / "Dataset",
        help="Root Dataset directory (default: Code/Dataset)",
    )
    parser.add_argument(
        "--thaiser_dir",
        type=Path,
        default=None,
        help="Explicit path to ThaiSER directory containing emotion_label.json",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory for cleaned dataset and dataset_manifest.json",
    )
    parser.add_argument(
        "--label_source",
        choices=["assigned_emo", "majority_emo"],
        default="majority_emo",
        help="Label column from emotion_label.json (default: majority_emo)",
    )
    parser.add_argument(
        "--mic",
        choices=["all", "con", "clip", "middle"],
        default="all",
        help="Filter microphone channel; 'con' gives 1x unique utterances (3x faster training)",
    )
    parser.add_argument(
        "--mode",
        choices=["symlink", "manifest_only", "copy"],
        default="manifest_only",
        help="symlink (Linux FS), manifest_only (recommended for NTFS/exFAT/fast prep), or copy",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    organize_dataset(
        dataset_dir=args.dataset_dir,
        thaiser_dir=args.thaiser_dir,
        output_dir=args.output_dir,
        label_source=args.label_source,
        mic=args.mic,
        mode=args.mode,
    )
