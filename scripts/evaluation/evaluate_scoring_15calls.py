#!/usr/bin/env python3
"""
3-Layer Evaluation & Visualization Pipeline for 15 Thai-H2H Calls (Project 2).

Supports:
1. Full Model Inference Mode (`--model_path /path/to/best_wav2vec_*.pt`):
   - Layer 1: Utterance-level SER vs Majority Vote (Accuracy, Macro-F1, Per-Class F1, Confusion Matrix)
   - Layer 2: Time-Aligned Valence Smoothing (Raw vs Moving Average vs EMA alpha sweep — MAE/RMSE)
   - Layer 3: 3 Scoring Formulas (S_peak_end, S_full_avg, S_hybrid) vs Human QA (Spearman rho, Pearson r, MAE)
2. Labels-Only Verification Mode (`--from_labels_only`):
   - Evaluates all 3 Scoring Formulas + EMA smoothing behavior directly from an exported labeling JSON
     (e.g. `mock_dev_fixture/full_export.json` or real 3-annotator `full_export.json`) without requiring PyTorch.

Generates 4 publication-ready 300 DPI PNG charts + `scoring_summary.json` + `scoring_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(CODE_ROOT))

from scripts.evaluation.scoring_engine import (
    CLASSES,
    VALENCE_MAP,
    compute_curve_errors,
    compute_three_scoring_formulas,
    emotion_to_valence,
    evaluate_formula_vs_human,
    smooth_ema,
    smooth_moving_average,
    smooth_raw,
)

DEFAULT_EXPORT_JSON = CODE_ROOT / "outputs" / "labeling_exports" / "mock_dev_fixture" / "full_export.json"
DEFAULT_AUDIO_DIR = CODE_ROOT.parent / "Dataset_local" / "ThaiH2H_selected_15" / "audiofiles"
DEFAULT_OUTPUT_DIR = CODE_ROOT / "outputs" / "scoring_eval"
DEFAULT_MODEL_NAME = "airesearch/wav2vec2-large-xlsr-53-th"

EMA_ALPHAS: tuple[float, ...] = (0.15, 0.25, 0.30, 0.40, 0.50)


def _human_qa_by_call(export_data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in export_data.get("call_ratings", []):
        grouped.setdefault(int(row["call_id"]), []).append(row)

    summary: dict[int, dict[str, Any]] = {}
    for call_id, rows in grouped.items():
        iq_mean = sum(float(r["interaction_quality"]) for r in rows) / len(rows)
        emp_mean = sum(float(r["agent_empathy"]) for r in rows) / len(rows)
        eng_mean = sum(float(r["agent_engagement"]) for r in rows) / len(rows)
        csat_mean = sum(float(r["client_satisfaction"]) for r in rows) / len(rows)
        # Rescale 0-10 CSAT linearly to 1.0-5.0 for direct MAE comparison with 1-5 formulas
        csat_1_5 = 1.0 + (csat_mean / 10.0) * 4.0
        # Blended human benchmark (50% IQ 1-5 + 50% rescaled CSAT 1-5)
        composite_1_5 = 0.5 * iq_mean + 0.5 * csat_1_5
        summary[call_id] = {
            "n_raters": len(rows),
            "iq_mean_1_5": round(iq_mean, 4),
            "csat_mean_0_10": round(csat_mean, 4),
            "csat_rescaled_1_5": round(csat_1_5, 4),
            "human_composite_1_5": round(composite_1_5, 4),
            "empathy_mean_0_10": round(emp_mean, 4),
            "engagement_mean_0_10": round(eng_mean, 4),
        }
    return summary


def _segments_by_call(export_data: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for seg in export_data.get("segments", []):
        grouped.setdefault(int(seg["call_id"]), []).append(seg)
    for segs in grouped.values():
        segs.sort(key=lambda s: (float(s["start_sec"]), int(s["seq_no"])))
    return grouped


def _resolve_segment_valence(seg: dict[str, Any]) -> tuple[float | None, str | None]:
    """Return consensus valence and label; for ties use mean of valid voter valences."""
    maj = seg.get("majority_emotion")
    if maj in VALENCE_MAP:
        return VALENCE_MAP[maj], maj
    valid_votes = [v["emotion"] for v in seg.get("votes", []) if v.get("emotion") in VALENCE_MAP]
    if valid_votes:
        mean_v = sum(VALENCE_MAP[e] for e in valid_votes) / len(valid_votes)
        return mean_v, valid_votes[0]
    return None, None


def build_ground_truth_timeline(
    segs: list[dict[str, Any]],
    speaker: str,
    step_sec: float = 1.0,
) -> tuple[list[float], list[float], list[str]]:
    """Expand utterance majority-vote labels onto a 1 Hz timeline for active speech spans."""
    times: list[float] = []
    valences: list[float] = []
    emotions: list[str] = []

    for seg in segs:
        if seg.get("speaker") != speaker:
            continue
        val, emo = _resolve_segment_valence(seg)
        if val is None or emo is None:
            continue
        start = float(seg["start_sec"])
        end = float(seg["end_sec"])
        t = start + 0.5 * step_sec
        if t > end:
            times.append(round((start + end) / 2.0, 2))
            valences.append(val)
            emotions.append(emo)
            continue
        while t <= end:
            times.append(round(t, 2))
            valences.append(val)
            emotions.append(emo)
            t += step_sec
    return times, valences, emotions


def run_wav2vec_inference_for_calls(
    calls: list[dict[str, Any]],
    segs_by_call: dict[int, list[dict[str, Any]]],
    audio_dir: Path,
    model_path: Path,
    model_name: str,
    batch_size: int = 4,
) -> dict[int, dict[str, Any]]:
    """Run FP16 Wav2Vec2 sliding window (4s/1s) inference across all 15 stereo calls."""
    import librosa
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Loading Wav2Vec2 model ({model_path}) on {device} (AMP={use_amp})...")

    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    idx_to_class = {i: c for i, c in enumerate(CLASSES)}
    fe = AutoFeatureExtractor.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(CLASSES),
        label2id=class_to_idx,
        id2label=idx_to_class,
    )
    model = AutoModelForAudioClassification.from_config(config)
    ckpt = torch.load(model_path, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    win_sec = 4.0
    hop_sec = 1.0
    sr = 16000
    win_samples = int(win_sec * sr)
    hop_samples = int(hop_sec * sr)

    def scan_wav(wav: np.ndarray, spans: list[tuple[float, float]]) -> tuple[list[float], list[float], list[str], list[list[float]]]:
        timestamps: list[float] = []
        chunks: list[np.ndarray] = []
        t = 0
        total = len(wav)
        if total < win_samples and total > 0:
            chunks.append(wav)
            timestamps.append(round(total / (2.0 * sr), 2))
        else:
            while t + win_samples <= total:
                s_sec = t / sr
                e_sec = (t + win_samples) / sr
                chunk = wav[t : t + win_samples]
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                active = True
                if spans:
                    active = any(not (e_sec < s - 0.5 or s_sec > e + 0.5) for s, e in spans)
                if active and rms > 0.0025:
                    timestamps.append(round((s_sec + e_sec) / 2.0, 2))
                    chunks.append(chunk)
                t += hop_samples

        if not chunks:
            return [], [], [], []

        valences: list[float] = []
        emotions: list[str] = []
        probs_out: list[list[float]] = []

        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            inputs = fe(
                batch_chunks,
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=win_samples,
                return_attention_mask=True,
                do_normalize=True,
            )
            iv = inputs.input_values.to(device)
            am = inputs.attention_mask.to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_values=iv, attention_mask=am).logits
                probs = F.softmax(logits.float(), dim=-1).cpu().numpy()

            for p in probs:
                v = sum(float(p[idx]) * VALENCE_MAP[CLASSES[idx]] for idx in range(len(CLASSES)))
                dom = CLASSES[int(np.argmax(p))]
                valences.append(v)
                emotions.append(dom)
                probs_out.append([float(x) for x in p])
        return timestamps, valences, emotions, probs_out

    results: dict[int, dict[str, Any]] = {}
    for call in calls:
        cid = int(call["id"])
        code = str(call["call_code"])
        left_path = audio_dir / f"{code}_left.wav"
        right_path = audio_dir / f"{code}_right.wav"
        if not left_path.is_file() or not right_path.is_file():
            raise FileNotFoundError(f"Stereo call audio missing for call {code}: {left_path} / {right_path}")

        segs = segs_by_call.get(cid, [])
        cust_spans = [(float(s["start_sec"]), float(s["end_sec"])) for s in segs if s["speaker"] == "Customer"]
        agent_spans = [(float(s["start_sec"]), float(s["end_sec"])) for s in segs if s["speaker"] == "Agent"]

        c_wav, _ = librosa.load(left_path, sr=sr, mono=True)
        a_wav, _ = librosa.load(right_path, sr=sr, mono=True)
        c_t, c_v, c_e, c_p = scan_wav(c_wav, cust_spans)
        a_t, a_v, a_e, a_p = scan_wav(a_wav, agent_spans)

        results[cid] = {
            "cust_times": c_t,
            "cust_valences": c_v,
            "cust_emotions": c_e,
            "cust_probs": c_p,
            "agent_times": a_t,
            "agent_valences": a_v,
            "agent_emotions": a_e,
            "agent_probs": a_p,
        }
        print(f"  Scanned call #{code} (id={cid}): {len(c_t)} customer / {len(a_t)} agent windows")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def evaluate_utterance_layer1(
    calls: list[dict[str, Any]],
    segs_by_call: dict[int, list[dict[str, Any]]],
    inf_by_call: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Layer 1: Compare averaged sliding-window probabilities per utterance against Majority Vote."""
    y_true: list[int] = []
    y_pred: list[int] = []
    skipped_ties = 0
    skipped_unclear = 0
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    for call in calls:
        cid = int(call["id"])
        inf = inf_by_call[cid]
        for seg in segs_by_call.get(cid, []):
            if seg.get("is_tie"):
                skipped_ties += 1
                continue
            maj = seg.get("majority_emotion")
            if maj not in class_to_idx:
                skipped_unclear += 1
                continue

            spk = seg["speaker"]
            times = inf["cust_times"] if spk == "Customer" else inf["agent_times"]
            probs = inf["cust_probs"] if spk == "Customer" else inf["agent_probs"]
            s0, s1 = float(seg["start_sec"]), float(seg["end_sec"])

            matched = [p for t, p in zip(times, probs) if s0 - 0.5 <= t <= s1 + 0.5]
            if not matched and times:
                mid = (s0 + s1) / 2.0
                nearest_idx = min(range(len(times)), key=lambda i: abs(times[i] - mid))
                matched = [probs[nearest_idx]]
            if not matched:
                continue

            avg_prob = [sum(p[k] for p in matched) / len(matched) for k in range(len(CLASSES))]
            pred_idx = max(range(len(CLASSES)), key=lambda k: avg_prob[k])
            y_true.append(class_to_idx[maj])
            y_pred.append(pred_idx)

    n = len(y_true)
    if n == 0:
        return {"evaluated_utterances": 0, "skipped_ties": skipped_ties, "skipped_unclear": skipped_unclear}

    cm = [[0 for _ in CLASSES] for _ in CLASSES]
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1

    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for idx, cname in enumerate(CLASSES):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(len(CLASSES)) if r != idx)
        fn = sum(cm[idx][c] for c in range(len(CLASSES)) if c != idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": sum(cm[idx]),
        }
        if sum(cm[idx]) > 0:
            f1s.append(f1)

    return {
        "evaluated_utterances": n,
        "skipped_ties": skipped_ties,
        "skipped_unclear": skipped_unclear,
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "matrix": cm},
    }


def align_truth_at_times(times: list[float], segs: list[dict[str, Any]], speaker: str) -> list[float | None]:
    spk_segs = [s for s in segs if s.get("speaker") == speaker]
    truth: list[float | None] = []
    for t in times:
        val = None
        for s in spk_segs:
            if float(s["start_sec"]) <= t <= float(s["end_sec"]):
                val, _ = _resolve_segment_valence(s)
                break
        truth.append(val)
    return truth


def _break_on_silence(times: list[float], values: list[float], gap_sec: float = 6.0) -> tuple[list[float], list[float]]:
    """Insert NaN breaks wherever consecutive active windows are separated by > gap_sec."""
    if not times:
        return [], []
    out_t: list[float] = [times[0]]
    out_v: list[float] = [values[0]]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] > gap_sec:
            out_t.append(float("nan"))
            out_v.append(float("nan"))
        out_t.append(times[i])
        out_v.append(values[i])
    return out_t, out_v


def _plot_with_silence_bridge(
    ax: Any,
    times: list[float],
    values: list[float],
    color: str,
    linewidth: float,
    label: str,
    gap_sec: float = 6.0,
    linestyle: str = "-",
    alpha: float = 0.95,
    bridge_alpha: float = 0.36,
) -> None:
    """Plot solid line during active speech + subtle dotted bridge across silent pauses."""
    if not times or not values:
        return
    # Subtle dotted bridge connecting turns so the eye follows one continuous story
    ax.plot(
        times,
        values,
        color=color,
        linewidth=max(1.0, linewidth * 0.48),
        linestyle=":",
        alpha=bridge_alpha,
        label="_nolegend_",
        zorder=3,
    )
    # Crisp active-speech segments
    bt, bv = _break_on_silence(times, values, gap_sec=gap_sec)
    ax.plot(
        bt,
        bv,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        label=label,
        zorder=4,
    )
    # Mark isolated 1-point turns so short utterances never vanish
    iso_t: list[float] = []
    iso_v: list[float] = []
    n = len(times)
    for i in range(n):
        left_gap = (i == 0) or (times[i] - times[i - 1] > gap_sec)
        right_gap = (i == n - 1) or (times[i + 1] - times[i] > gap_sec)
        if left_gap and right_gap:
            iso_t.append(times[i])
            iso_v.append(values[i])
    if iso_t:
        ax.scatter(iso_t, iso_v, color=color, s=22, alpha=alpha, zorder=5, label="_nolegend_")


def save_single_call_summary_plot(
    out_path: Path,
    call_row: dict[str, Any],
    timeline: dict[str, Any],
    ema_alpha: float,
    from_labels_only: bool,
    is_mock: bool,
) -> Path:
    """Render a clean 4-block Single-Call 1-page summary (Scorecard + Dual-Track EMA + Phase + Class Dist)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np

    c_times = timeline["cust_times"]
    a_times = timeline["agent_times"]
    c_src = timeline["cust_truth"] if from_labels_only else timeline["cust_raw"]
    a_src = timeline["agent_truth"] if from_labels_only else timeline["agent_raw"]
    c_ema = smooth_ema(c_src, alpha=ema_alpha)
    a_ema = smooth_ema(a_src, alpha=ema_alpha)
    c_raw = timeline["cust_raw"]

    dur = float(call_row["duration_sec"])
    scores = call_row["scores"]
    comp = call_row["components"]
    flag = call_row["supervisor_flag"]
    dist = call_row["class_distribution"]
    moments = call_row["critical_moments"]

    fig = plt.figure(figsize=(15.5, 10.2), dpi=300)
    fig.patch.set_facecolor("#FAF9F6")
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[0.78, 1.65, 1.15],
        hspace=0.36,
        wspace=0.22,
    )

    # ------------------------------------------------------------------
    # BLOCK 1 (Top full width): 3-Formula Score Cards + Supervisor Flag
    # ------------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor("#FAF9F6")
    ax_top.set_xlim(-0.02, 1.02)
    ax_top.set_ylim(-0.02, 1.08)
    ax_top.axis("off")

    mock_tag = "  [MOCK FIXTURE]" if is_mock else ""
    ax_top.text(
        0.0,
        1.03,
        f"Single-Call QA Summary — Call #{call_row['call_code']} ({call_row['category']}, {dur:.0f}s / {dur/60:.1f} min){mock_tag}",
        fontsize=13.5,
        fontweight="bold",
        color="#1D3557",
        va="top",
    )

    cards = [
        ("Formula 1: Peak-End", scores["S_peak_end"], "Verhoef et al. (2004)", "#E76F51"),
        ("Formula 2: Full-Call Avg", scores["S_full_avg"], "Ando et al. (2020)", "#457B9D"),
        ("Formula 3: Hybrid (Main)", scores["S_hybrid"], "Multi-Factor + Flag", "#2A9D8F"),
    ]
    for idx, (label, val, sub, col) in enumerate(cards):
        x0 = idx * 0.222
        rect = patches.FancyBboxPatch(
            (x0, 0.06),
            0.185,
            0.66,
            boxstyle="round,pad=0.012,rounding_size=0.022",
            facecolor="#FFFFFF",
            edgecolor=col,
            linewidth=2.0,
        )
        ax_top.add_patch(rect)
        ax_top.text(x0 + 0.010, 0.61, label, fontsize=9.2, fontweight="bold", color="#334155")
        ax_top.text(x0 + 0.010, 0.27, f"{val:.2f}", fontsize=21, fontweight="bold", color=col)
        ax_top.text(x0 + 0.092, 0.30, "/ 5.0", fontsize=10, color="#64748B")
        ax_top.text(x0 + 0.010, 0.11, sub, fontsize=7.8, color="#64748B")

    # Rightmost Status / Supervisor Flag card
    status_col = "#D62828" if flag["flagged"] else "#2A9D8F"
    status_bg = "#FFF5F5" if flag["flagged"] else "#F0FDF9"
    status_title = "FLAGGED FOR SUPERVISOR" if flag["flagged"] else "PASSED — STANDARD QA"
    status_rect = patches.FancyBboxPatch(
        (0.670, 0.06),
        0.330,
        0.66,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=status_bg,
        edgecolor=status_col,
        linewidth=2.0,
    )
    ax_top.add_patch(status_rect)
    ax_top.text(0.682, 0.61, status_title, fontsize=10.2, fontweight="bold", color=status_col)
    if flag["reasons"]:
        reason_text = "\n".join(f"• {r}" for r in flag["reasons"][:2])
    else:
        reason_text = (
            f"• Agent calm ({comp['agent_angry_pct']:.1f}% Angry, {comp['agent_frustrated_pct']:.1f}% Frustrated)\n"
            f"• Customer shift: {comp['valence_shift']:+.2f} | Non-neg time: {comp['cust_nonneg_pct']:.0f}%"
        )
    ax_top.text(0.682, 0.45, reason_text, fontsize=7.9, color="#1E293B", va="top")

    # ------------------------------------------------------------------
    # BLOCK 2 (Middle full width): Dual-Track Emotion Timeline (EMA)
    # ------------------------------------------------------------------
    ax_tl = fig.add_subplot(gs[1, :])
    ax_tl.set_facecolor("#FFFFFF")

    # Soft emotion zones
    ax_tl.axhspan(0.40, 1.25, facecolor="#E8F5E9", alpha=0.55)
    ax_tl.axhspan(-0.25, 0.40, facecolor="#F8FAFC", alpha=0.65)
    ax_tl.axhspan(-0.75, -0.25, facecolor="#FFF7ED", alpha=0.55)
    ax_tl.axhspan(-1.50, -0.75, facecolor="#FEF2F2", alpha=0.60)
    ax_tl.axhspan(-2.25, -1.50, facecolor="#FEE2E2", alpha=0.65)

    # Highlight critical moments
    first_crit = True
    for ev in moments:
        ax_tl.axvspan(
            ev["start_sec"],
            ev["end_sec"],
            color="#EF4444",
            alpha=0.14,
            label="Critical Moment (Click-to-Seek)" if first_crit else "_nolegend_",
        )
        first_crit = False

    # Phase vertical dividers (Initial 20% | Mid 60% | Final 20%)
    p1_x, p3_x = dur * 0.20, dur * 0.80
    ax_tl.axvline(p1_x, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.75)
    ax_tl.axvline(p3_x, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.75)
    ax_tl.text(p1_x * 0.5, 1.13, "Initial (20%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#475569")
    ax_tl.text((p1_x + p3_x) * 0.5, 1.13, "Mid Conversation (60%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#475569")
    ax_tl.text((p3_x + dur) * 0.5, 1.13, "Final (20%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#475569")

    # Active speech as solid line + faint dotted bridge across silent pauses
    ct_raw_b, cv_raw_b = _break_on_silence(c_times, c_raw, gap_sec=6.0)
    ax_tl.plot(ct_raw_b, cv_raw_b, color="#E63946", linewidth=0.9, alpha=0.26, label="Customer Raw", zorder=2)
    _plot_with_silence_bridge(
        ax_tl,
        c_times,
        c_ema,
        color="#E63946",
        linewidth=2.6,
        label=f"Customer EMA (α={ema_alpha:.2f})",
        gap_sec=6.0,
        bridge_alpha=0.40,
    )
    _plot_with_silence_bridge(
        ax_tl,
        a_times,
        a_ema,
        color="#1D3557",
        linewidth=2.4,
        label=f"Agent EMA (α={ema_alpha:.2f})",
        gap_sec=6.0,
        bridge_alpha=0.34,
    )
    ax_tl.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)

    ax_tl.set_yticks([-2.0, -1.0, -0.5, 0.0, 1.0])
    ax_tl.set_yticklabels(["Angry (-2.0)", "Frustrated (-1.0)", "Sad (-0.5)", "Neutral (0.0)", "Happy (+1.0)"], fontsize=9)
    ax_tl.set_ylim(-2.25, 1.25)
    ax_tl.set_xlim(0, max(dur, 10.0))
    ax_tl.set_xlabel("Call Timeline (seconds) — solid = speaking, faint dotted = silent pause", fontsize=9.5)
    ax_tl.set_ylabel("Emotion Valence", fontsize=9.5, fontweight="bold")
    ax_tl.set_title("Dual-Track Emotion Timeline (Customer vs. Agent, EMA Smoothed)", fontsize=11.5, fontweight="bold", color="#1D3557", pad=8)
    ax_tl.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_tl.legend(loc="lower left", ncol=4, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # BLOCK 3 (Bottom Left): Phase-Based Customer Shift (Initial / Mid / Final)
    # ------------------------------------------------------------------
    ax_ph = fig.add_subplot(gs[2, 0])
    ax_ph.set_facecolor("#FFFFFF")
    means = [comp["v_cust_init"], comp["v_cust_mid"], comp["v_cust_final"]]
    phases = ["Initial\n(0–20%)", "Mid\n(20–80%)", "Final\n(80–100%)"]
    bar_cols = ["#E63946" if m < -0.6 else ("#F4A261" if m < -0.15 else "#2A9D8F") for m in means]
    bars = ax_ph.bar(phases, means, color=bar_cols, width=0.50, edgecolor="#1D3557", linewidth=1.0, alpha=0.88)
    ax_ph.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1.0)
    for bar, val in zip(bars, means):
        offset = 0.08 if val >= 0 else -0.18
        ax_ph.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + offset,
            f"{val:+.2f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=10,
            fontweight="bold",
            color="#1D3557",
        )
    shift = comp["valence_shift"]
    sh_col = "#2A9D8F" if shift >= 0 else "#D62828"
    sh_lbl = f"Shift {shift:+.2f} (De-escalation)" if shift >= 0 else f"Shift {shift:+.2f} (Degradation)"
    ax_ph.text(
        0.50,
        0.92,
        sh_lbl,
        transform=ax_ph.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color=sh_col,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=sh_col, lw=1.3),
    )
    ax_ph.set_ylim(-2.15, 1.35)
    ax_ph.set_yticks([-2.0, -1.0, -0.5, 0.0, 1.0])
    ax_ph.set_yticklabels(["Angry", "Frust.", "Sad", "Neutral", "Happy"], fontsize=8.5)
    ax_ph.set_title("Customer Emotion by Call Phase", fontsize=11, fontweight="bold", color="#1D3557")
    ax_ph.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # BLOCK 4 (Bottom Right): Per-Call Emotion Class Distribution (%)
    # ------------------------------------------------------------------
    ax_dist = fig.add_subplot(gs[2, 1])
    ax_dist.set_facecolor("#FFFFFF")
    emo_order = ["Angry", "Frustrated", "Sad", "Neutral", "Happy"]
    x = np.arange(len(emo_order))
    w = 0.36
    c_pcts = [dist["customer_pct"].get(e, 0.0) for e in emo_order]
    a_pcts = [dist["agent_pct"].get(e, 0.0) for e in emo_order]

    b_c = ax_dist.bar(x - w / 2, c_pcts, w, label="Customer %", color="#E63946", alpha=0.88, edgecolor="#1D3557", lw=0.7)
    b_a = ax_dist.bar(x + w / 2, a_pcts, w, label="Agent %", color="#1D3557", alpha=0.88, edgecolor="#1D3557", lw=0.7)
    for bars_grp in (b_c, b_a):
        for bar in bars_grp:
            h = bar.get_height()
            if h >= 1.0:
                ax_dist.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax_dist.set_xticks(x)
    ax_dist.set_xticklabels(emo_order, fontsize=9)
    ax_dist.set_ylim(0, 112)
    ax_dist.set_ylabel("% of Speaking Windows")
    ax_dist.set_title("Emotion Class Distribution (Customer vs. Agent)", fontsize=11, fontweight="bold", color="#1D3557")
    ax_dist.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax_dist.grid(axis="y", linestyle=":", alpha=0.45)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_plots(
    out_dir: Path,
    per_call_rows: list[dict[str, Any]],
    formula_metrics: dict[str, dict[str, Any]],
    export_data: dict[str, Any],
    smoothing_sweep: dict[str, dict[str, Any]],
    sample_curve: dict[str, Any],
    is_mock: bool,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    banner = "  [MOCK DEV FIXTURE — NOT FINAL THESIS DATA]" if is_mock else ""
    saved: list[Path] = []

    # 1. Formula comparison across 15 calls (legend cleanly above plot, centered Human QA markers)
    p1 = out_dir / "01_formula_comparison_15calls.png"
    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=300)
    labels = [f"#{r['call_code']}" for r in per_call_rows]
    x = np.arange(len(labels))
    w = 0.24

    s1 = [r["scores"]["S_peak_end"] for r in per_call_rows]
    s2 = [r["scores"]["S_full_avg"] for r in per_call_rows]
    s3 = [r["scores"]["S_hybrid"] for r in per_call_rows]
    hq = [r["human_qa"]["human_composite_1_5"] for r in per_call_rows]

    ax.bar(x - w, s1, w, label="Formula 1: Peak-End", color="#E76F51", alpha=0.92)
    ax.bar(x, s2, w, label="Formula 2: Full-Call Avg", color="#457B9D", alpha=0.92)
    ax.bar(x + w, s3, w, label="Formula 3: Hybrid + Flag", color="#2A9D8F", alpha=0.92)

    # Centered horizontal tick + diamond marker per call (no artificial trendline across independent calls)
    for i, val in enumerate(hq):
        ax.plot([x[i] - 1.45 * w, x[i] + 1.45 * w], [val, val], color="#0F172A", linewidth=2.0, zorder=5)
    ax.scatter(
        x,
        hq,
        marker="D",
        s=52,
        color="#0F172A",
        edgecolors="#FFFFFF",
        linewidths=0.9,
        zorder=6,
        label="Human QA (IQ+CSAT 1–5)",
    )

    for i, r in enumerate(per_call_rows):
        if r["supervisor_flag"]["flagged"]:
            top = max(s1[i], s2[i], s3[i], hq[i]) + 0.14
            ax.text(
                x[i],
                min(5.22, top),
                "FLAG",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#D62828", edgecolor="none"),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylim(0.8, 5.55)
    ax.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_ylabel("Service Quality Score (1.0 – 5.0)", fontweight="bold")
    ax.set_xlabel("Thai-H2H Call ID (15 Independent Calls)", fontweight="bold")
    ax.set_title(f"Comparison of 3 Scoring Formulas vs. Human QA (15 Calls){banner}", fontsize=12.5, fontweight="bold", pad=42)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.095), ncol=4, frameon=True, facecolor="white", fontsize=9.2)
    plt.tight_layout()
    plt.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Correlation scatter plots (3 formulas vs Human QA Composite 1-5) with key call labels
    p2 = out_dir / "02_correlation_scatter_3formulas.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=300, sharey=True)
    configs = [
        ("S_peak_end", "Formula 1: Peak-End", "#E76F51"),
        ("S_full_avg", "Formula 2: Full-Call Avg", "#457B9D"),
        ("S_hybrid", "Formula 3: Hybrid Multi-Factor", "#2A9D8F"),
    ]
    for ax, (key, title, col) in zip(axes, configs):
        xs = np.array([r["human_qa"]["human_composite_1_5"] for r in per_call_rows], dtype=float)
        ys = np.array([r["scores"][key] for r in per_call_rows], dtype=float)
        stats = formula_metrics["vs_human_composite"][key]
        ax.scatter(xs, ys, color=col, s=64, alpha=0.88, edgecolors="#1D3557", linewidth=0.8, zorder=4)
        ax.plot([1, 5], [1, 5], "--", color="#94A3B8", linewidth=1.1, label="Ideal y = x")
        if len(xs) >= 2 and np.std(xs) > 1e-6:
            slope, intercept = np.polyfit(xs, ys, 1)
            lx = np.linspace(1.0, 5.0, 50)
            ax.plot(lx, slope * lx + intercept, "-", color=col, linewidth=1.8, alpha=0.85)

        # Label extreme / most discrepant calls neatly
        errs = np.abs(ys - xs)
        highlight_idx = set(np.argsort(errs)[-3:].tolist() + [int(np.argmin(ys)), int(np.argmax(ys))])
        for hi in highlight_idx:
            ax.annotate(
                f"#{per_call_rows[hi]['call_code']}",
                (xs[hi], ys[hi]),
                xytext=(5, -9 if ys[hi] > 4.4 else 5),
                textcoords="offset points",
                fontsize=7.8,
                color="#334155",
            )

        rho = stats["spearman_rho"]
        pr = stats["pearson_r"]
        mae_v = stats["mae"]
        rho_s = f"{rho:.3f}" if rho is not None else "N/A"
        pr_s = f"{pr:.3f}" if pr is not None else "N/A"
        mae_s = f"{mae_v:.3f}" if mae_v is not None else "N/A"
        ax.text(
            0.05,
            0.94,
            f"Spearman ρ = {rho_s}\nPearson r = {pr_s}\nMAE = {mae_s}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"),
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Human QA Composite (1–5)")
        ax.set_xlim(1.0, 5.2)
        ax.set_ylim(1.0, 5.2)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("AI Formula Score (1–5)", fontweight="bold")
    fig.suptitle(f"Correlation with Human QA Across 15 Calls{banner}", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Class distribution (Raw votes vs Majority Vote with percentages & tie count)
    p3 = out_dir / "03_class_distribution.png"
    dist = export_data.get("metrics", {}).get("class_distribution", {})
    raw_c = dist.get("raw_counts", {})
    maj_c = dist.get("majority_counts", {})
    tie_count = sum(1 for s in export_data.get("segments", []) if s.get("is_tie"))
    emo_order = ["Angry", "Frustrated", "Sad", "Neutral", "Happy", "Unclear"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    bar_colors = ["#E63946", "#F4A261", "#9A8C98", "#8D99AE", "#2A9D8F", "#6C757D"]

    raw_vals = [raw_c.get(e, 0) for e in emo_order]
    raw_total = max(1, sum(raw_vals))
    maj_vals = [maj_c.get(e, 0) for e in emo_order]
    maj_total = max(1, sum(maj_vals))

    b1 = ax1.bar(emo_order, raw_vals, color=bar_colors, edgecolor="#1D3557", linewidth=0.8)
    for bar, val in zip(b1, raw_vals):
        pct = (val / raw_total) * 100.0
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(raw_vals) * 0.015, f"{val}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.3)
    ax1.set_ylim(0, max(raw_vals) * 1.18)
    ax1.set_title(f"Raw Annotator Votes ({raw_total:,} Votes)")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    b2 = ax2.bar(emo_order, maj_vals, color=bar_colors, edgecolor="#1D3557", linewidth=0.8)
    for bar, val in zip(b2, maj_vals):
        pct = (val / maj_total) * 100.0
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(maj_vals) * 0.015, f"{val}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.3)
    ax2.set_ylim(0, max(maj_vals) * 1.18)
    ax2.set_title(f"Majority-Vote Ground Truth ({maj_total} Consensus + {tie_count} Ties)")
    ax2.set_ylabel("Segments")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(f"Thai-H2H 15-Call Emotion Class Distribution{banner}", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. EMA smoothing comparison (with emotion Y-axis labels, soft bands, and silence breaks)
    p4 = out_dir / "04_ema_smoothing_comparison.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1]})
    ax1.axhspan(0.40, 1.25, facecolor="#E8F5E9", alpha=0.45)
    ax1.axhspan(-0.25, 0.40, facecolor="#F8FAFC", alpha=0.55)
    ax1.axhspan(-0.75, -0.25, facecolor="#FFF7ED", alpha=0.45)
    ax1.axhspan(-1.50, -0.75, facecolor="#FEF2F2", alpha=0.50)
    ax1.axhspan(-2.25, -1.50, facecolor="#FEE2E2", alpha=0.55)

    t_raw, v_raw = _break_on_silence(sample_curve["times"], sample_curve["raw"], gap_sec=6.0)
    ax1.plot(t_raw, v_raw, color="#94A3B8", linewidth=1.0, alpha=0.65, label="Raw Window Valence", zorder=2)
    _plot_with_silence_bridge(
        ax1,
        sample_curve["times"],
        sample_curve["ma"],
        color="#457B9D",
        linewidth=1.8,
        linestyle="--",
        label="Moving Average (w=5)",
        gap_sec=6.0,
        bridge_alpha=0.28,
    )
    _plot_with_silence_bridge(
        ax1,
        sample_curve["times"],
        sample_curve["ema"],
        color="#E63946",
        linewidth=2.4,
        label=f"EMA (α={sample_curve['best_alpha']:.2f})",
        gap_sec=6.0,
        bridge_alpha=0.40,
    )
    ax1.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)
    ax1.set_yticks([-2.0, -1.0, -0.5, 0.0, 1.0])
    ax1.set_yticklabels(["Angry (-2.0)", "Frustrated (-1.0)", "Sad (-0.5)", "Neutral (0.0)", "Happy (+1.0)"], fontsize=8.8)
    ax1.set_ylim(-2.25, 1.25)
    ax1.set_xlabel("Call Timeline (seconds) — solid = speaking, dotted = silent pause")
    ax1.set_ylabel("Customer Emotion Valence")
    ax1.set_title(f"Smoothing Example: Call #{sample_curve['call_code']}")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)

    methods = list(smoothing_sweep.keys())
    maes = [smoothing_sweep[m]["mae"] or 0.0 for m in methods]
    rmses = [smoothing_sweep[m]["rmse"] or 0.0 for m in methods]
    mx = np.arange(len(methods))
    mw = 0.36
    ax2.bar(mx - mw / 2, maes, mw, label="MAE", color="#2A9D8F")
    ax2.bar(mx + mw / 2, rmses, mw, label="RMSE", color="#1D3557")
    ax2.set_xticks(mx)
    ax2.set_xticklabels(methods, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Error vs. Utterance Ground Truth")
    ax2.set_title("Smoothing Method Sweep (15 Calls)")
    ax2.legend()
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(f"Raw vs. Moving Average vs. EMA Smoothing Evaluation{banner}", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def build_markdown_report(summary: dict[str, Any]) -> str:
    is_mock = summary["is_mock"]
    lines: list[str] = []
    lines.append("# 15-Call Scoring & EMA Evaluation Report (Project 2)")
    lines.append("")
    if is_mock:
        lines.append("> **[WARNING] MOCK DEV FIXTURE ONLY:** Generated from synthetic 3-annotator test fixture (`mock_dev_fixture`). Re-run with real 3-annotator export before putting numbers into the final thesis report.")
        lines.append("")
    lines.append(f"- **Mode:** `{summary['mode']}`")
    lines.append(f"- **Export Source:** `{summary['export_json']}`")
    lines.append(f"- **Best EMA Alpha:** `{summary['best_ema_alpha']}`")
    lines.append(f"- **Flagged Calls:** `{summary['flagged_calls_count']} / {len(summary['per_call'])}`")
    lines.append("")

    if summary.get("layer1_ser"):
        l1 = summary["layer1_ser"]
        lines.append("## Layer 1 — Utterance-Level SER vs. Majority Vote")
        lines.append(f"- Evaluated Utterances: `{l1['evaluated_utterances']}` (Skipped ties: `{l1['skipped_ties']}`, Unclear: `{l1['skipped_unclear']}`)")
        lines.append(f"- **Accuracy:** `{l1['accuracy']*100:.2f}%` | **Macro-F1:** `{l1['macro_f1']*100:.2f}%`")
        lines.append("")

    lines.append("## Layer 2 — Signal Smoothing Comparison (Raw vs. MA vs. EMA)")
    lines.append("| Method | MAE | RMSE | Evaluated Points |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for method, stats in summary["layer2_smoothing"].items():
        mae_s = f"{stats['mae']:.4f}" if stats["mae"] is not None else "N/A"
        rmse_s = f"{stats['rmse']:.4f}" if stats["rmse"] is not None else "N/A"
        lines.append(f"| `{method}` | {mae_s} | {rmse_s} | {stats['n']} |")
    lines.append("")

    lines.append("## Layer 3 — 3 Scoring Formulas vs. Human QA")
    for target_name, label in [
        ("vs_human_composite", "Human QA Composite (50% IQ 1–5 + 50% CSAT rescaled 1–5)"),
        ("vs_human_csat_1_5", "Human Client Satisfaction (rescaled 0–10 -> 1–5)"),
        ("vs_human_iq_1_5", "Human Interaction Quality (1–5)"),
    ]:
        lines.append(f"### Target: {label}")
        lines.append("| Formula | Spearman $\\rho$ | Pearson $r$ | MAE | RMSE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for fname in ("S_peak_end", "S_full_avg", "S_hybrid"):
            st = summary["layer3_formulas"][target_name][fname]
            rho = f"{st['spearman_rho']:.4f}" if st["spearman_rho"] is not None else "N/A (constant target)"
            pr = f"{st['pearson_r']:.4f}" if st["pearson_r"] is not None else "N/A (constant target)"
            mae_s = f"{st['mae']:.4f}" if st["mae"] is not None else "N/A"
            rmse_s = f"{st['rmse']:.4f}" if st["rmse"] is not None else "N/A"
            lines.append(f"| `{fname}` | {rho} | {pr} | {mae_s} | {rmse_s} |")
        lines.append("")

    lines.append("## Per-Call Breakdown (15 Calls)")
    lines.append("| Call | Category | Peak-End | Full-Avg | Hybrid | Human Comp | Shift | Flag |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in summary["per_call"]:
        sc = row["scores"]
        hq = row["human_qa"]["human_composite_1_5"]
        shift = row["components"]["valence_shift"]
        flag_s = "FLAG" if row["supervisor_flag"]["flagged"] else "OK"
        lines.append(
            f"| `#{row['call_code']}` | {row['category']} | {sc['S_peak_end']:.2f} | {sc['S_full_avg']:.2f} | {sc['S_hybrid']:.2f} | {hq:.2f} | {shift:+.2f} | {flag_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EMA smoothing and 3 scoring formulas across 15 Thai-H2H calls")
    parser.add_argument("--export_json", type=Path, default=DEFAULT_EXPORT_JSON, help="Path to full_export.json")
    parser.add_argument("--audio_dir", type=Path, default=DEFAULT_AUDIO_DIR, help="Path to ThaiH2H_selected_15/audiofiles")
    parser.add_argument("--model_path", type=Path, default=None, help="Path to trained Wav2Vec2 .pt checkpoint (runs real inference)")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--from_labels_only", action="store_true", help="Evaluate formulas directly from exported segment labels (no GPU/torch)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--plot_calls",
        nargs="*",
        default=None,
        help="Optional call_codes to render 1-page single-call summaries for (default: most flagged + best de-escalation call)",
    )
    args = parser.parse_args()

    if not args.export_json.is_file():
        raise FileNotFoundError(f"Export JSON not found: {args.export_json}")
    if args.model_path is None and not args.from_labels_only:
        print("No --model_path supplied; defaulting to --from_labels_only verification mode.")
        args.from_labels_only = True

    export_data = json.loads(args.export_json.read_text(encoding="utf-8"))
    is_mock = bool(export_data.get("is_mock", False))
    calls = export_data.get("calls", [])
    segs_by_call = _segments_by_call(export_data)
    human_qa = _human_qa_by_call(export_data)

    layer1_ser: dict[str, Any] | None = None
    timelines: dict[int, dict[str, Any]] = {}

    if not args.from_labels_only and args.model_path is not None:
        mode = f"wav2vec_inference ({args.model_path.name})"
        inf_by_call = run_wav2vec_inference_for_calls(
            calls=calls,
            segs_by_call=segs_by_call,
            audio_dir=args.audio_dir,
            model_path=args.model_path,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        layer1_ser = evaluate_utterance_layer1(calls, segs_by_call, inf_by_call)
        for call in calls:
            cid = int(call["id"])
            inf = inf_by_call[cid]
            segs = segs_by_call.get(cid, [])
            timelines[cid] = {
                "cust_times": inf["cust_times"],
                "cust_raw": inf["cust_valences"],
                "cust_truth": align_truth_at_times(inf["cust_times"], segs, "Customer"),
                "cust_emotions": inf["cust_emotions"],
                "agent_times": inf["agent_times"],
                "agent_raw": inf["agent_valences"],
                "agent_truth": align_truth_at_times(inf["agent_times"], segs, "Agent"),
                "agent_emotions": inf["agent_emotions"],
            }
    else:
        mode = "labels_only_verification"
        rng = random.Random(20261214)
        for call in calls:
            cid = int(call["id"])
            segs = segs_by_call.get(cid, [])
            c_t, c_truth, c_e = build_ground_truth_timeline(segs, "Customer", step_sec=1.0)
            a_t, a_truth, a_e = build_ground_truth_timeline(segs, "Agent", step_sec=1.0)
            # Simulate realistic window-level jitter around utterance truth to benchmark Raw vs MA vs EMA
            c_raw = [max(-2.0, min(1.0, v + rng.gauss(0.0, 0.22))) for v in c_truth]
            a_raw = [max(-2.0, min(1.0, v + rng.gauss(0.0, 0.14))) for v in a_truth]
            timelines[cid] = {
                "cust_times": c_t,
                "cust_raw": c_raw,
                "cust_truth": c_truth,
                "cust_emotions": c_e,
                "agent_times": a_t,
                "agent_raw": a_raw,
                "agent_truth": a_truth,
                "agent_emotions": a_e,
            }

    # Layer 2: Smoothing Sweep (Raw vs MA vs EMA alphas)
    method_preds: dict[str, list[float]] = {"Raw": [], "MA (w=5)": []}
    for alpha in EMA_ALPHAS:
        method_preds[f"EMA ({alpha:.2f})"] = []
    truth_all: list[float | None] = []

    for call in calls:
        cid = int(call["id"])
        tl = timelines[cid]
        for raw, tr in [(tl["cust_raw"], tl["cust_truth"]), (tl["agent_raw"], tl["agent_truth"])]:
            if not raw:
                continue
            truth_all.extend(tr)
            method_preds["Raw"].extend(smooth_raw(raw))
            method_preds["MA (w=5)"].extend(smooth_moving_average(raw, window_len=5))
            for alpha in EMA_ALPHAS:
                method_preds[f"EMA ({alpha:.2f})"].extend(smooth_ema(raw, alpha=alpha))

    smoothing_sweep = {
        name: compute_curve_errors(preds, truth_all) for name, preds in method_preds.items()
    }
    best_alpha = min(
        EMA_ALPHAS,
        key=lambda a: (
            smoothing_sweep[f"EMA ({a:.2f})"]["mae"]
            if smoothing_sweep[f"EMA ({a:.2f})"]["mae"] is not None
            else float("inf")
        ),
    )

    # Layer 3: Evaluate 3 Scoring Formulas across all 15 calls using best EMA alpha
    per_call_rows: list[dict[str, Any]] = []
    for call in calls:
        cid = int(call["id"])
        tl = timelines[cid]
        # In labels_only mode, score directly on the clean utterance timeline so formulas reflect exact labels;
        # in model inference mode, score on the raw model window curve smoothed with best EMA alpha.
        c_input = tl["cust_truth"] if args.from_labels_only else tl["cust_raw"]
        a_input = tl["agent_truth"] if args.from_labels_only else tl["agent_raw"]
        scored = compute_three_scoring_formulas(
            cust_times=tl["cust_times"],
            cust_valences=c_input,
            agent_times=tl["agent_times"],
            agent_valences=a_input,
            total_duration=float(call["duration_sec"]),
            cust_emotions=tl["cust_emotions"],
            agent_emotions=tl["agent_emotions"],
            smoothing="ema",
            ema_alpha=best_alpha,
        )
        per_call_rows.append(
            {
                "call_id": cid,
                "call_code": str(call["call_code"]),
                "category": str(call["category"]),
                "duration_sec": float(call["duration_sec"]),
                "human_qa": human_qa[cid],
                **scored,
            }
        )

    targets = {
        "vs_human_composite": [r["human_qa"]["human_composite_1_5"] for r in per_call_rows],
        "vs_human_csat_1_5": [r["human_qa"]["csat_rescaled_1_5"] for r in per_call_rows],
        "vs_human_iq_1_5": [r["human_qa"]["iq_mean_1_5"] for r in per_call_rows],
    }
    layer3_formulas: dict[str, dict[str, Any]] = {}
    for tname, hvals in targets.items():
        layer3_formulas[tname] = {
            fname: evaluate_formula_vs_human([r["scores"][fname] for r in per_call_rows], hvals)
            for fname in ("S_peak_end", "S_full_avg", "S_hybrid")
        }

    # Pick most expressive call (highest valence variance) for the smoothing plot example
    sample_call = max(
        per_call_rows,
        key=lambda r: (
            max(timelines[r["call_id"]]["cust_raw"]) - min(timelines[r["call_id"]]["cust_raw"])
            if timelines[r["call_id"]]["cust_raw"]
            else 0.0
        ),
    )
    scid = sample_call["call_id"]
    sample_raw = timelines[scid]["cust_raw"]
    sample_curve = {
        "call_code": sample_call["call_code"],
        "times": timelines[scid]["cust_times"],
        "raw": sample_raw,
        "ma": smooth_moving_average(sample_raw, window_len=5),
        "ema": smooth_ema(sample_raw, alpha=best_alpha),
        "best_alpha": best_alpha,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_plots = save_plots(
        out_dir=args.output_dir,
        per_call_rows=per_call_rows,
        formula_metrics=layer3_formulas,
        export_data=export_data,
        smoothing_sweep=smoothing_sweep,
        sample_curve=sample_curve,
        is_mock=is_mock,
    )

    # Generate 1-page Single-Call Summary charts (default: lowest hybrid/flagged + best positive shift)
    if args.plot_calls:
        target_codes = set(str(c) for c in args.plot_calls)
        selected_rows = [r for r in per_call_rows if r["call_code"] in target_codes]
    else:
        worst_row = min(per_call_rows, key=lambda r: r["scores"]["S_hybrid"])
        best_deesc = max(per_call_rows, key=lambda r: (r["components"]["valence_shift"], r["scores"]["S_hybrid"]))
        selected_rows = [worst_row]
        if best_deesc["call_id"] != worst_row["call_id"]:
            selected_rows.append(best_deesc)

    for row in selected_rows:
        out_p = args.output_dir / f"single_call_summary_{row['call_code']}.png"
        saved_plots.append(
            save_single_call_summary_plot(
                out_path=out_p,
                call_row=row,
                timeline=timelines[row["call_id"]],
                ema_alpha=best_alpha,
                from_labels_only=args.from_labels_only,
                is_mock=is_mock,
            )
        )

    summary = {
        "is_mock": is_mock,
        "mode": mode,
        "export_json": str(args.export_json),
        "best_ema_alpha": best_alpha,
        "flagged_calls_count": sum(1 for r in per_call_rows if r["supervisor_flag"]["flagged"]),
        "layer1_ser": layer1_ser,
        "layer2_smoothing": smoothing_sweep,
        "layer3_formulas": layer3_formulas,
        "per_call": per_call_rows,
        "plots": [str(p) for p in saved_plots],
    }

    json_out = args.output_dir / "scoring_summary.json"
    md_out = args.output_dir / "scoring_report.md"
    json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(build_markdown_report(summary), encoding="utf-8")

    print("=" * 72)
    print(f"15-Call Evaluation Complete ({mode})")
    print(f"Best EMA alpha : {best_alpha} (MAE={smoothing_sweep[f'EMA ({best_alpha:.2f})']['mae']})")
    print(f"Flagged calls  : {summary['flagged_calls_count']} / {len(per_call_rows)}")
    for fname in ("S_peak_end", "S_full_avg", "S_hybrid"):
        st = layer3_formulas["vs_human_composite"][fname]
        print(f"  {fname:12s} vs Human Composite -> rho={st['spearman_rho']}, r={st['pearson_r']}, MAE={st['mae']}")
    print(f"Summary JSON   : {json_out}")
    print(f"Markdown Report: {md_out}")
    for p in saved_plots:
        print(f"Plot saved     : {p}")
    print("=" * 72)


if __name__ == "__main__":
    main()
