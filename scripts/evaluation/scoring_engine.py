#!/usr/bin/env python3
"""
Research-backed Call Center QA Scoring Engine, EMA Smoothing, Role Assignment,
and Statistical Evaluation utilities (pure Python + stdlib; zero heavy ML deps).

References (see Project_1_Obsidian/References-and-Scoring-Rubric.md):
- Russell (1980): Continuous Valence mapping of discrete emotions.
- Kahneman et al. (1993) & Verhoef et al. (2004): Formula 1 (S_peak_end).
- Ando et al. (2020) & Feng & Devillers (2023): Formula 2 (S_full_avg).
- Feng & Devillers (2023), Verhoef et al. (2004), Lee & Narayanan (2005): Formula 3 (S_hybrid + Supervisor Flag).
- Schmitt & Ultes (2015): 1.0 - 5.0 Interaction Quality alignment scale.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

CLASSES: tuple[str, ...] = ("Angry", "Frustrated", "Happy", "Neutral", "Sad")

VALENCE_MAP: dict[str, float] = {
    "Angry": -2.0,
    "Frustrated": -1.0,
    "Sad": -0.5,
    "Neutral": 0.0,
    "Happy": 1.0,
}

VALENCE_MIN: float = -2.0
VALENCE_MAX: float = 1.0
VALENCE_SPAN: float = VALENCE_MAX - VALENCE_MIN  # 3.0


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def valence_to_unit(v: float) -> float:
    """Normalize continuous valence [-2.0, +1.0] linearly to [0.0, 1.0]."""
    return clamp((float(v) - VALENCE_MIN) / VALENCE_SPAN, 0.0, 1.0)


def unit_to_scale_1_5(u: float) -> float:
    """Map [0.0, 1.0] linearly onto Schmitt & Ultes (2015) [1.0, 5.0] scale."""
    return clamp(1.0 + 4.0 * clamp(u, 0.0, 1.0), 1.0, 5.0)


def emotion_to_valence(emotion: str | None) -> float | None:
    if emotion is None:
        return None
    return VALENCE_MAP.get(emotion)


def valence_to_discrete_emotion(v: float) -> str:
    if v < -1.5:
        return "Angry"
    if v < -0.75:
        return "Frustrated"
    if v < -0.25:
        return "Sad"
    if v < 0.40:
        return "Neutral"
    return "Happy"


# ---------------------------------------------------------------------------
# Signal Smoothing (Raw vs. Moving Average vs. EMA)
# ---------------------------------------------------------------------------


def smooth_raw(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values]


def smooth_moving_average(values: Sequence[float], window_len: int = 5) -> list[float]:
    """Centered moving average preserving boundary values (Project 1 baseline)."""
    n = len(values)
    if n == 0:
        return []
    w = max(1, int(window_len))
    if n < w or w == 1:
        return [float(v) for v in values]

    half = w // 2
    out: list[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    out[0] = float(values[0])
    out[-1] = float(values[-1])
    return out


def smooth_ema(values: Sequence[float], alpha: float = 0.30) -> list[float]:
    """Causal Exponential Moving Average: s_t = alpha * x_t + (1 - alpha) * s_{t-1}."""
    if not values:
        return []
    a = clamp(alpha, 0.01, 1.0)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(a * float(v) + (1.0 - a) * out[-1])
    return out


def compute_curve_errors(pred: Sequence[float], truth: Sequence[float]) -> dict[str, float | None]:
    pairs = [(float(p), float(t)) for p, t in zip(pred, truth) if p is not None and t is not None]
    if not pairs:
        return {"mae": None, "rmse": None, "n": 0}
    abs_err = [abs(p - t) for p, t in pairs]
    sq_err = [(p - t) ** 2 for p, t in pairs]
    n = len(pairs)
    return {
        "mae": round(sum(abs_err) / n, 6),
        "rmse": round(math.sqrt(sum(sq_err) / n), 6),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Automatic Role Assignment (Mono Audio / Diarization)
# ---------------------------------------------------------------------------

AGENT_GREETING_HINTS: tuple[str, ...] = (
    "สวัสดี",
    "ยินดีให้บริการ",
    "คอลเซนเตอร์",
    "รับสาย",
    "ดูแล",
    "สอบถามข้อมูล",
    "ทรู",
    "เอไอเอส",
    "ดีแทค",
    "ศูนย์บริการ",
)


def assign_roles_from_turns(
    turns: Sequence[dict[str, Any]],
    opening_window_sec: float = 15.0,
    swap_roles: bool = False,
) -> dict[str, str]:
    """
    Identify which diarized speaker label is Agent vs. Customer on Mono audio.

    Heuristic:
    1. Prefer speaker with greeting cues (if transcript available) inside first 15s.
    2. Otherwise assign the first speaker speaking within `opening_window_sec` as Agent
       (standard Thai call-center greeting protocol).
    3. Allows deterministic `swap_roles=True` override for UI/manual correction.
    """
    speakers: list[str] = []
    for t in turns:
        spk = str(t.get("speaker", ""))
        if spk and spk not in speakers:
            speakers.append(spk)

    if not speakers:
        return {}
    if len(speakers) == 1:
        role = "Customer" if swap_roles else "Agent"
        return {speakers[0]: role}

    opening_turns = [t for t in turns if float(t.get("start_sec", 0.0)) <= opening_window_sec]
    if not opening_turns:
        opening_turns = list(turns[:2])

    greeting_scores: dict[str, int] = {spk: 0 for spk in speakers}
    for t in opening_turns:
        text = str(t.get("transcript", "") or "")
        spk = str(t.get("speaker", ""))
        if spk in greeting_scores and text:
            greeting_scores[spk] += sum(1 for kw in AGENT_GREETING_HINTS if kw in text)

    best_spk = max(speakers, key=lambda s: greeting_scores[s])
    if greeting_scores[best_spk] > 0:
        agent_spk = best_spk
    else:
        first_turn = min(opening_turns, key=lambda t: float(t.get("start_sec", 0.0)))
        agent_spk = str(first_turn.get("speaker", speakers[0]))

    mapping: dict[str, str] = {}
    for spk in speakers:
        is_agent = spk == agent_spk
        if swap_roles:
            is_agent = not is_agent
        mapping[spk] = "Agent" if is_agent else "Customer"
    return mapping


# ---------------------------------------------------------------------------
# Critical Moments Extractor (for Audio-Synced Dashboard Highlights)
# ---------------------------------------------------------------------------


def extract_critical_moments(
    times: Sequence[float],
    valences: Sequence[float],
    emotions: Sequence[str] | None,
    speaker: str,
    threshold: float = -0.75,
    merge_gap_sec: float = 3.0,
) -> list[dict[str, Any]]:
    """Group contiguous negative valence dips into clickable timeline events."""
    events: list[dict[str, Any]] = []
    n = min(len(times), len(valences))
    for i in range(n):
        v = float(valences[i])
        if v > threshold:
            continue
        t = float(times[i])
        emo = emotions[i] if (emotions and i < len(emotions)) else valence_to_discrete_emotion(v)
        if events and events[-1]["speaker"] == speaker and (t - events[-1]["end_sec"]) <= merge_gap_sec:
            ev = events[-1]
            ev["end_sec"] = round(t, 2)
            if v < ev["min_valence"]:
                ev["min_valence"] = round(v, 4)
                ev["peak_sec"] = round(t, 2)
                ev["emotion"] = emo
            ev["window_count"] += 1
        else:
            events.append(
                {
                    "speaker": speaker,
                    "start_sec": round(max(0.0, t - 1.0), 2),
                    "end_sec": round(t + 1.0, 2),
                    "peak_sec": round(t, 2),
                    "min_valence": round(v, 4),
                    "emotion": emo,
                    "window_count": 1,
                }
            )
    return events


# ---------------------------------------------------------------------------
# 3 Research-Backed Scoring Formulas (All Aligned on [1.0, 5.0])
# ---------------------------------------------------------------------------


def _safe_mean(vals: Sequence[float], default: float = 0.0) -> float:
    return float(sum(vals) / len(vals)) if vals else float(default)


def compute_three_scoring_formulas(
    cust_times: Sequence[float],
    cust_valences: Sequence[float],
    agent_times: Sequence[float],
    agent_valences: Sequence[float],
    total_duration: float,
    cust_emotions: Sequence[str] | None = None,
    agent_emotions: Sequence[str] | None = None,
    smoothing: str = "ema",
    ema_alpha: float = 0.30,
    ma_window: int = 5,
) -> dict[str, Any]:
    """
    Evaluate a single call using all 3 research-backed formulas on a [1.0, 5.0] scale.

    Returns detailed per-formula scores, sub-components, class distribution,
    Supervisor Flag status/reasons, and critical timeline moments.
    """
    c_times = [float(t) for t in cust_times]
    a_times = [float(t) for t in agent_times]
    c_raw = [float(v) for v in cust_valences]
    a_raw = [float(v) for v in agent_valences]

    if smoothing == "ema":
        c_vals = smooth_ema(c_raw, alpha=ema_alpha)
        a_vals = smooth_ema(a_raw, alpha=ema_alpha)
    elif smoothing == "ma":
        c_vals = smooth_moving_average(c_raw, window_len=ma_window)
        a_vals = smooth_moving_average(a_raw, window_len=ma_window)
    else:
        c_vals = smooth_raw(c_raw)
        a_vals = smooth_raw(a_raw)

    dur = max(
        float(total_duration),
        max(c_times, default=0.0),
        max(a_times, default=0.0),
        1.0,
    )

    # Edge-case guards (silent or single-speaker calls)
    if not c_vals:
        c_vals = [0.0]
        c_times = [0.0]
    if not a_vals:
        a_vals = [0.0]
        a_times = [0.0]

    c_emos = (
        list(cust_emotions)
        if cust_emotions and len(cust_emotions) == len(c_vals)
        else [valence_to_discrete_emotion(v) for v in c_vals]
    )
    a_emos = (
        list(agent_emotions)
        if agent_emotions and len(agent_emotions) == len(a_vals)
        else [valence_to_discrete_emotion(v) for v in a_vals]
    )

    # Phase boundaries (Initial 20%, Mid 60%, Final 20%)
    p1_cut = dur * 0.20
    p3_cut = dur * 0.80

    p1_vals = [v for t, v in zip(c_times, c_vals) if t <= p1_cut]
    p2_vals = [v for t, v in zip(c_times, c_vals) if p1_cut < t <= p3_cut]
    p3_vals = [v for t, v in zip(c_times, c_vals) if t > p3_cut]

    v_init = _safe_mean(p1_vals, default=c_vals[0])
    v_mid = _safe_mean(p2_vals, default=_safe_mean(c_vals))
    v_final = _safe_mean(p3_vals, default=c_vals[-1])
    v_min = min(c_vals)
    v_cust_mean = _safe_mean(c_vals)
    shift = v_final - v_init

    # Time-in-Non-Negative State for customer (v >= -0.5 -> Neutral/Happy/mild Sad)
    cust_nonneg_ratio = sum(1 for v in c_vals if v >= -0.5) / len(c_vals)

    # Agent composure stats
    v_agent_mean = _safe_mean(a_vals)
    n_agent = len(a_emos)
    agent_angry_ratio = sum(1 for e in a_emos if e == "Angry") / n_agent
    agent_frust_ratio = sum(1 for e in a_emos if e == "Frustrated") / n_agent
    agent_neg_ratio = sum(1 for v in a_vals if v < -0.5) / len(a_vals)

    u_agent_composure = clamp(
        0.60 * valence_to_unit(v_agent_mean) + 0.40 * (1.0 - agent_neg_ratio),
        0.0,
        1.0,
    )
    s_agent_composure = unit_to_scale_1_5(u_agent_composure)

    # -----------------------------------------------------------------------
    # Formula 1: S_peak_end (Peak-End Rule & De-escalation)
    # Verhoef et al. (2004); Kahneman et al. (1993)
    # -----------------------------------------------------------------------
    v_peak_end = 0.50 * v_final + 0.30 * v_min + 0.20 * v_init
    base_peak_end = unit_to_scale_1_5(valence_to_unit(v_peak_end))
    deescalation_adj = 0.50 * clamp(shift, -1.5, 1.5)
    agent_penalty = 1.50 * agent_angry_ratio + 0.50 * agent_frust_ratio
    s_peak_end = clamp(base_peak_end + deescalation_adj - agent_penalty, 1.0, 5.0)

    # -----------------------------------------------------------------------
    # Formula 2: S_full_avg (Full-Call Average & Time-in-State)
    # Ando et al. (2020); Feng & Devillers (2023)
    # -----------------------------------------------------------------------
    u_cust_avg = valence_to_unit(v_cust_mean)
    full_avg_composite = (
        0.45 * u_cust_avg
        + 0.30 * cust_nonneg_ratio
        + 0.25 * u_agent_composure
    )
    s_full_avg = unit_to_scale_1_5(full_avg_composite)

    # -----------------------------------------------------------------------
    # Formula 3: S_hybrid (Hybrid Multi-Factor + Supervisor Flag)
    # Feng & Devillers (2023); Verhoef et al. (2004); Lee & Narayanan (2005)
    # -----------------------------------------------------------------------
    flag_reasons: list[str] = []
    if agent_angry_ratio > 0.05:
        flag_reasons.append(f"Agent hostile tone ({agent_angry_ratio * 100:.1f}% Angry windows)")
    if agent_frust_ratio > 0.25:
        flag_reasons.append(f"Agent sustained frustration ({agent_frust_ratio * 100:.1f}% Frustrated windows)")
    if shift <= -0.50 and v_final < -0.40:
        flag_reasons.append(f"Service degradation (shift {shift:+.2f}, closing valence {v_final:+.2f})")
    if v_min <= -1.25 and v_final < -0.40:
        flag_reasons.append(f"Severe unresolved customer distress (peak {v_min:+.2f}, closing {v_final:+.2f})")

    flagged = len(flag_reasons) > 0
    flag_penalty = 0.0
    if agent_angry_ratio > 0.05:
        flag_penalty += 0.50
    if shift <= -0.50 and v_final < -0.40:
        flag_penalty += 0.30

    s_hybrid_raw = 0.40 * s_full_avg + 0.35 * s_peak_end + 0.25 * s_agent_composure - flag_penalty
    s_hybrid = clamp(s_hybrid_raw, 1.0, 5.0)

    # Class distributions (percentage of windows)
    cust_dist = {
        emo: round((sum(1 for e in c_emos if e == emo) / len(c_emos)) * 100.0, 2)
        for emo in CLASSES
    }
    agent_dist = {
        emo: round((sum(1 for e in a_emos if e == emo) / len(a_emos)) * 100.0, 2)
        for emo in CLASSES
    }

    critical_moments = (
        extract_critical_moments(c_times, c_vals, c_emos, speaker="Customer", threshold=-0.75)
        + extract_critical_moments(a_times, a_vals, a_emos, speaker="Agent", threshold=-0.60)
    )
    critical_moments.sort(key=lambda ev: ev["start_sec"])

    return {
        "smoothing": smoothing,
        "ema_alpha": ema_alpha if smoothing == "ema" else None,
        "scores": {
            "S_peak_end": round(s_peak_end, 3),
            "S_full_avg": round(s_full_avg, 3),
            "S_hybrid": round(s_hybrid, 3),
        },
        "components": {
            "S_agent_composure": round(s_agent_composure, 3),
            "v_cust_init": round(v_init, 4),
            "v_cust_mid": round(v_mid, 4),
            "v_cust_final": round(v_final, 4),
            "v_cust_min": round(v_min, 4),
            "v_cust_mean": round(v_cust_mean, 4),
            "valence_shift": round(shift, 4),
            "cust_nonneg_pct": round(cust_nonneg_ratio * 100.0, 2),
            "v_agent_mean": round(v_agent_mean, 4),
            "agent_angry_pct": round(agent_angry_ratio * 100.0, 2),
            "agent_frustrated_pct": round(agent_frust_ratio * 100.0, 2),
            "agent_neg_pct": round(agent_neg_ratio * 100.0, 2),
            "deescalation_adj": round(deescalation_adj, 4),
            "agent_penalty": round(agent_penalty, 4),
            "flag_penalty": round(flag_penalty, 4),
        },
        "supervisor_flag": {
            "flagged": flagged,
            "reasons": flag_reasons,
        },
        "class_distribution": {
            "customer_pct": cust_dist,
            "agent_pct": agent_dist,
        },
        "critical_moments": critical_moments,
    }


# ---------------------------------------------------------------------------
# Correlation & Error Metrics (Pure Python)
# ---------------------------------------------------------------------------


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 6)


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def evaluate_formula_vs_human(
    predicted_scores: Sequence[float],
    human_scores: Sequence[float],
) -> dict[str, float | None]:
    if len(predicted_scores) != len(human_scores) or not predicted_scores:
        return {"spearman_rho": None, "pearson_r": None, "mae": None, "rmse": None, "n": 0}
    errs = compute_curve_errors(predicted_scores, human_scores)
    return {
        "spearman_rho": spearman_rho(predicted_scores, human_scores),
        "pearson_r": pearson_r(predicted_scores, human_scores),
        "mae": errs["mae"],
        "rmse": errs["rmse"],
        "n": len(predicted_scores),
    }
