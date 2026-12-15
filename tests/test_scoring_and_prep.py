"""Unit tests for ThaiSER majority_emo prep and 3-formula Call Center QA scoring engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from scripts.data_prep.organize_thaiser import normalize_emotion, organize_dataset
from scripts.evaluation.scoring_engine import (
    assign_roles_from_turns,
    compute_three_scoring_formulas,
    evaluate_formula_vs_human,
    extract_critical_moments,
    pearson_r,
    smooth_ema,
    smooth_moving_average,
    spearman_rho,
)


def test_normalize_emotion_handles_aliases_and_ties() -> None:
    assert normalize_emotion("Frustrated") == "Frustrated"
    assert normalize_emotion("angry") == "Angry"
    assert normalize_emotion(["Happy"]) == "Happy"
    assert normalize_emotion(["Angry", "Frustrated"]) is None
    assert normalize_emotion("None") is None
    assert normalize_emotion("No agreement") is None
    assert normalize_emotion("Other") is None


def test_organize_thaiser_majority_emo_manifest(tmp_path: Path) -> None:
    thaiser = tmp_path / "ThaiSER"
    (thaiser / "studio1").mkdir(parents=True)
    f1 = thaiser / "studio1" / "s001_con_actor001_script1_1_1.flac"
    f2 = thaiser / "studio1" / "s001_clip_actor001_script1_1_1.flac"
    f3 = thaiser / "studio1" / "s002_con_actor002_impro1_1_1.flac"
    for f in (f1, f2, f3):
        f.write_bytes(b"fake-flac")

    labels = {
        "s001_con_actor001_script1_1_1.flac": [
            {"assigned_emo": "Angry", "majority_emo": "Frustrated"}
        ],
        "s002_con_actor002_impro1_1_1.flac": [
            {"assigned_emo": "Sad", "majority_emo": "None"}
        ],
    }
    (thaiser / "emotion_label.json").write_text(json.dumps(labels), encoding="utf-8")

    out = tmp_path / "cleaned_maj"
    summary = organize_dataset(
        dataset_dir=tmp_path,
        thaiser_dir=thaiser,
        output_dir=out,
        label_source="majority_emo",
        mic="con",
        mode="manifest_only",
    )
    assert summary["total_included"] == 1
    assert summary["total_per_emotion"]["Frustrated"] == 1
    assert summary["skipped"]["mic_filtered"] == 1
    assert summary["skipped"]["non_core_or_tie_majority_emo"] == 1

    manifest = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["samples"]) == 1
    assert manifest["samples"][0]["emotion"] == "Frustrated"
    assert manifest["samples"][0]["actor"] == "001"


def test_smoothing_ema_and_ma_reduce_spike_variance() -> None:
    raw = [0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ema = smooth_ema(raw, alpha=0.3)
    ma = smooth_moving_average(raw, window_len=5)
    assert len(ema) == len(raw)
    assert len(ma) == len(raw)
    assert abs(ema[2]) < abs(raw[2])
    assert abs(ma[2]) < abs(raw[2])


def test_three_scoring_formulas_ordering_and_flags() -> None:
    times = [float(t) for t in range(1, 21)]

    # Excellent positive call
    happy = compute_three_scoring_formulas(
        cust_times=times,
        cust_valences=[0.4] * 10 + [0.8] * 10,
        agent_times=times,
        agent_valences=[0.2] * 20,
        total_duration=20.0,
    )
    # Neutral standard call
    neutral = compute_three_scoring_formulas(
        cust_times=times,
        cust_valences=[0.0] * 20,
        agent_times=times,
        agent_valences=[0.0] * 20,
        total_duration=20.0,
    )
    # De-escalation: angry opening -> happy ending
    deesc = compute_three_scoring_formulas(
        cust_times=times,
        cust_valences=[-1.6] * 4 + [-0.5] * 8 + [0.6] * 8,
        agent_times=times,
        agent_valences=[0.0] * 20,
        total_duration=20.0,
    )
    # Degraded call + hostile agent
    hostile = compute_three_scoring_formulas(
        cust_times=times,
        cust_valences=[0.0] * 6 + [-1.5] * 14,
        agent_times=times,
        agent_valences=[-1.8] * 10 + [-1.0] * 10,
        agent_emotions=["Angry"] * 10 + ["Frustrated"] * 10,
        total_duration=20.0,
    )

    for key in ("S_peak_end", "S_full_avg", "S_hybrid"):
        assert 1.0 <= hostile["scores"][key] <= 5.0
        assert happy["scores"][key] > neutral["scores"][key] > hostile["scores"][key]
        assert deesc["scores"][key] > hostile["scores"][key]

    assert not happy["supervisor_flag"]["flagged"]
    assert not neutral["supervisor_flag"]["flagged"]
    assert hostile["supervisor_flag"]["flagged"]
    assert len(hostile["supervisor_flag"]["reasons"]) >= 2
    assert len(hostile["critical_moments"]) >= 1


def test_silent_and_single_speaker_edge_cases() -> None:
    res = compute_three_scoring_formulas(
        cust_times=[],
        cust_valences=[],
        agent_times=[],
        agent_valences=[],
        total_duration=0.0,
    )
    for score in res["scores"].values():
        assert 1.0 <= score <= 5.0


def test_auto_role_assignment_and_swap() -> None:
    turns = [
        {"speaker": "SPEAKER_01", "start_sec": 0.5, "transcript": "สวัสดีค่ะ ยินดีให้บริการค่ะ"},
        {"speaker": "SPEAKER_00", "start_sec": 4.2, "transcript": "พอดีจะสอบถามโปรโมชั่นครับ"},
    ]
    roles = assign_roles_from_turns(turns)
    assert roles == {"SPEAKER_01": "Agent", "SPEAKER_00": "Customer"}

    swapped = assign_roles_from_turns(turns, swap_roles=True)
    assert swapped == {"SPEAKER_01": "Customer", "SPEAKER_00": "Agent"}


def test_correlation_and_critical_moments() -> None:
    assert pearson_r([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman_rho([1, 2, 3, 4], [5, 5, 5, 5]) is None

    ev = evaluate_formula_vs_human([4.0, 3.0, 2.0], [4.0, 3.0, 2.0])
    assert ev["mae"] == 0.0
    assert ev["spearman_rho"] == 1.0

    moments = extract_critical_moments(
        times=[1.0, 2.0, 3.0, 10.0, 11.0],
        valences=[0.0, -1.2, -1.6, 0.0, -0.9],
        emotions=["Neutral", "Frustrated", "Angry", "Neutral", "Frustrated"],
        speaker="Customer",
    )
    assert len(moments) == 2
    assert moments[0]["min_valence"] == -1.6
    assert moments[0]["emotion"] == "Angry"
