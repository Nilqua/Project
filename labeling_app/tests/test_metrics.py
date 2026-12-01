"""Unit tests for statistical agreement metrics, majority voting, and exports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from labeling_app.backend.db import get_connection, init_db
from labeling_app.backend.metrics import (
    EMOTIONS,
    build_complete_rating_matrix,
    compute_fleiss_kappa,
    compute_icc_2_1,
    compute_krippendorff_alpha_interval,
    compute_majority_vote,
    compute_overview_metrics,
    export_all_to_dir,
    export_ratings_csv,
    export_segments_csv,
    fleiss_kappa_from_counts,
    interpret_fleiss_kappa,
)


def test_interpret_fleiss_kappa_bands() -> None:
    assert interpret_fleiss_kappa(None) == "Insufficient data"
    assert interpret_fleiss_kappa(-0.15) == "Poor"
    assert interpret_fleiss_kappa(0.0) == "Slight"
    assert interpret_fleiss_kappa(0.20) == "Slight"
    assert interpret_fleiss_kappa(0.35) == "Fair"
    assert interpret_fleiss_kappa(0.55) == "Moderate"
    assert interpret_fleiss_kappa(0.75) == "Substantial"
    assert interpret_fleiss_kappa(0.92) == "Almost Perfect"


def test_fleiss_kappa_classic_textbook_example() -> None:
    # Classic Fleiss (1971) 10 subjects, 14 raters, 5 categories -> kappa ~= 0.20993
    matrix = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    kappa = fleiss_kappa_from_counts(matrix)
    assert kappa is not None
    assert kappa == pytest.approx(0.209931, abs=1e-4)


def test_fleiss_kappa_perfect_and_edge_cases() -> None:
    perfect = compute_fleiss_kappa(
        [
            ["Angry", "Angry", "Angry"],
            ["Neutral", "Neutral", "Neutral"],
            ["Happy", "Happy", "Happy"],
            ["Sad"],  # Ignored because < 2 votes
        ]
    )
    assert perfect["value"] == pytest.approx(1.0)
    assert perfect["interpretation"] == "Almost Perfect"
    assert perfect["evaluated_segments"] == 3

    insufficient = compute_fleiss_kappa([["Angry"], []])
    assert insufficient["value"] is None
    assert insufficient["interpretation"] == "Insufficient data"
    assert insufficient["evaluated_segments"] == 0

    single_cat = compute_fleiss_kappa([["Neutral", "Neutral"], ["Neutral", "Neutral"]])
    assert single_cat["value"] == pytest.approx(1.0)


def test_compute_icc_2_1_shrout_fleiss_and_edges() -> None:
    # Shrout & Fleiss (1979) 6 targets x 4 judges -> ICC(2,1) = 0.289763...
    matrix = [
        [9.0, 2.0, 5.0, 8.0],
        [6.0, 1.0, 3.0, 2.0],
        [8.0, 4.0, 6.0, 8.0],
        [7.0, 1.0, 2.0, 6.0],
        [10.0, 5.0, 6.0, 9.0],
        [6.0, 2.0, 4.0, 7.0],
    ]
    icc = compute_icc_2_1(matrix)
    assert icc is not None
    assert icc == pytest.approx(0.289763, abs=1e-4)

    # Perfect agreement across varying targets -> 1.0
    assert compute_icc_2_1([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]]) == pytest.approx(1.0)

    # Constant matrix (zero variance) -> None
    assert compute_icc_2_1([[4.0, 4.0], [4.0, 4.0]]) is None

    # Insufficient dimensions -> None
    assert compute_icc_2_1([[1.0, 2.0]]) is None
    assert compute_icc_2_1([[1.0], [2.0]]) is None


def test_build_complete_rating_matrix_handles_sparse_rater() -> None:
    ratings = {
        1: {10: 4.0, 11: 5.0, 12: 4.0},
        2: {10: 2.0, 11: 2.0},
        3: {10: 5.0, 11: 4.0},
    }
    # Rater 12 only rated 1 call, so dropping 12 leaves raters 10 & 11 across 3 calls.
    matrix = build_complete_rating_matrix(ratings)
    assert len(matrix) == 3
    assert len(matrix[0]) == 2


def test_krippendorff_alpha_interval() -> None:
    assert compute_krippendorff_alpha_interval([[1, 1], [5, 5], [3, 3]]) == pytest.approx(1.0)

    # Systematic opposite disagreement: [[1, 5], [1, 5]] -> Do=16, De=32/3 -> alpha = -0.5
    assert compute_krippendorff_alpha_interval([[1, 5], [1, 5]]) == pytest.approx(-0.5)

    # Works with missing ratings (variable unit sizes)
    alpha = compute_krippendorff_alpha_interval([[1, 2, 1], [5, 5], [9], [3, 4]])
    assert alpha is not None
    assert 0.8 < alpha < 1.0

    # Zero variance or insufficient data -> None
    assert compute_krippendorff_alpha_interval([[3, 3], [3, 3]]) is None
    assert compute_krippendorff_alpha_interval([[3]]) is None


def test_majority_vote_and_ties() -> None:
    clear = compute_majority_vote(
        [
            {"user_id": 1, "emotion": "Frustrated"},
            {"user_id": 2, "emotion": "Frustrated"},
            {"user_id": 3, "emotion": "Angry"},
        ]
    )
    assert clear["majority_emotion"] == "Frustrated"
    assert clear["is_tie"] is False
    assert clear["tied_emotions"] == []
    assert clear["total_votes"] == 3

    tied = compute_majority_vote(
        [
            {"user_id": 1, "emotion": "Angry"},
            {"user_id": 2, "emotion": "Frustrated"},
            {"user_id": 3, "emotion": "Neutral"},
        ]
    )
    assert tied["majority_emotion"] is None
    assert tied["is_tie"] is True
    assert set(tied["tied_emotions"]) == {"Angry", "Frustrated", "Neutral"}

    empty = compute_majority_vote([])
    assert empty["majority_emotion"] is None
    assert empty["is_tie"] is False
    assert empty["total_votes"] == 0


def test_overview_and_exports_on_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "metrics_test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        conn.executemany(
            "INSERT INTO users (display_name, role, code_hash, code_hint, active, created_at) VALUES (?, ?, ?, ?, 1, '2026-01-01T00:00:00Z')",
            [
                ("Admin", "admin", "h1", "SER-••••"),
                ("Ann1", "annotator", "h2", "SER-••••"),
                ("Ann2", "annotator", "h3", "SER-••••"),
            ],
        )
        conn.executemany(
            "INSERT INTO calls (call_code, category, duration_sec, total_segments) VALUES (?, ?, ?, ?)",
            [
                ("C001", "Billing", 30.0, 2),
                ("C002", "Support", 40.0, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO segments (call_id, seq_no, speaker, start_sec, end_sec, transcript, audio_path) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 1, "Customer", 0.0, 5.0, "สวัสดี", "call_C001/seg_001.mp3"),
                (1, 2, "Agent", 5.0, 10.0, "=FORMULA_TRICK", "call_C001/seg_002.mp3"),
                (2, 1, "Customer", 0.0, 6.0, "ขอบคุณ", "call_C002/seg_001.mp3"),
            ],
        )
        conn.executemany(
            "INSERT INTO segment_labels (user_id, segment_id, emotion, listened_sec, updated_at) VALUES (?, ?, ?, ?, '2026-01-01T00:00:00Z')",
            [
                (2, 1, "Angry", 3.5),
                (3, 1, "Angry", 4.0),
                (2, 2, "Neutral", 3.0),
                (3, 2, "Happy", 3.2),
                (2, 3, "Happy", 4.5),
                (3, 3, "Happy", 5.0),
            ],
        )
        conn.executemany(
            "INSERT INTO call_ratings (user_id, call_id, interaction_quality, agent_empathy, agent_engagement, client_satisfaction, resolution, note, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')",
            [
                (2, 1, 2, 4, 5, 3, "Unresolved", "=bad_note"),
                (3, 1, 2, 5, 5, 4, "Unresolved", "ok"),
                (2, 2, 5, 9, 8, 9, "Resolved", "great"),
                (3, 2, 5, 9, 9, 9, "Resolved", "good"),
            ],
        )
        conn.commit()

        overview = compute_overview_metrics(conn)
        assert overview["total_calls"] == 2
        assert overview["total_segments"] == 3
        assert overview["fleiss_kappa"]["evaluated_segments"] == 3
        assert overview["fleiss_kappa"]["annotator_count"] == 2
        assert overview["class_distribution"]["total_labeled"] == 6
        assert overview["class_distribution"]["majority_counts"]["Angry"] == 1
        assert overview["class_distribution"]["majority_counts"]["Happy"] == 1
        assert len(overview["tie_cases"]) == 1
        assert overview["tie_cases"][0]["segment_id"] == 2
        assert overview["rating_agreement"]["interaction_quality_icc"] == pytest.approx(1.0)
        assert overview["rating_agreement"]["interaction_quality_alpha"] == pytest.approx(1.0)
        assert set(overview["class_distribution"]["raw_counts"]) == set(EMOTIONS)

        seg_csv = export_segments_csv(conn)
        rows = list(csv.DictReader(io.StringIO(seg_csv)))
        assert len(rows) == 3
        assert rows[1]["transcript"].startswith("'=")
        assert rows[1]["is_tie"] == "true"

        rat_csv = export_ratings_csv(conn)
        rat_rows = list(csv.DictReader(io.StringIO(rat_csv)))
        assert len(rat_rows) == 4
        assert rat_rows[0]["note"].startswith("'=")
    finally:
        conn.close()

    out_dir = tmp_path / "exports"
    written = export_all_to_dir(db_path, out_dir)
    assert written["majority_vote_labels_csv"].is_file()
    assert written["call_ratings_csv"].is_file()
    loaded = json.loads(written["full_export_json"].read_text(encoding="utf-8"))
    assert len(loaded["segments"]) == 3
    assert len(loaded["call_ratings"]) == 4
