"""Statistical agreement metrics, majority voting, and export utilities for SER Labeling."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

EMOTIONS: tuple[str, ...] = (
    "Angry",
    "Frustrated",
    "Sad",
    "Neutral",
    "Happy",
    "Unclear",
)
VALID_EMOTION_SET: frozenset[str] = frozenset(EMOTIONS)
VALID_RESOLUTIONS: frozenset[str] = frozenset(
    {"Resolved", "Unresolved", "Needs Further Action"}
)


def interpret_fleiss_kappa(kappa: float | None) -> str:
    """Return Landis & Koch (1977) qualitative agreement band for Fleiss' Kappa."""
    if kappa is None:
        return "Insufficient data"
    if kappa < 0.0:
        return "Poor"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def fleiss_kappa_from_counts(counts_matrix: list[list[int]]) -> float | None:
    """Compute Fleiss' Kappa from an N x k category count matrix (rows with n_i >= 2)."""
    valid_rows = [row for row in counts_matrix if sum(row) >= 2]
    if not valid_rows:
        return None

    k = len(valid_rows[0])
    if k == 0 or any(len(row) != k for row in valid_rows):
        raise ValueError("All rows in counts_matrix must have identical non-zero category count")

    total_ratings = sum(sum(row) for row in valid_rows)
    if total_ratings <= 0:
        return None

    p_subjects: list[float] = []
    col_sums = [0] * k
    for row in valid_rows:
        n_i = sum(row)
        pair_sum = sum(c * (c - 1) for c in row)
        p_subjects.append(pair_sum / (n_i * (n_i - 1)))
        for idx, count in enumerate(row):
            col_sums[idx] += count

    p_bar = sum(p_subjects) / len(valid_rows)
    p_j = [col_sum / total_ratings for col_sum in col_sums]
    p_e = sum(p * p for p in p_j)

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return round((p_bar - p_e) / denom, 6)


def compute_fleiss_kappa(
    segment_votes: list[list[str]],
    categories: tuple[str, ...] = EMOTIONS,
) -> dict[str, Any]:
    """Compute Fleiss' Kappa and Landis & Koch band from per-segment label lists."""
    cat_index = {cat: idx for idx, cat in enumerate(categories)}
    counts_matrix: list[list[int]] = []

    for votes in segment_votes:
        filtered = [v for v in votes if v in cat_index]
        if len(filtered) < 2:
            continue
        row = [0] * len(categories)
        for vote in filtered:
            row[cat_index[vote]] += 1
        counts_matrix.append(row)

    value = fleiss_kappa_from_counts(counts_matrix)
    return {
        "value": value,
        "interpretation": interpret_fleiss_kappa(value),
        "evaluated_segments": len(counts_matrix),
    }


def compute_icc_2_1(matrix: list[list[float]]) -> float | None:
    """Compute Shrout & Fleiss (1979) ICC(2,1) two-way random absolute agreement."""
    n = len(matrix)
    if n < 2:
        return None
    k = len(matrix[0])
    if k < 2 or any(len(row) != k for row in matrix):
        return None

    flat = [val for row in matrix for val in row]
    grand_mean = sum(flat) / (n * k)

    row_means = [sum(row) / k for row in matrix]
    col_means = [sum(matrix[i][j] for i in range(n)) / n for j in range(k)]

    ss_rows = k * sum((rm - grand_mean) ** 2 for rm in row_means)
    ss_cols = n * sum((cm - grand_mean) ** 2 for cm in col_means)
    ss_error = sum(
        (matrix[i][j] - row_means[i] - col_means[j] + grand_mean) ** 2
        for i in range(n)
        for j in range(k)
    )

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_error / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if abs(denom) < 1e-12:
        return None
    return round((ms_r - ms_e) / denom, 6)


def build_complete_rating_matrix(
    ratings_by_call: dict[int, dict[int, float]],
) -> list[list[float]]:
    """Extract the largest common-rater complete call x rater matrix (n>=2, k>=2)."""
    rater_counts: Counter[int] = Counter()
    for user_map in ratings_by_call.values():
        for uid in user_map:
            rater_counts[uid] += 1

    active_raters = [uid for uid, _ in rater_counts.most_common()]
    while len(active_raters) >= 2:
        common_calls = [
            call_id
            for call_id in sorted(ratings_by_call)
            if all(uid in ratings_by_call[call_id] for uid in active_raters)
        ]
        if len(common_calls) >= 2:
            return [
                [float(ratings_by_call[call_id][uid]) for uid in active_raters]
                for call_id in common_calls
            ]
        # Drop the rater with the fewest rated calls and retry.
        active_raters.pop()
    return []


def compute_krippendorff_alpha_interval(units: list[list[float]]) -> float | None:
    """Compute Krippendorff's Alpha for interval-scaled ratings with missing data."""
    pairable = [[float(v) for v in unit] for unit in units if len(unit) >= 2]
    if not pairable:
        return None

    all_values = [val for unit in pairable for val in unit]
    total_n = len(all_values)
    if total_n < 2:
        return None

    within_sum = 0.0
    for unit in pairable:
        m_u = len(unit)
        unit_diff_sum = 0.0
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    diff = unit[i] - unit[j]
                    unit_diff_sum += diff * diff
        within_sum += unit_diff_sum / (m_u - 1)
    d_o = within_sum / total_n

    grand_mean = sum(all_values) / total_n
    ss_total = sum((val - grand_mean) ** 2 for val in all_values)
    d_e = (2.0 * ss_total) / (total_n - 1)

    if abs(d_e) < 1e-12:
        return None
    return round(1.0 - (d_o / d_e), 6)


def compute_majority_vote(votes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute majority label and tie status for a segment's annotator votes."""
    counts = {emo: 0 for emo in EMOTIONS}
    for vote in votes:
        emo = vote.get("emotion")
        if emo in counts:
            counts[emo] += 1

    non_zero = {emo: cnt for emo, cnt in counts.items() if cnt > 0}
    total_votes = sum(non_zero.values())
    if total_votes == 0:
        return {
            "majority_emotion": None,
            "is_tie": False,
            "tied_emotions": [],
            "counts": counts,
            "total_votes": 0,
        }

    max_count = max(non_zero.values())
    winners = [emo for emo in EMOTIONS if counts[emo] == max_count]
    if len(winners) == 1:
        return {
            "majority_emotion": winners[0],
            "is_tie": False,
            "tied_emotions": [],
            "counts": counts,
            "total_votes": total_votes,
        }
    return {
        "majority_emotion": None,
        "is_tie": True,
        "tied_emotions": winners,
        "counts": counts,
        "total_votes": total_votes,
    }


def _safe_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers on free-text CSV cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "@", "\t", "\r"):
        return "'" + value
    return value


def _fetch_votes_by_segment(conn: sqlite3.Connection) -> dict[int, list[dict[str, Any]]]:
    rows = conn.execute(
        """
        SELECT sl.segment_id, sl.user_id, u.display_name, sl.emotion, sl.listened_sec, sl.updated_at
        FROM segment_labels sl
        JOIN users u ON u.id = sl.user_id
        ORDER BY sl.segment_id ASC, sl.user_id ASC
        """
    ).fetchall()
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["segment_id"], []).append(
            {
                "user_id": row["user_id"],
                "display_name": row["display_name"],
                "emotion": row["emotion"],
                "listened_sec": row["listened_sec"],
                "updated_at": row["updated_at"],
            }
        )
    return grouped


def compute_overview_metrics(conn: sqlite3.Connection) -> dict[str, Any]:
    """Compute admin overview metrics, distributions, tie cases, and agreement stats."""
    user_rows = conn.execute(
        """
        SELECT
            u.id,
            u.display_name,
            u.role,
            u.code_hint,
            u.active,
            COALESCE((SELECT COUNT(*) FROM segment_labels sl WHERE sl.user_id = u.id), 0) AS labeled_segments,
            COALESCE((SELECT COUNT(*) FROM call_ratings cr WHERE cr.user_id = u.id), 0) AS rated_calls
        FROM users u
        ORDER BY u.id ASC
        """
    ).fetchall()
    users = [
        {
            "id": row["id"],
            "display_name": row["display_name"],
            "role": row["role"],
            "code_hint": row["code_hint"],
            "active": bool(row["active"]),
            "labeled_segments": row["labeled_segments"],
            "rated_calls": row["rated_calls"],
        }
        for row in user_rows
    ]

    total_segments = conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
    total_calls = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    seg_rows = conn.execute(
        """
        SELECT s.id, s.call_id, c.call_code, s.seq_no, s.speaker, s.start_sec, s.end_sec, s.transcript
        FROM segments s
        JOIN calls c ON c.id = s.call_id
        ORDER BY s.call_id ASC, s.seq_no ASC
        """
    ).fetchall()
    votes_by_seg = _fetch_votes_by_segment(conn)

    raw_counts = {emo: 0 for emo in EMOTIONS}
    majority_counts = {emo: 0 for emo in EMOTIONS}
    total_labeled = 0
    kappa_inputs: list[list[str]] = []
    evaluated_annotators: set[int] = set()
    tie_cases: list[dict[str, Any]] = []
    majority_preview: list[dict[str, Any]] = []

    for seg in seg_rows:
        votes = votes_by_seg.get(seg["id"], [])
        if not votes:
            continue

        for vote in votes:
            if vote["emotion"] in raw_counts:
                raw_counts[vote["emotion"]] += 1
                total_labeled += 1

        if len(votes) >= 2:
            kappa_inputs.append([v["emotion"] for v in votes])
            for v in votes:
                evaluated_annotators.add(v["user_id"])

        mv = compute_majority_vote(votes)
        if mv["majority_emotion"] is not None:
            majority_counts[mv["majority_emotion"]] += 1

        if mv["is_tie"]:
            tie_cases.append(
                {
                    "segment_id": seg["id"],
                    "call_id": seg["call_id"],
                    "call_code": seg["call_code"],
                    "seq_no": seg["seq_no"],
                    "speaker": seg["speaker"],
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "transcript": seg["transcript"],
                    "counts": mv["counts"],
                    "tied_emotions": mv["tied_emotions"],
                    "total_votes": mv["total_votes"],
                    "votes": [
                        {
                            "user_id": v["user_id"],
                            "display_name": v["display_name"],
                            "emotion": v["emotion"],
                        }
                        for v in votes
                    ],
                }
            )

        if len(majority_preview) < 200:
            majority_preview.append(
                {
                    "segment_id": seg["id"],
                    "call_id": seg["call_id"],
                    "call_code": seg["call_code"],
                    "seq_no": seg["seq_no"],
                    "speaker": seg["speaker"],
                    "majority_emotion": mv["majority_emotion"],
                    "is_tie": mv["is_tie"],
                    "tied_emotions": mv["tied_emotions"],
                    "total_votes": mv["total_votes"],
                    "counts": mv["counts"],
                }
            )

    kappa_result = compute_fleiss_kappa(kappa_inputs)
    kappa_result["annotator_count"] = len(evaluated_annotators)

    rating_rows = conn.execute(
        """
        SELECT call_id, user_id, interaction_quality, agent_empathy, agent_engagement, client_satisfaction
        FROM call_ratings
        ORDER BY call_id ASC, user_id ASC
        """
    ).fetchall()

    metric_fields = (
        "interaction_quality",
        "agent_empathy",
        "agent_engagement",
        "client_satisfaction",
    )
    per_field_by_call: dict[str, dict[int, dict[int, float]]] = {
        field: {} for field in metric_fields
    }
    for r in rating_rows:
        for field in metric_fields:
            per_field_by_call[field].setdefault(r["call_id"], {})[r["user_id"]] = float(r[field])

    iq_matrix = build_complete_rating_matrix(per_field_by_call["interaction_quality"])
    emp_matrix = build_complete_rating_matrix(per_field_by_call["agent_empathy"])
    eng_matrix = build_complete_rating_matrix(per_field_by_call["agent_engagement"])
    csat_matrix = build_complete_rating_matrix(per_field_by_call["client_satisfaction"])

    iq_units = [list(u.values()) for u in per_field_by_call["interaction_quality"].values()]
    csat_units = [list(u.values()) for u in per_field_by_call["client_satisfaction"].values()]

    rating_agreement = {
        "interaction_quality_icc": compute_icc_2_1(iq_matrix),
        "agent_empathy_icc": compute_icc_2_1(emp_matrix),
        "agent_engagement_icc": compute_icc_2_1(eng_matrix),
        "client_satisfaction_icc": compute_icc_2_1(csat_matrix),
        "interaction_quality_alpha": compute_krippendorff_alpha_interval(iq_units),
        "client_satisfaction_alpha": compute_krippendorff_alpha_interval(csat_units),
    }

    return {
        "users": users,
        "total_segments": total_segments,
        "total_calls": total_calls,
        "fleiss_kappa": kappa_result,
        "rating_agreement": rating_agreement,
        "class_distribution": {
            "raw_counts": raw_counts,
            "majority_counts": majority_counts,
            "total_labeled": total_labeled,
        },
        "tie_cases": tie_cases,
        "majority_preview": majority_preview,
    }


def build_full_export(conn: sqlite3.Connection) -> dict[str, Any]:
    """Build complete sanitized JSON export including metrics, segments, and ratings."""
    overview = compute_overview_metrics(conn)
    votes_by_seg = _fetch_votes_by_segment(conn)

    calls = [
        dict(row)
        for row in conn.execute(
            "SELECT id, call_code, category, duration_sec, total_segments FROM calls ORDER BY id ASC"
        ).fetchall()
    ]

    seg_rows = conn.execute(
        """
        SELECT s.id, s.call_id, c.call_code, c.category, s.seq_no, s.speaker,
               s.start_sec, s.end_sec, s.transcript
        FROM segments s
        JOIN calls c ON c.id = s.call_id
        ORDER BY s.call_id ASC, s.seq_no ASC
        """
    ).fetchall()
    segments_export: list[dict[str, Any]] = []
    for seg in seg_rows:
        votes = votes_by_seg.get(seg["id"], [])
        mv = compute_majority_vote(votes)
        segments_export.append(
            {
                "segment_id": seg["id"],
                "call_id": seg["call_id"],
                "call_code": seg["call_code"],
                "category": seg["category"],
                "seq_no": seg["seq_no"],
                "speaker": seg["speaker"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "transcript": seg["transcript"],
                "majority_emotion": mv["majority_emotion"],
                "is_tie": mv["is_tie"],
                "tied_emotions": mv["tied_emotions"],
                "counts": mv["counts"],
                "total_votes": mv["total_votes"],
                "votes": votes,
            }
        )

    rating_rows = conn.execute(
        """
        SELECT cr.call_id, c.call_code, c.category, cr.user_id, u.display_name,
               cr.interaction_quality, cr.agent_empathy, cr.agent_engagement,
               cr.client_satisfaction, cr.resolution, cr.note, cr.updated_at
        FROM call_ratings cr
        JOIN calls c ON c.id = cr.call_id
        JOIN users u ON u.id = cr.user_id
        ORDER BY cr.call_id ASC, cr.user_id ASC
        """
    ).fetchall()
    ratings_export = [dict(row) for row in rating_rows]

    return {
        "metrics": {
            "fleiss_kappa": overview["fleiss_kappa"],
            "rating_agreement": overview["rating_agreement"],
            "class_distribution": overview["class_distribution"],
        },
        "users": overview["users"],
        "calls": calls,
        "segments": segments_export,
        "call_ratings": ratings_export,
    }


def export_segments_csv(conn: sqlite3.Connection) -> str:
    """Export per-segment majority vote and vote breakdown as CSV string."""
    votes_by_seg = _fetch_votes_by_segment(conn)
    seg_rows = conn.execute(
        """
        SELECT s.id, s.call_id, c.call_code, c.category, s.seq_no, s.speaker,
               s.start_sec, s.end_sec, s.transcript
        FROM segments s
        JOIN calls c ON c.id = s.call_id
        ORDER BY s.call_id ASC, s.seq_no ASC
        """
    ).fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "segment_id",
            "call_id",
            "call_code",
            "category",
            "seq_no",
            "speaker",
            "start_sec",
            "end_sec",
            "transcript",
            "majority_emotion",
            "is_tie",
            "tied_emotions",
            "total_votes",
            *[f"count_{emo}" for emo in EMOTIONS],
            "votes_detail",
        ]
    )

    for seg in seg_rows:
        votes = votes_by_seg.get(seg["id"], [])
        mv = compute_majority_vote(votes)
        votes_detail = "; ".join(f"{v['display_name']}:{v['emotion']}" for v in votes)
        writer.writerow(
            [
                seg["id"],
                seg["call_id"],
                seg["call_code"],
                seg["category"],
                seg["seq_no"],
                seg["speaker"],
                seg["start_sec"],
                seg["end_sec"],
                _safe_csv_cell(seg["transcript"]),
                mv["majority_emotion"] or "",
                "true" if mv["is_tie"] else "false",
                "|".join(mv["tied_emotions"]),
                mv["total_votes"],
                *[mv["counts"][emo] for emo in EMOTIONS],
                _safe_csv_cell(votes_detail),
            ]
        )
    return buf.getvalue()


def export_ratings_csv(conn: sqlite3.Connection) -> str:
    """Export call-level QA ratings as CSV string."""
    rows = conn.execute(
        """
        SELECT cr.call_id, c.call_code, c.category, cr.user_id, u.display_name,
               cr.interaction_quality, cr.agent_empathy, cr.agent_engagement,
               cr.client_satisfaction, cr.resolution, cr.note, cr.updated_at
        FROM call_ratings cr
        JOIN calls c ON c.id = cr.call_id
        JOIN users u ON u.id = cr.user_id
        ORDER BY cr.call_id ASC, cr.user_id ASC
        """
    ).fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "call_id",
            "call_code",
            "category",
            "user_id",
            "display_name",
            "interaction_quality",
            "agent_empathy",
            "agent_engagement",
            "client_satisfaction",
            "resolution",
            "note",
            "updated_at",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row["call_id"],
                row["call_code"],
                row["category"],
                row["user_id"],
                _safe_csv_cell(row["display_name"]),
                row["interaction_quality"],
                row["agent_empathy"],
                row["agent_engagement"],
                row["client_satisfaction"],
                row["resolution"],
                _safe_csv_cell(row["note"]),
                row["updated_at"],
            ]
        )
    return buf.getvalue()


def export_all_to_dir(db_path: Path, output_dir: Path) -> dict[str, Path]:
    """Export majority_vote_labels.csv, call_ratings.csv, and full_export.json."""
    from labeling_app.backend.db import get_connection

    output_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    try:
        seg_csv_path = output_dir / "majority_vote_labels.csv"
        rat_csv_path = output_dir / "call_ratings.csv"
        json_path = output_dir / "full_export.json"

        seg_csv_path.write_text(export_segments_csv(conn), encoding="utf-8")
        rat_csv_path.write_text(export_ratings_csv(conn), encoding="utf-8")
        json_path.write_text(
            json.dumps(build_full_export(conn), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "majority_vote_labels_csv": seg_csv_path,
            "call_ratings_csv": rat_csv_path,
            "full_export_json": json_path,
        }
    finally:
        conn.close()
