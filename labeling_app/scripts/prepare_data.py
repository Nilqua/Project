#!/usr/bin/env python3
"""Prepare Thai-H2H audio segments and initialize SQLite database for SER Labeling."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
from typing import Iterable


DEFAULT_MANIFEST = Path(
    "/home/naslia/Study/Project1/Dataset_local/ThaiH2H_selected_15/selected_15_manifest.json"
)
DEFAULT_DATA_DIR = Path("/home/naslia/Study/Project1/Code/labeling_app/data")

TURN_PATTERN = re.compile(
    r"^Spk\d+:\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]\s*:(.*)$"
)
SILENCE_START_PATTERN = re.compile(r"silence_start:\s*(\d+(?:\.\d+)?)")
SILENCE_END_PATTERN = re.compile(r"silence_end:\s*(\d+(?:\.\d+)?)")

NOISE_STRIP_PATTERN = re.compile(
    r"(?:\(\(\)\)|\[\s*noise\s*\]|\bnoise\b|[~।.,!?\-\s])+",
    re.IGNORECASE,
)

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
INITIAL_USERS = (
    ("naslia", "admin"),
    ("chatmongkol", "annotator"),
    ("friend1", "annotator"),
    ("friend2", "annotator"),
)

MAX_TURN_SEC = 20.0
TARGET_CHUNK_MAX_SEC = 15.0
MIN_CHUNK_SEC = 8.5
MAX_CHUNK_SEC = 16.5
SILENCE_SNAP_WINDOW_SEC = 2.5

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin','annotator')),
    code_hash TEXT NOT NULL UNIQUE,
    code_hint TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_code TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    total_segments INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id INTEGER NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
    seq_no INTEGER NOT NULL,
    speaker TEXT NOT NULL CHECK(speaker IN ('Customer','Agent')),
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    transcript TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    UNIQUE(call_id, seq_no)
);

CREATE TABLE IF NOT EXISTS segment_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    emotion TEXT NOT NULL,
    listened_sec REAL NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, segment_id)
);

CREATE TABLE IF NOT EXISTS call_ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    call_id INTEGER NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
    interaction_quality INTEGER NOT NULL CHECK(interaction_quality BETWEEN 1 AND 5),
    agent_empathy INTEGER NOT NULL CHECK(agent_empathy BETWEEN 0 AND 10),
    agent_engagement INTEGER NOT NULL CHECK(agent_engagement BETWEEN 0 AND 10),
    client_satisfaction INTEGER NOT NULL CHECK(client_satisfaction BETWEEN 0 AND 10),
    resolution TEXT NOT NULL CHECK(resolution IN ('Resolved','Unresolved','Needs Further Action')),
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, call_id)
);
"""


@dataclass(frozen=True)
class Turn:
    speaker: str
    start_sec: float
    end_sec: float
    transcript: str
    wav_path: Path


@dataclass(frozen=True)
class SegmentSpec:
    call_code: str
    seq_no: int
    speaker: str
    start_sec: float
    end_sec: float
    transcript: str
    wav_path: Path
    audio_rel_path: str
    audio_abs_path: Path


def is_meaningful_transcript(text: str) -> bool:
    """Return True if transcript contains speech beyond noise markers and punctuation."""
    stripped = text.strip()
    if not stripped:
        return False
    remainder = NOISE_STRIP_PATTERN.sub("", stripped)
    return bool(remainder)


def parse_script_file(script_path: Path, speaker: str, wav_path: Path) -> list[Turn]:
    """Parse turns from a single channel script file, joining wrapped lines."""
    raw_turns: list[dict[str, object]] = []
    for raw_line in script_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = TURN_PATTERN.match(line)
        if match:
            start_sec = float(match.group(1))
            end_sec = float(match.group(2))
            text = match.group(3).strip()
            raw_turns.append(
                {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "text": text,
                }
            )
        elif raw_turns:
            prev_text = str(raw_turns[-1]["text"])
            raw_turns[-1]["text"] = f"{prev_text} {line}".strip()

    turns: list[Turn] = []
    for item in raw_turns:
        start_sec = float(item["start_sec"])
        end_sec = float(item["end_sec"])
        text = re.sub(r"\s+", " ", str(item["text"])).strip()
        if end_sec <= start_sec:
            continue
        if not is_meaningful_transcript(text):
            continue
        turns.append(
            Turn(
                speaker=speaker,
                start_sec=start_sec,
                end_sec=end_sec,
                transcript=text,
                wav_path=wav_path,
            )
        )
    return turns


def probe_wav_duration(wav_path: Path) -> float | None:
    """Return WAV duration in seconds via ffprobe, or None on error."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    try:
        return float(res.stdout.strip())
    except ValueError:
        return None


def detect_silence_midpoints(wav_path: Path, start_sec: float, duration_sec: float) -> list[float]:
    """Detect silence interval midpoints (relative to start_sec) using ffmpeg silencedetect."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(wav_path),
        "-af",
        "silencedetect=noise=-35dB:d=0.2",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = res.stderr or ""

    midpoints: list[float] = []
    pending_start: float | None = None
    for line in output.splitlines():
        if "silencedetect" not in line:
            continue
        m_start = SILENCE_START_PATTERN.search(line)
        if m_start:
            pending_start = float(m_start.group(1))
            continue
        m_end = SILENCE_END_PATTERN.search(line)
        if m_end and pending_start is not None:
            s_end = float(m_end.group(1))
            mid = (pending_start + s_end) / 2.0
            if 0.5 < mid < duration_sec - 0.5:
                midpoints.append(mid)
            pending_start = None
    return midpoints


def split_long_turn(turn: Turn) -> list[tuple[float, float]]:
    """Split turns longer than 20s into balanced 10-15s sub-segments."""
    duration = turn.end_sec - turn.start_sec
    if duration <= MAX_TURN_SEC:
        return [(round(turn.start_sec, 3), round(turn.end_sec, 3))]

    num_chunks = max(2, math.ceil(duration / TARGET_CHUNK_MAX_SEC))
    silences = detect_silence_midpoints(turn.wav_path, turn.start_sec, duration)

    cuts: list[float] = [0.0]
    prev_cut = 0.0
    for idx in range(num_chunks - 1):
        rem_chunks = num_chunks - idx
        ideal = prev_cut + (duration - prev_cut) / rem_chunks
        rem_after = rem_chunks - 1

        candidates = [
            m
            for m in silences
            if abs(m - ideal) <= SILENCE_SNAP_WINDOW_SEC
            and MIN_CHUNK_SEC <= (m - prev_cut) <= MAX_CHUNK_SEC
            and MIN_CHUNK_SEC <= ((duration - m) / rem_after) <= MAX_CHUNK_SEC
        ]
        chosen = min(candidates, key=lambda m: abs(m - ideal)) if candidates else ideal
        cuts.append(chosen)
        prev_cut = chosen
    cuts.append(duration)

    intervals: list[tuple[float, float]] = []
    for i in range(len(cuts) - 1):
        s_abs = round(turn.start_sec + cuts[i], 3)
        e_abs = round(turn.start_sec + cuts[i + 1], 3)
        if e_abs > s_abs:
            intervals.append((s_abs, e_abs))
    return intervals


def build_call_segments(
    manifest_call: dict[str, object],
    dataset_root: Path,
    audio_root: Path,
) -> tuple[str, str, float, list[SegmentSpec]]:
    """Parse, sort, filter, and split all turns for a single call."""
    cid = str(manifest_call["call_id"])
    category = str(manifest_call["category"])
    duration_sec = float(manifest_call["duration_sec"])
    customer_side = str(manifest_call.get("customer_side", "left"))
    agent_side = str(manifest_call.get("agent_side", "right"))

    left_wav = dataset_root / "audiofiles" / f"{cid}_{customer_side}.wav"
    right_wav = dataset_root / "audiofiles" / f"{cid}_{agent_side}.wav"
    left_txt = dataset_root / "scriptfiles" / f"{cid}_{customer_side}.txt"
    right_txt = dataset_root / "scriptfiles" / f"{cid}_{agent_side}.txt"

    left_dur = probe_wav_duration(left_wav)
    right_dur = probe_wav_duration(right_wav)

    turns = parse_script_file(left_txt, "Customer", left_wav) + parse_script_file(
        right_txt, "Agent", right_wav
    )
    turns.sort(key=lambda t: (t.start_sec, t.end_sec))

    segments: list[SegmentSpec] = []
    seq_no = 1
    for turn in turns:
        max_dur = left_dur if turn.speaker == "Customer" else right_dur
        clamped_end = min(turn.end_sec, max_dur) if max_dur is not None else turn.end_sec
        if clamped_end <= turn.start_sec:
            continue
        clamped_turn = Turn(
            speaker=turn.speaker,
            start_sec=turn.start_sec,
            end_sec=clamped_end,
            transcript=turn.transcript,
            wav_path=turn.wav_path,
        )
        for seg_start, seg_end in split_long_turn(clamped_turn):
            rel_path = f"call_{cid}/seg_{seq_no:03d}.mp3"
            abs_path = audio_root / rel_path
            segments.append(
                SegmentSpec(
                    call_code=cid,
                    seq_no=seq_no,
                    speaker=clamped_turn.speaker,
                    start_sec=seg_start,
                    end_sec=seg_end,
                    transcript=clamped_turn.transcript,
                    wav_path=clamped_turn.wav_path,
                    audio_rel_path=rel_path,
                    audio_abs_path=abs_path,
                )
            )
            seq_no += 1

    return cid, category, duration_sec, segments


def encode_segment_mp3(spec: SegmentSpec, overwrite: bool = False) -> None:
    """Encode a single segment WAV slice to 16kHz mono 64kbps MP3."""
    if not overwrite and spec.audio_abs_path.exists() and spec.audio_abs_path.stat().st_size > 0:
        return
    spec.audio_abs_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.05, spec.end_sec - spec.start_sec)
    tmp_path = spec.audio_abs_path.with_suffix(".tmp.mp3")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{spec.start_sec:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(spec.wav_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed for {spec.audio_rel_path}: {res.stderr.strip()}"
        )
    tmp_path.replace(spec.audio_abs_path)


def generate_access_code() -> str:
    """Generate a personal access code formatted as SER-XXXX-XXXX."""
    part1 = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
    part2 = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
    return f"SER-{part1}-{part2}"


def hash_access_code(code: str) -> str:
    """Hash normalized uppercase access code with SHA-256."""
    return hashlib.sha256(code.strip().upper().encode("utf-8")).hexdigest()


def open_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def seed_initial_users(conn: sqlite3.Connection, codes_path: Path) -> bool:
    """Seed initial 4 users only if users table is empty. Returns True if seeded."""
    existing_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if existing_count > 0:
        return False

    now_iso = datetime.now(timezone.utc).isoformat()
    used_hashes: set[str] = set()
    lines = [
        "# SER Labeling Initial Access Codes (keep private, chmod 600)",
        f"# Generated: {now_iso}",
        "",
    ]

    with conn:
        for display_name, role in INITIAL_USERS:
            while True:
                code = generate_access_code()
                code_hash = hash_access_code(code)
                if code_hash not in used_hashes:
                    used_hashes.add(code_hash)
                    break
            code_hint = code[:4] + "••••"
            conn.execute(
                """
                INSERT INTO users (display_name, role, code_hash, code_hint, active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (display_name, role, code_hash, code_hint, now_iso),
            )
            lines.append(f"{display_name}\t{role}\t{code}")

    tmp_codes = codes_path.with_suffix(".tmp")
    fd = os.open(tmp_codes, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(tmp_codes, 0o600)
    tmp_codes.replace(codes_path)
    return True


def verify_outputs(conn: sqlite3.Connection, audio_root: Path) -> tuple[int, int, int]:
    """Verify DB counts and confirm all MP3 files exist and are non-empty."""
    calls_count = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    segments_count = conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
    users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    rows = conn.execute(
        "SELECT call_id, seq_no, start_sec, end_sec, audio_path FROM segments"
    ).fetchall()
    if len(rows) != segments_count:
        raise RuntimeError("Segment row count mismatch")

    sum_totals = conn.execute("SELECT COALESCE(SUM(total_segments), 0) FROM calls").fetchone()[0]
    if sum_totals != segments_count:
        raise RuntimeError(
            f"calls.total_segments sum ({sum_totals}) != segments count ({segments_count})"
        )

    for _call_id, _seq_no, start_sec, end_sec, rel_path in rows:
        if end_sec - start_sec > MAX_TURN_SEC + 0.05:
            raise RuntimeError(
                f"Segment {rel_path} exceeds {MAX_TURN_SEC}s: {end_sec - start_sec:.2f}s"
            )
        mp3_path = audio_root / rel_path
        if not mp3_path.exists() or mp3_path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty MP3 file: {mp3_path}")

    return calls_count, segments_count, users_count


def run_prepare(
    manifest_path: Path,
    data_dir: Path,
    reset: bool = False,
    workers: int = 4,
) -> None:
    """Execute full data preparation and verification pipeline."""
    dataset_root = manifest_path.parent
    audio_root = data_dir / "audio"
    db_path = data_dir / "labeling.db"
    codes_path = data_dir / "initial_codes.txt"

    data_dir.mkdir(parents=True, exist_ok=True)
    if reset:
        if audio_root.exists():
            shutil.rmtree(audio_root)
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            p.unlink(missing_ok=True)
        codes_path.unlink(missing_ok=True)

    audio_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_calls: list[dict[str, object]] = manifest["calls"]

    conn = open_db(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()

        existing_calls = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        all_specs: list[SegmentSpec] = []

        if existing_calls == 0:
            parsed_calls = [
                build_call_segments(c, dataset_root, audio_root) for c in manifest_calls
            ]
            for _cid, _cat, _dur, segs in parsed_calls:
                all_specs.extend(segs)

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = [
                    pool.submit(encode_segment_mp3, spec, reset) for spec in all_specs
                ]
                for fut in as_completed(futures):
                    fut.result()

            with conn:
                for cid, category, duration_sec, segs in parsed_calls:
                    cur = conn.execute(
                        """
                        INSERT INTO calls (call_code, category, duration_sec, total_segments)
                        VALUES (?, ?, ?, ?)
                        """,
                        (cid, category, duration_sec, len(segs)),
                    )
                    call_id = cur.lastrowid
                    conn.executemany(
                        """
                        INSERT INTO segments (
                            call_id, seq_no, speaker, start_sec, end_sec, transcript, audio_path
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                call_id,
                                s.seq_no,
                                s.speaker,
                                s.start_sec,
                                s.end_sec,
                                s.transcript,
                                s.audio_rel_path,
                            )
                            for s in segs
                        ],
                    )
        else:
            print("calls table already populated; skipping segment rebuild (use --reset to rebuild).")

        seeded = seed_initial_users(conn, codes_path)
        calls_count, segments_count, users_count = verify_outputs(conn, audio_root)
        print(
            f"Prepared DB at {db_path}: calls={calls_count}, "
            f"segments={segments_count}, users={users_count}, "
            f"users_seeded={'yes' if seeded else 'no (already existed)'}"
        )
        if seeded:
            print(f"Initial access codes written to {codes_path} (mode 600)")
    finally:
        conn.close()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare Thai-H2H audio segments and SQLite DB for SER Labeling."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe existing DB, audio directory, and initial_codes.txt before rebuilding.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Number of parallel ffmpeg workers.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_prepare(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        reset=args.reset,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
