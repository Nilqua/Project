"""SQLite database helpers and path safety for the SER Labeling backend."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Generator
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = APP_ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "labeling.db"
DEFAULT_AUDIO_DIR = DEFAULT_DATA_DIR / "audio"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'annotator')),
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
    speaker TEXT NOT NULL CHECK(speaker IN ('Customer', 'Agent')),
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
    resolution TEXT NOT NULL CHECK(resolution IN ('Resolved', 'Unresolved', 'Needs Further Action')),
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, call_id)
);
"""


def get_db_path() -> Path:
    """Return the active SQLite database path from env or default."""
    env_val = os.environ.get("LABELING_DB_PATH")
    return Path(env_val) if env_val else DEFAULT_DB_PATH


def get_data_dir() -> Path:
    """Return the runtime data directory containing the active DB."""
    return get_db_path().parent


def get_audio_dir() -> Path:
    """Return the root audio directory from env or default."""
    env_val = os.environ.get("LABELING_AUDIO_DIR")
    return Path(env_val) if env_val else DEFAULT_AUDIO_DIR


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and foreign keys."""
    target = db_path or get_db_path()
    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create database parent directories and schema tables if missing."""
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(target)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def get_db() -> Generator[sqlite3.Connection, None, None]:
    """FastAPI dependency yielding a SQLite connection and closing it afterward."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def resolve_audio_path(audio_path: str, audio_dir: Path | None = None) -> Path:
    """Resolve a relative audio path safely inside audio_dir without traversal."""
    if not audio_path or "\x00" in audio_path:
        raise ValueError("Invalid audio path")
    rel = Path(audio_path)
    if rel.is_absolute():
        raise ValueError("Absolute audio path is not allowed")
    base = (audio_dir or get_audio_dir()).resolve()
    candidate = (base / rel).resolve()
    if candidate == base or not candidate.is_relative_to(base):
        raise ValueError("Audio path escapes audio directory")
    if not candidate.is_file():
        raise FileNotFoundError("Audio file not found")
    return candidate
