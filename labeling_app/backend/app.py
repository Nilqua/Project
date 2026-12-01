"""FastAPI application for the Thai-H2H SER Labeling & Call QA platform."""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from labeling_app.backend.auth import (
    clear_session_cookie,
    create_session_token,
    generate_access_code,
    get_client_ip,
    get_current_user,
    hash_code,
    is_https_request,
    login_rate_limiter,
    make_code_hint,
    require_admin,
    set_session_cookie,
    user_row_to_public,
)
from labeling_app.backend.db import APP_ROOT, get_db, resolve_audio_path
from labeling_app.backend.metrics import (
    VALID_EMOTION_SET,
    VALID_RESOLUTIONS,
    build_full_export,
    compute_overview_metrics,
    export_ratings_csv,
    export_segments_csv,
)
from labeling_app.backend.theme import build_theme_css_response, build_theme_json_response

STATIC_DIR = APP_ROOT / "static"

CSP_POLICY = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "font-src 'self'; "
    "media-src 'self'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'"
)

RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$", re.IGNORECASE)
AUDIO_CHUNK_BYTES = 64 * 1024

MIME_OVERRIDES = {
    ".woff2": "font/woff2",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class LoginRequest(BaseModel):
    code: str = Field(min_length=1, max_length=128)


class SegmentLabelRequest(BaseModel):
    emotion: str
    listened_sec: float = Field(default=0.0, ge=0.0, le=36000.0)

    @field_validator("emotion")
    @classmethod
    def validate_emotion(cls, value: str) -> str:
        if value not in VALID_EMOTION_SET:
            raise ValueError("Unsupported emotion class")
        return value

    @field_validator("listened_sec")
    @classmethod
    def validate_listened_sec(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("listened_sec must be finite")
        return float(value)


class CallRatingRequest(BaseModel):
    interaction_quality: int = Field(ge=1, le=5)
    agent_empathy: int = Field(ge=0, le=10)
    agent_engagement: int = Field(ge=0, le=10)
    client_satisfaction: int = Field(ge=0, le=10)
    resolution: str
    note: str = Field(default="", max_length=2000)

    @field_validator(
        "interaction_quality",
        "agent_empathy",
        "agent_engagement",
        "client_satisfaction",
        mode="before",
    )
    @classmethod
    def reject_booleans(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Boolean is not a valid integer rating")
        return value

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, value: str) -> str:
        if value not in VALID_RESOLUTIONS:
            raise ValueError("Invalid resolution value")
        return value


class CreateUserRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)
    role: Literal["annotator", "admin"] = "annotator"

    @field_validator("display_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("display_name cannot be blank")
        return cleaned


class PatchUserRequest(BaseModel):
    active: bool | None = None
    regenerate_code: bool | None = None


app = FastAPI(
    title="SER Labeling API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP_POLICY
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    )
    if is_https_request(request):
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    return response


@app.get("/api/health")
def health_check() -> dict[str, bool]:
    return {"ok": True}


@app.api_route("/api/theme.css", methods=["GET", "HEAD"])
def get_theme_css(request: Request) -> Response:
    return build_theme_css_response(request)


@app.api_route("/api/theme", methods=["GET", "HEAD"])
def get_theme_json(request: Request) -> Response:
    return build_theme_json_response(request)


@app.post("/api/auth/login")
def auth_login(
    body: LoginRequest,
    request: Request,
    response: Response,
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    client_ip = get_client_ip(request)
    if login_rate_limiter.is_blocked(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Please wait and try again.",
            headers={"Retry-After": str(int(login_rate_limiter.window_seconds))},
        )

    code_digest = hash_code(body.code)
    row = conn.execute(
        "SELECT id, display_name, role, code_hash, code_hint, active FROM users WHERE code_hash = ?",
        (code_digest,),
    ).fetchone()

    if row is None or int(row["active"]) != 1:
        login_rate_limiter.record_failure(client_ip)
        raise HTTPException(status_code=401, detail="Invalid or inactive access code")

    login_rate_limiter.reset(client_ip)
    token = create_session_token(row["id"], row["code_hash"])
    set_session_cookie(response, request, token)
    return {"user": user_row_to_public(row)}


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response) -> dict[str, bool]:
    clear_session_cookie(response, request)
    return {"ok": True}


@app.get("/api/auth/me")
def auth_me(user: dict = Depends(get_current_user)) -> dict:
    return {"user": user}


@app.get("/api/calls")
def list_calls(
    user: dict = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    rows = conn.execute(
        """
        SELECT
            c.id,
            c.call_code,
            c.category,
            c.duration_sec,
            c.total_segments,
            COALESCE((
                SELECT COUNT(*)
                FROM segment_labels sl
                JOIN segments s ON s.id = sl.segment_id
                WHERE s.call_id = c.id AND sl.user_id = ?
            ), 0) AS labeled_count,
            cr.interaction_quality,
            cr.agent_empathy,
            cr.agent_engagement,
            cr.client_satisfaction,
            cr.resolution,
            cr.updated_at AS rating_updated_at
        FROM calls c
        LEFT JOIN call_ratings cr ON cr.call_id = c.id AND cr.user_id = ?
        ORDER BY c.id ASC
        """,
        (user["id"], user["id"]),
    ).fetchall()

    calls = []
    for row in rows:
        rated = row["interaction_quality"] is not None
        rating_summary = (
            {
                "interaction_quality": row["interaction_quality"],
                "agent_empathy": row["agent_empathy"],
                "agent_engagement": row["agent_engagement"],
                "client_satisfaction": row["client_satisfaction"],
                "resolution": row["resolution"],
                "updated_at": row["rating_updated_at"],
            }
            if rated
            else None
        )
        calls.append(
            {
                "id": row["id"],
                "call_code": row["call_code"],
                "category": row["category"],
                "duration_sec": row["duration_sec"],
                "total_segments": row["total_segments"],
                "labeled_count": row["labeled_count"],
                "rated": rated,
                "rating_summary": rating_summary,
            }
        )
    return {"calls": calls}


@app.get("/api/calls/{call_id}")
def get_call_detail(
    call_id: int,
    user: dict = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    call_row = conn.execute(
        "SELECT id, call_code, category, duration_sec, total_segments FROM calls WHERE id = ?",
        (call_id,),
    ).fetchone()
    if call_row is None:
        raise HTTPException(status_code=404, detail="Call not found")

    seg_rows = conn.execute(
        """
        SELECT
            s.id,
            s.seq_no,
            s.speaker,
            s.start_sec,
            s.end_sec,
            s.transcript,
            sl.emotion AS label,
            COALESCE(sl.listened_sec, 0.0) AS listened_sec
        FROM segments s
        LEFT JOIN segment_labels sl ON sl.segment_id = s.id AND sl.user_id = ?
        WHERE s.call_id = ?
        ORDER BY s.seq_no ASC
        """,
        (user["id"], call_id),
    ).fetchall()

    segments = [
        {
            "id": seg["id"],
            "seq_no": seg["seq_no"],
            "speaker": seg["speaker"],
            "start_sec": seg["start_sec"],
            "end_sec": seg["end_sec"],
            "transcript": seg["transcript"],
            "label": seg["label"],
            "listened_sec": float(seg["listened_sec"]),
        }
        for seg in seg_rows
    ]
    labeled_count = sum(1 for seg in segments if seg["label"] is not None)

    rating_row = conn.execute(
        """
        SELECT interaction_quality, agent_empathy, agent_engagement,
               client_satisfaction, resolution, note, updated_at
        FROM call_ratings
        WHERE call_id = ? AND user_id = ?
        """,
        (call_id, user["id"]),
    ).fetchone()
    rating = dict(rating_row) if rating_row is not None else None

    return {
        "call": {
            "id": call_row["id"],
            "call_code": call_row["call_code"],
            "category": call_row["category"],
            "duration_sec": call_row["duration_sec"],
            "total_segments": call_row["total_segments"],
            "labeled_count": labeled_count,
        },
        "segments": segments,
        "rating": rating,
    }


@app.put("/api/segments/{segment_id}/label")
def upsert_segment_label(
    segment_id: int,
    body: SegmentLabelRequest,
    user: dict = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    seg_row = conn.execute(
        "SELECT id, call_id FROM segments WHERE id = ?",
        (segment_id,),
    ).fetchone()
    if seg_row is None:
        raise HTTPException(status_code=404, detail="Segment not found")

    now_iso = _utc_now_iso()
    conn.execute(
        """
        INSERT INTO segment_labels (user_id, segment_id, emotion, listened_sec, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(user_id, segment_id) DO UPDATE SET
            emotion = excluded.emotion,
            listened_sec = MAX(segment_labels.listened_sec, excluded.listened_sec),
            updated_at = excluded.updated_at
        """,
        (user["id"], segment_id, body.emotion, body.listened_sec, now_iso),
    )
    conn.commit()

    saved = conn.execute(
        "SELECT emotion, listened_sec, updated_at FROM segment_labels WHERE user_id = ? AND segment_id = ?",
        (user["id"], segment_id),
    ).fetchone()
    labeled_count = conn.execute(
        """
        SELECT COUNT(*)
        FROM segment_labels sl
        JOIN segments s ON s.id = sl.segment_id
        WHERE s.call_id = ? AND sl.user_id = ?
        """,
        (seg_row["call_id"], user["id"]),
    ).fetchone()[0]

    return {
        "segment_id": segment_id,
        "call_id": seg_row["call_id"],
        "emotion": saved["emotion"],
        "listened_sec": float(saved["listened_sec"]),
        "updated_at": saved["updated_at"],
        "labeled_count": labeled_count,
    }


@app.put("/api/calls/{call_id}/rating")
def upsert_call_rating(
    call_id: int,
    body: CallRatingRequest,
    user: dict = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    call_row = conn.execute("SELECT id FROM calls WHERE id = ?", (call_id,)).fetchone()
    if call_row is None:
        raise HTTPException(status_code=404, detail="Call not found")

    now_iso = _utc_now_iso()
    conn.execute(
        """
        INSERT INTO call_ratings (
            user_id, call_id, interaction_quality, agent_empathy,
            agent_engagement, client_satisfaction, resolution, note, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id, call_id) DO UPDATE SET
            interaction_quality = excluded.interaction_quality,
            agent_empathy = excluded.agent_empathy,
            agent_engagement = excluded.agent_engagement,
            client_satisfaction = excluded.client_satisfaction,
            resolution = excluded.resolution,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        (
            user["id"],
            call_id,
            body.interaction_quality,
            body.agent_empathy,
            body.agent_engagement,
            body.client_satisfaction,
            body.resolution,
            body.note,
            now_iso,
        ),
    )
    conn.commit()

    return {
        "rating": {
            "call_id": call_id,
            "interaction_quality": body.interaction_quality,
            "agent_empathy": body.agent_empathy,
            "agent_engagement": body.agent_engagement,
            "client_satisfaction": body.client_satisfaction,
            "resolution": body.resolution,
            "note": body.note,
            "updated_at": now_iso,
        }
    }


def _iter_file_range(file_path: Path, start: int, length: int) -> Iterator[bytes]:
    with file_path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            chunk = fh.read(min(AUDIO_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    match = RANGE_HEADER_RE.match(range_header.strip())
    if not match or file_size <= 0:
        return None
    start_str, end_str = match.group(1), match.group(2)
    if not start_str and not end_str:
        return None

    if not start_str:
        suffix = int(end_str)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        return start, file_size - 1

    start = int(start_str)
    if start >= file_size:
        return None
    if not end_str:
        return start, file_size - 1

    end = int(end_str)
    if end < start:
        return None
    return start, min(end, file_size - 1)


@app.api_route("/api/audio/{segment_id}", methods=["GET", "HEAD"])
def stream_segment_audio(
    segment_id: int,
    request: Request,
    _user: dict = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    row = conn.execute(
        "SELECT audio_path FROM segments WHERE id = ?",
        (segment_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Segment not found")

    try:
        audio_file = resolve_audio_path(row["audio_path"])
    except (ValueError, FileNotFoundError):
        raise HTTPException(status_code=404, detail="Audio unavailable")

    file_size = os.stat(audio_file).st_size
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=300",
    }

    range_header = request.headers.get("range")
    if range_header is not None:
        parsed = _parse_byte_range(range_header, file_size)
        if parsed is None:
            return Response(
                status_code=416,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes */{file_size}",
                },
            )
        start, end = parsed
        length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(length),
        }
        if request.method == "HEAD":
            return Response(status_code=206, media_type="audio/mpeg", headers=headers)
        return StreamingResponse(
            _iter_file_range(audio_file, start, length),
            status_code=206,
            media_type="audio/mpeg",
            headers=headers,
        )

    headers = {**base_headers, "Content-Length": str(file_size)}
    if request.method == "HEAD":
        return Response(status_code=200, media_type="audio/mpeg", headers=headers)
    return StreamingResponse(
        _iter_file_range(audio_file, 0, file_size),
        status_code=200,
        media_type="audio/mpeg",
        headers=headers,
    )


@app.get("/api/admin/overview")
def admin_overview(
    _admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    return compute_overview_metrics(conn)


@app.post("/api/admin/users", status_code=201)
def admin_create_user(
    body: CreateUserRequest,
    _admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    now_iso = _utc_now_iso()
    for _ in range(10):
        code = generate_access_code()
        code_digest = hash_code(code)
        code_hint = make_code_hint(code)
        try:
            cursor = conn.execute(
                """
                INSERT INTO users (display_name, role, code_hash, code_hint, active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (body.display_name, body.role, code_digest, code_hint, now_iso),
            )
            conn.commit()
            return {
                "user": {
                    "id": cursor.lastrowid,
                    "display_name": body.display_name,
                    "role": body.role,
                    "code_hint": code_hint,
                    "active": True,
                    "created_at": now_iso,
                },
                "access_code": code,
            }
        except sqlite3.IntegrityError:
            continue
    raise HTTPException(status_code=500, detail="Failed to allocate unique access code")


@app.patch("/api/admin/users/{user_id}")
def admin_patch_user(
    user_id: int,
    body: PatchUserRequest,
    admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    row = conn.execute(
        "SELECT id, display_name, role, code_hint, active, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="User not found")

    if body.active is False and user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="Cannot deactivate your own account")

    new_active = int(row["active"]) if body.active is None else (1 if body.active else 0)
    new_code: str | None = None

    if body.regenerate_code:
        for _ in range(10):
            candidate = generate_access_code()
            candidate_hash = hash_code(candidate)
            candidate_hint = make_code_hint(candidate)
            try:
                conn.execute(
                    """
                    UPDATE users
                    SET active = ?, code_hash = ?, code_hint = ?
                    WHERE id = ?
                    """,
                    (new_active, candidate_hash, candidate_hint, user_id),
                )
                conn.commit()
                new_code = candidate
                break
            except sqlite3.IntegrityError:
                continue
        if new_code is None:
            raise HTTPException(status_code=500, detail="Failed to regenerate unique access code")
    elif body.active is not None:
        conn.execute(
            "UPDATE users SET active = ? WHERE id = ?",
            (new_active, user_id),
        )
        conn.commit()

    updated = conn.execute(
        "SELECT id, display_name, role, code_hint, active, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    payload = {
        "user": {
            "id": updated["id"],
            "display_name": updated["display_name"],
            "role": updated["role"],
            "code_hint": updated["code_hint"],
            "active": bool(updated["active"]),
            "created_at": updated["created_at"],
        }
    }
    if new_code is not None:
        payload["access_code"] = new_code
    return payload


@app.delete("/api/admin/users/{user_id}")
def admin_delete_user(
    user_id: int,
    admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    row = conn.execute(
        "SELECT id, display_name FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="User not found")

    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")

    deleted_labels = conn.execute(
        "SELECT COUNT(*) FROM segment_labels WHERE user_id = ?",
        (user_id,),
    ).fetchone()[0]
    deleted_ratings = conn.execute(
        "SELECT COUNT(*) FROM call_ratings WHERE user_id = ?",
        (user_id,),
    ).fetchone()[0]

    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    return {
        "ok": True,
        "deleted_user_id": user_id,
        "display_name": row["display_name"],
        "deleted_labels": deleted_labels,
        "deleted_ratings": deleted_ratings,
    }


@app.get("/api/admin/export.json")
def admin_export_json(
    _admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    payload = build_full_export(conn)
    return Response(
        content=json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="ser_labeling_export.json"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/admin/export.csv")
def admin_export_csv(
    type: str = Query(default="segments"),
    _admin: dict = Depends(require_admin),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    if type == "segments":
        csv_text = export_segments_csv(conn)
        filename = "majority_vote_labels.csv"
    elif type == "ratings":
        csv_text = export_ratings_csv(conn)
        filename = "call_ratings.csv"
    else:
        raise HTTPException(status_code=400, detail="type must be 'segments' or 'ratings'")

    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def api_not_found(rest: str) -> JSONResponse:
    return JSONResponse({"detail": "Not found"}, status_code=404)


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in MIME_OVERRIDES:
        return MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


@app.get("/")
@app.get("/{asset_path:path}")
def serve_spa(asset_path: str = "") -> Response:
    if "\x00" in asset_path:
        raise HTTPException(status_code=400, detail="Invalid path")
    static_root = STATIC_DIR.resolve()
    if not static_root.is_dir():
        raise HTTPException(status_code=404, detail="Frontend assets not built")

    rel = asset_path.lstrip("/")
    if rel == "":
        target = static_root / "index.html"
    else:
        candidate = (static_root / rel).resolve()
        if not candidate.is_relative_to(static_root):
            raise HTTPException(status_code=404, detail="Not found")
        if candidate.is_file():
            target = candidate
        elif "." not in Path(rel).name:
            target = static_root / "index.html"
        else:
            raise HTTPException(status_code=404, detail="Not found")

    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")

    cache_control = (
        "public, max-age=86400"
        if target.suffix.lower() in {".woff2", ".woff", ".png", ".svg"}
        else "no-cache"
    )
    return FileResponse(
        path=target,
        media_type=_guess_mime(target),
        headers={"Cache-Control": cache_control},
    )
