"""Authentication, HMAC-SHA256 cookies, access code generation, and rate limiting."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request, Response

from labeling_app.backend.db import get_data_dir, get_db

COOKIE_NAME = "ser_session"
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
DEFAULT_MAX_FAILURES = 5
DEFAULT_WINDOW_SECONDS = 60.0


def normalize_code(code: str) -> str:
    """Normalize user-entered access code to stripped uppercase."""
    return code.strip().upper()


def hash_code(code: str) -> str:
    """Return SHA-256 hex digest of a normalized access code."""
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def make_code_hint(code: str) -> str:
    """Return masked code hint matching `code[:4] + '••••'`."""
    normalized = normalize_code(code)
    return normalized[:4] + "••••"


def generate_access_code() -> str:
    """Generate a random SER-XXXX-XXXX access code using safe unambiguous chars."""
    part1 = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
    part2 = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
    return f"SER-{part1}-{part2}"


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def get_session_secret() -> bytes:
    """Load session secret from env or persisted 0600 file in data directory."""
    env_secret = os.environ.get("LABELING_SESSION_SECRET")
    if env_secret:
        return env_secret.encode("utf-8")

    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    secret_path = data_dir / ".session_secret"

    if secret_path.exists():
        content = secret_path.read_text(encoding="utf-8").strip()
        if content:
            try:
                os.chmod(secret_path, 0o600)
            except OSError:
                pass
            return content.encode("utf-8")

    new_secret = secrets.token_hex(32)
    try:
        fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, (new_secret + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(secret_path, 0o600)
        return new_secret.encode("utf-8")
    except FileExistsError:
        content = secret_path.read_text(encoding="utf-8").strip()
        if content:
            return content.encode("utf-8")
        raise


def create_session_token(
    user_id: int,
    code_hash: str,
    *,
    now: int | None = None,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> str:
    """Sign an HMAC-SHA256 session token bound to user_id and code_hash prefix."""
    issued = int(time.time()) if now is None else now
    payload = {
        "uid": int(user_id),
        "ch": code_hash[:12],
        "iat": issued,
        "exp": issued + ttl_seconds,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: str, *, now: int | None = None) -> dict | None:
    """Verify HMAC-SHA256 session token signature and expiration."""
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    try:
        expected_sig = hmac.new(
            get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
    except Exception:
        return None

    if not hmac.compare_digest(expected_sig, provided_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    uid = payload.get("uid")
    exp = payload.get("exp")
    ch = payload.get("ch")
    current_ts = int(time.time()) if now is None else now
    if not isinstance(uid, int) or not isinstance(exp, int) or not isinstance(ch, str):
        return None
    if exp <= current_ts:
        return None
    return payload


def is_https_request(request: Request) -> bool:
    """Return True if request arrived over HTTPS directly or via reverse proxy."""
    if request.url.scheme == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    first_proto = forwarded_proto.split(",")[0].strip().lower()
    return first_proto == "https"


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    """Set the HttpOnly SameSite=Lax session cookie on the response."""
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    """Clear the session cookie."""
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
    )


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window tracker for failed login attempts."""

    def __init__(
        self,
        max_failures: int = DEFAULT_MAX_FAILURES,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
    ) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float) -> deque[float]:
        bucket = self._failures.get(key)
        if bucket is None:
            bucket = deque()
            self._failures[key] = bucket
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        return bucket

    def is_blocked(self, key: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._prune(key, ts)
            if not bucket:
                self._failures.pop(key, None)
                return False
            return len(bucket) >= self.max_failures

    def record_failure(self, key: str, now: float | None = None) -> int:
        ts = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._prune(key, ts)
            bucket.append(ts)
            return len(bucket)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._failures.clear()
            else:
                self._failures.pop(key, None)


login_rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(request: Request) -> str:
    """Determine client IP safely, trusting CF-Connecting-IP/X-Forwarded-For from loopback only."""
    host = request.client.host if request.client else "unknown"
    if host in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}:
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip:
            return cf_ip
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            candidate = xff.split(",")[0].strip()
            if candidate:
                return candidate
    return host


def user_row_to_public(row: sqlite3.Row) -> dict:
    """Serialize a user DB row without exposing code_hash."""
    return {
        "id": row["id"],
        "display_name": row["display_name"],
        "role": row["role"],
        "code_hint": row["code_hint"],
    }


def get_current_user(
    request: Request,
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    """Authenticate request from ser_session cookie and verify active user."""
    token = request.cookies.get(COOKIE_NAME)
    payload = verify_session_token(token or "")
    if not payload:
        raise HTTPException(status_code=401, detail="Authentication required")

    row = conn.execute(
        "SELECT id, display_name, role, code_hash, code_hint, active FROM users WHERE id = ?",
        (payload["uid"],),
    ).fetchone()
    if row is None or int(row["active"]) != 1:
        raise HTTPException(status_code=401, detail="Authentication required")
    if row["code_hash"][:12] != payload["ch"]:
        raise HTTPException(status_code=401, detail="Session expired")
    return user_row_to_public(row)


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    """Require the authenticated user to hold the admin role."""
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user
