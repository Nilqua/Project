"""TOCTOU-safe bounded reader for Quickshell matugen colors.json with ETag/304 support."""

from __future__ import annotations

import json
import os
import re
import stat
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import Request, Response

DEFAULT_MATUGEN_COLORS_PATH = (
    Path.home() / ".local/state/quickshell/user/generated/colors.json"
)
MAX_THEME_FILE_BYTES = 64 * 1024
MAX_CACHE_ENTRIES = 4
READ_CHUNK_BYTES = 8192

FALLBACK_CSS = "/* fallback */\n"
FALLBACK_HTTP_ETAG = 'W/"fallback"'
FALLBACK_THEME: dict[str, Any] = {
    "mode": "dark",
    "etag": "fallback",
    "httpEtag": FALLBACK_HTTP_ETAG,
    "fallback": True,
    "colors": {},
    "css": FALLBACK_CSS,
}

MATUGEN_KEY_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
MATUGEN_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

SUCCESS_TOKENS_BY_MODE: dict[str, dict[str, str]] = {
    "dark": {
        "success": "#b5ccba",
        "success-container": "#374b3e",
        "on-success-container": "#d1e9d6",
    },
    "light": {
        "success": "#2d6a4f",
        "success-container": "#d8f3dc",
        "on-success-container": "#1b4332",
    },
}

_cache_lock = threading.Lock()
_theme_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()


def get_theme_file_path() -> Path:
    """Return active matugen colors.json path from env or default."""
    override = os.environ.get("LABELING_THEME_PATH")
    return Path(override) if override else DEFAULT_MATUGEN_COLORS_PATH


def clear_theme_cache() -> None:
    """Clear the bounded in-memory theme cache."""
    with _cache_lock:
        _theme_cache.clear()


def _set_cached_theme(key: str, http_etag: str, theme: dict[str, Any]) -> None:
    with _cache_lock:
        if key in _theme_cache:
            _theme_cache.move_to_end(key)
        elif len(_theme_cache) >= MAX_CACHE_ENTRIES:
            _theme_cache.popitem(last=False)
        _theme_cache[key] = (http_etag, theme)


def _get_cached_theme(key: str, http_etag: str) -> dict[str, Any] | None:
    with _cache_lock:
        entry = _theme_cache.get(key)
        if entry and entry[0] == http_etag:
            _theme_cache.move_to_end(key)
            return entry[1]
        return None


def _drop_cached_theme(key: str) -> None:
    with _cache_lock:
        _theme_cache.pop(key, None)


def _normalize_weak_tag(tag: str | None) -> str:
    trimmed = (tag or "").strip()
    if trimmed.startswith(("W/", "w/")):
        trimmed = trimmed[2:].strip()
    if len(trimmed) >= 2 and trimmed.startswith('"') and trimmed.endswith('"'):
        trimmed = trimmed[1:-1]
    return trimmed


def etag_matches(if_none_match: str | None, current_etag: str) -> bool:
    """Return True if an If-None-Match header matches current_etag (weak or strong)."""
    if not isinstance(if_none_match, str) or not if_none_match.strip():
        return False
    target = _normalize_weak_tag(current_etag)
    if not target:
        return False

    for raw in if_none_match.split(","):
        candidate = raw.strip()
        if candidate == "*":
            return True
        if _normalize_weak_tag(candidate) == target:
            return True
    return False


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG relative luminance for a #rrggbb hex string."""
    r = int(hex_color[1:3], 16) / 255.0
    g = int(hex_color[3:5], 16) / 255.0
    b = int(hex_color[5:7], 16) / 255.0

    def to_linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    return 0.2126 * to_linear(r) + 0.7152 * to_linear(g) + 0.0722 * to_linear(b)


def sanitize_matugen_palette(raw_obj: Any) -> dict[str, Any]:
    """Validate and sanitize matugen color key/value pairs, matching theme-store.mjs."""
    if not isinstance(raw_obj, dict):
        return {"ok": False, "mode": "dark", "colors": {}, "rejectedCount": 0}

    sanitized: dict[str, str] = {}
    valid_count = 0
    rejected_count = 0

    for raw_key, raw_val in raw_obj.items():
        if valid_count + rejected_count >= 256:
            rejected_count += 1
            break
        if (
            raw_key in {"__proto__", "constructor", "prototype"}
            or not isinstance(raw_key, str)
            or not MATUGEN_KEY_RE.match(raw_key)
            or not isinstance(raw_val, str)
            or not MATUGEN_HEX_RE.match(raw_val)
        ):
            rejected_count += 1
            continue
        kebab_key = raw_key.replace("_", "-")
        sanitized[kebab_key] = raw_val.lower()
        valid_count += 1

    if valid_count == 0:
        return {"ok": False, "mode": "dark", "colors": {}, "rejectedCount": rejected_count}

    ref_bg = sanitized.get("background") or sanitized.get("surface")
    mode = ("dark" if relative_luminance(ref_bg) < 0.5 else "light") if ref_bg else "dark"

    colors = {**sanitized, **SUCCESS_TOKENS_BY_MODE[mode]}
    return {"ok": True, "mode": mode, "colors": colors, "rejectedCount": rejected_count}


def build_theme_css(mode: str, colors: dict[str, str]) -> str:
    """Render sanitized matugen colors into a :root CSS stylesheet."""
    safe_mode = "light" if mode == "light" else "dark"
    lines = [":root {", f"  color-scheme: {safe_mode};"]
    for key in sorted(colors.keys()):
        lines.append(f"  --md-{key}: {colors[key]};")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def read_matugen_theme(theme_file_path: Path | None = None) -> dict[str, Any]:
    """Read matugen colors.json atomically via fstat+bounded read with dark fallback."""
    target = theme_file_path or get_theme_file_path()
    cache_key = str(target)

    fd: int | None = None
    try:
        fd = os.open(target, os.O_RDONLY)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > MAX_THEME_FILE_BYTES:
            _drop_cached_theme(cache_key)
            return FALLBACK_THEME

        http_etag = f'W/"{st.st_mtime_ns}-{st.st_size}"'
        cached = _get_cached_theme(cache_key, http_etag)
        if cached is not None:
            return cached

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_THEME_FILE_BYTES:
                _drop_cached_theme(cache_key)
                return FALLBACK_THEME
            chunks.append(chunk)

        if total == 0:
            _drop_cached_theme(cache_key)
            return FALLBACK_THEME
        raw_bytes = b"".join(chunks)
    except OSError:
        _drop_cached_theme(cache_key)
        return FALLBACK_THEME
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _set_cached_theme(cache_key, http_etag, FALLBACK_THEME)
        return FALLBACK_THEME

    sanitized = sanitize_matugen_palette(parsed)
    if not sanitized["ok"]:
        _set_cached_theme(cache_key, http_etag, FALLBACK_THEME)
        return FALLBACK_THEME

    theme: dict[str, Any] = {
        "mode": sanitized["mode"],
        "etag": http_etag,
        "httpEtag": http_etag,
        "fallback": False,
        "colors": sanitized["colors"],
        "css": build_theme_css(sanitized["mode"], sanitized["colors"]),
    }
    _set_cached_theme(cache_key, http_etag, theme)
    return theme


def build_theme_css_response(request: Request, theme_file_path: Path | None = None) -> Response:
    """Build `/api/theme.css` response with ETag / 304 Not Modified support."""
    theme = read_matugen_theme(theme_file_path)
    headers = {
        "Cache-Control": "no-cache",
        "Vary": "Origin, Sec-Fetch-Site",
        "ETag": theme["httpEtag"],
    }
    if etag_matches(request.headers.get("if-none-match"), theme["httpEtag"]):
        return Response(status_code=304, headers=headers)
    return Response(
        content=theme["css"],
        status_code=200,
        media_type="text/css; charset=utf-8",
        headers=headers,
    )


def build_theme_json_response(request: Request, theme_file_path: Path | None = None) -> Response:
    """Build `/api/theme` JSON response with ETag / 304 Not Modified support."""
    theme = read_matugen_theme(theme_file_path)
    headers = {
        "Cache-Control": "no-cache",
        "Vary": "Origin, Sec-Fetch-Site",
        "ETag": theme["httpEtag"],
    }
    if etag_matches(request.headers.get("if-none-match"), theme["httpEtag"]):
        return Response(status_code=304, headers=headers)
    payload = {
        "mode": theme["mode"],
        "etag": theme["etag"],
        "fallback": theme["fallback"],
        "colors": theme["colors"],
    }
    return Response(
        content=json.dumps(payload),
        status_code=200,
        media_type="application/json; charset=utf-8",
        headers=headers,
    )
