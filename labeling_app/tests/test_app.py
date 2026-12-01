"""Integration tests for FastAPI endpoints, auth, security headers, theme, and Range audio."""

from __future__ import annotations

import csv
import io
import json
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from labeling_app.backend import app as app_module
from labeling_app.backend import auth as auth_module
from labeling_app.backend import theme as theme_module
from labeling_app.backend.auth import hash_code, login_rate_limiter, make_code_hint
from labeling_app.backend.db import get_connection, init_db


@pytest.fixture()
def env_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "data" / "labeling.db"
    audio_dir = tmp_path / "data" / "audio"
    theme_path = tmp_path / "colors.json"
    static_dir = tmp_path / "static"

    audio_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "index.html").write_text("<!doctype html><html><body>SER App</body></html>", encoding="utf-8")

    # Create sample MP3 bytes (32 distinct bytes so byte-range tests are exact).
    call_audio_dir = audio_dir / "call_C001"
    call_audio_dir.mkdir(parents=True, exist_ok=True)
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00" + bytes(range(65, 91))
    (call_audio_dir / "seg_001.mp3").write_bytes(mp3_bytes)
    (call_audio_dir / "seg_002.mp3").write_bytes(b"ID3-SECOND-SEGMENT-AUDIO-DATA")

    # Outside file for path traversal test.
    (tmp_path / "secret.mp3").write_bytes(b"SECRET_OUTSIDE_AUDIO")

    theme_path.write_text(
        json.dumps(
            {
                "background": "#111111",
                "surface": "#181818",
                "primary": "#bfc5e8",
                "on_primary": "#292f4b",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("LABELING_DB_PATH", str(db_path))
    monkeypatch.setenv("LABELING_AUDIO_DIR", str(audio_dir))
    monkeypatch.setenv("LABELING_THEME_PATH", str(theme_path))
    monkeypatch.delenv("LABELING_SESSION_SECRET", raising=False)
    monkeypatch.setattr(app_module, "STATIC_DIR", static_dir)

    theme_module.clear_theme_cache()
    login_rate_limiter.reset()

    init_db(db_path)
    conn = get_connection(db_path)
    admin_code = "SER-ADM1-TEST"
    ann1_code = "SER-ANN1-TEST"
    inactive_code = "SER-OFF1-TEST"
    try:
        conn.executemany(
            "INSERT INTO users (display_name, role, code_hash, code_hint, active, created_at) VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')",
            [
                ("naslia", "admin", hash_code(admin_code), make_code_hint(admin_code), 1),
                ("friend1", "annotator", hash_code(ann1_code), make_code_hint(ann1_code), 1),
                ("disabled", "annotator", hash_code(inactive_code), make_code_hint(inactive_code), 0),
            ],
        )
        conn.execute(
            "INSERT INTO calls (call_code, category, duration_sec, total_segments) VALUES (?, ?, ?, ?)",
            ("C001", "Support", 25.0, 3),
        )
        conn.executemany(
            "INSERT INTO segments (call_id, seq_no, speaker, start_sec, end_sec, transcript, audio_path) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 1, "Customer", 0.0, 8.0, "สวัสดีครับ", "call_C001/seg_001.mp3"),
                (1, 2, "Agent", 8.0, 16.0, "ยินดีให้บริการค่ะ", "call_C001/seg_002.mp3"),
                (1, 3, "Customer", 16.0, 25.0, "ขอบคุณครับ", "../secret.mp3"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "db_path": db_path,
        "audio_dir": audio_dir,
        "theme_path": theme_path,
        "static_dir": static_dir,
        "mp3_bytes": mp3_bytes,
        "admin_code": admin_code,
        "ann1_code": ann1_code,
        "inactive_code": inactive_code,
    }


def test_health_csp_and_spa_serving(env_setup) -> None:
    client = TestClient(app_module.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"ok": True}
    assert "default-src 'none'" in res.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in res.headers["content-security-policy"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "SER App" in root_res.text
    assert "default-src 'none'" in root_res.headers["content-security-policy"]

    # Unknown API route returns JSON 404, not SPA index.html
    api_404 = client.get("/api/nonexistent")
    assert api_404.status_code == 404


def test_theme_endpoints_etag_304_and_fallback(env_setup) -> None:
    client = TestClient(app_module.app)
    r_json = client.get("/api/theme")
    assert r_json.status_code == 200
    data = r_json.json()
    assert data["mode"] == "dark"
    assert data["fallback"] is False
    assert data["colors"]["primary"] == "#bfc5e8"
    etag = r_json.headers["etag"]

    # 304 on matching ETag
    r_304 = client.get("/api/theme", headers={"If-None-Match": etag})
    assert r_304.status_code == 304

    r_css = client.get("/api/theme.css")
    assert r_css.status_code == 200
    assert "text/css" in r_css.headers["content-type"]
    assert "--md-primary: #bfc5e8;" in r_css.text
    assert client.get("/api/theme.css", headers={"If-None-Match": r_css.headers["etag"]}).status_code == 304

    # Oversized >64KB file falls back safely to dark fallback
    env_setup["theme_path"].write_text("{" + (" " * (65 * 1024)) + "}", encoding="utf-8")
    os.utime(env_setup["theme_path"], (2_000_000_000, 2_000_000_000))
    theme_module.clear_theme_cache()
    r_fallback = client.get("/api/theme")
    assert r_fallback.status_code == 200
    assert r_fallback.json()["fallback"] is True
    assert r_fallback.json()["mode"] == "dark"
    assert r_fallback.headers["etag"] == 'W/"fallback"'


def test_auth_login_cookies_secret_permissions_and_rate_limit(env_setup) -> None:
    client = TestClient(app_module.app)

    # Unauthenticated checks
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/calls").status_code == 401
    assert client.get("/api/audio/1").status_code == 401

    # Inactive user rejected
    r_inactive = client.post("/api/auth/login", json={"code": env_setup["inactive_code"]})
    assert r_inactive.status_code == 401

    # Login with whitespace & lowercase normalized; X-Forwarded-Proto: https sets Secure flag
    r_https = client.post(
        "/api/auth/login",
        json={"code": f"  {env_setup['admin_code'].lower()}  "},
        headers={"X-Forwarded-Proto": "https"},
    )
    assert r_https.status_code == 200
    assert r_https.json()["user"]["display_name"] == "naslia"
    set_cookie_hdr = r_https.headers["set-cookie"]
    assert "HttpOnly" in set_cookie_hdr
    assert "SameSite=lax" in set_cookie_hdr or "SameSite=Lax" in set_cookie_hdr
    assert "Secure" in set_cookie_hdr

    # Secret file created with 0600 permissions
    secret_file = env_setup["db_path"].parent / ".session_secret"
    assert secret_file.is_file()
    mode = stat.S_IMODE(os.stat(secret_file).st_mode)
    assert mode == 0o600

    # Over HTTPS base_url, the Secure cookie is sent back and authenticates /api/auth/me
    https_client = TestClient(app_module.app, base_url="https://testserver")
    assert https_client.post("/api/auth/login", json={"code": env_setup["admin_code"]}).status_code == 200
    assert https_client.get("/api/auth/me").status_code == 200
    assert https_client.post("/api/auth/logout").status_code == 200
    assert https_client.get("/api/auth/me").status_code == 401

    # Rate limit after 5 failures -> 429
    login_rate_limiter.reset()
    for _ in range(5):
        bad = client.post("/api/auth/login", json={"code": "SER-BAD0-0000"})
        assert bad.status_code == 401
    blocked = client.post("/api/auth/login", json={"code": env_setup["admin_code"]})
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers


def test_labeling_rating_and_audio_range_streaming(env_setup) -> None:
    client = TestClient(app_module.app)
    r_login = client.post("/api/auth/login", json={"code": env_setup["ann1_code"]})
    assert r_login.status_code == 200

    # Calls list & detail never leak audio_path
    calls_res = client.get("/api/calls")
    assert calls_res.status_code == 200
    calls = calls_res.json()["calls"]
    assert len(calls) == 1
    assert calls[0]["labeled_count"] == 0
    assert calls[0]["rated"] is False

    detail_res = client.get("/api/calls/1")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert len(detail["segments"]) == 3
    for seg in detail["segments"]:
        assert "audio_path" not in seg
        assert "seg_001.mp3" not in json.dumps(seg)

    # Label upsert & validation
    bad_label = client.put("/api/segments/1/label", json={"emotion": "Excited", "listened_sec": 4.0})
    assert bad_label.status_code == 422

    ok_label = client.put("/api/segments/1/label", json={"emotion": "Frustrated", "listened_sec": 5.5})
    assert ok_label.status_code == 200
    assert ok_label.json()["emotion"] == "Frustrated"
    assert ok_label.json()["labeled_count"] == 1

    # Editing keeps MAX(listened_sec)
    edit_label = client.put("/api/segments/1/label", json={"emotion": "Angry", "listened_sec": 1.0})
    assert edit_label.status_code == 200
    assert edit_label.json()["emotion"] == "Angry"
    assert edit_label.json()["listened_sec"] == 5.5

    # Call rating validation & upsert
    bad_rating = client.put(
        "/api/calls/1/rating",
        json={
            "interaction_quality": True,
            "agent_empathy": 8,
            "agent_engagement": 8,
            "client_satisfaction": 7,
            "resolution": "Resolved",
            "note": "invalid bool",
        },
    )
    assert bad_rating.status_code == 422

    ok_rating = client.put(
        "/api/calls/1/rating",
        json={
            "interaction_quality": 4,
            "agent_empathy": 7,
            "agent_engagement": 8,
            "client_satisfaction": 6,
            "resolution": "Needs Further Action",
            "note": "follow up needed",
        },
    )
    assert ok_rating.status_code == 200
    assert ok_rating.json()["rating"]["resolution"] == "Needs Further Action"

    # Full audio + Range 206 + invalid Range 416 + path traversal rejected
    full_audio = client.get("/api/audio/1")
    assert full_audio.status_code == 200
    assert full_audio.headers["content-type"] == "audio/mpeg"
    assert full_audio.headers["accept-ranges"] == "bytes"
    assert full_audio.content == env_setup["mp3_bytes"]

    partial = client.get("/api/audio/1", headers={"Range": "bytes=0-9"})
    assert partial.status_code == 206
    assert partial.headers["content-type"] == "audio/mpeg"
    assert partial.headers["content-range"] == f"bytes 0-9/{len(env_setup['mp3_bytes'])}"
    assert partial.content == env_setup["mp3_bytes"][:10]

    suffix = client.get("/api/audio/1", headers={"Range": "bytes=-4"})
    assert suffix.status_code == 206
    assert suffix.content == env_setup["mp3_bytes"][-4:]

    bad_range = client.get("/api/audio/1", headers={"Range": "bytes=9999-10000"})
    assert bad_range.status_code == 416
    assert bad_range.headers["content-range"] == f"bytes */{len(env_setup['mp3_bytes'])}"

    # Segment 3 has `../secret.mp3` -> must be rejected cleanly
    traversal = client.get("/api/audio/3")
    assert traversal.status_code == 404
    assert b"SECRET_OUTSIDE_AUDIO" not in traversal.content


def test_admin_rbac_user_management_and_exports(env_setup) -> None:
    ann_client = TestClient(app_module.app)
    assert ann_client.post("/api/auth/login", json={"code": env_setup["ann1_code"]}).status_code == 200

    # Annotator blocked from all admin endpoints
    assert ann_client.get("/api/admin/overview").status_code == 403
    assert ann_client.post("/api/admin/users", json={"display_name": "x", "role": "annotator"}).status_code == 403
    assert ann_client.patch("/api/admin/users/2", json={"active": False}).status_code == 403
    assert ann_client.delete("/api/admin/users/2").status_code == 403
    assert ann_client.get("/api/admin/export.json").status_code == 403
    assert ann_client.get("/api/admin/export.csv?type=segments").status_code == 403

    # Admin session
    admin_client = TestClient(app_module.app)
    assert admin_client.post("/api/auth/login", json={"code": env_setup["admin_code"]}).status_code == 200

    # Create user
    created = admin_client.post(
        "/api/admin/users",
        json={"display_name": "friend2", "role": "annotator"},
    )
    assert created.status_code == 201
    new_user = created.json()["user"]
    new_code = created.json()["access_code"]
    assert new_code.startswith("SER-")
    assert new_user["code_hint"] == "SER-••••"

    # New user can log in
    new_client = TestClient(app_module.app)
    assert new_client.post("/api/auth/login", json={"code": new_code}).status_code == 200
    assert new_client.get("/api/auth/me").json()["user"]["display_name"] == "friend2"

    # Regenerate code invalidates existing session cookie
    regen = admin_client.patch(f"/api/admin/users/{new_user['id']}", json={"regenerate_code": True})
    assert regen.status_code == 200
    fresh_code = regen.json()["access_code"]
    assert fresh_code != new_code
    assert new_client.get("/api/auth/me").status_code == 401

    # Deactivate user & self-deactivation guard
    assert admin_client.patch("/api/admin/users/1", json={"active": False}).status_code == 400
    deact = admin_client.patch(f"/api/admin/users/{new_user['id']}", json={"active": False})
    assert deact.status_code == 200
    assert deact.json()["user"]["active"] is False
    assert new_client.post("/api/auth/login", json={"code": fresh_code}).status_code == 401

    # Admin overview + exports
    ann_client.put("/api/segments/1/label", json={"emotion": "Angry", "listened_sec": 4.0})
    admin_client.put("/api/segments/1/label", json={"emotion": "Angry", "listened_sec": 4.0})
    overview = admin_client.get("/api/admin/overview")
    assert overview.status_code == 200
    ov = overview.json()
    assert ov["total_calls"] == 1
    assert ov["total_segments"] == 3
    assert ov["fleiss_kappa"]["evaluated_segments"] == 1
    assert ov["class_distribution"]["raw_counts"]["Angry"] == 2

    exp_json = admin_client.get("/api/admin/export.json")
    assert exp_json.status_code == 200
    assert len(exp_json.json()["segments"]) == 3

    exp_csv = admin_client.get("/api/admin/export.csv?type=segments")
    assert exp_csv.status_code == 200
    parsed_csv = list(csv.DictReader(io.StringIO(exp_csv.text)))
    assert len(parsed_csv) == 3

    assert admin_client.get("/api/admin/export.csv?type=invalid").status_code == 400

    # Delete user guards & cascading deletion
    assert admin_client.delete("/api/admin/users/1").status_code == 400
    assert admin_client.delete("/api/admin/users/9999").status_code == 404

    temp_created = admin_client.post(
        "/api/admin/users",
        json={"display_name": "temp_user", "role": "annotator"},
    )
    assert temp_created.status_code == 201
    temp_user = temp_created.json()["user"]
    temp_code = temp_created.json()["access_code"]

    temp_client = TestClient(app_module.app)
    assert temp_client.post("/api/auth/login", json={"code": temp_code}).status_code == 200
    assert temp_client.put("/api/segments/2/label", json={"emotion": "Sad", "listened_sec": 3.0}).status_code == 200
    assert temp_client.put(
        "/api/calls/1/rating",
        json={
            "interaction_quality": 3,
            "agent_empathy": 5,
            "agent_engagement": 5,
            "client_satisfaction": 5,
            "resolution": "Resolved",
            "note": "temp rating",
        },
    ).status_code == 200

    deleted = admin_client.delete(f"/api/admin/users/{temp_user['id']}")
    assert deleted.status_code == 200
    del_body = deleted.json()
    assert del_body["ok"] is True
    assert del_body["deleted_user_id"] == temp_user["id"]
    assert del_body["display_name"] == "temp_user"
    assert del_body["deleted_labels"] == 1
    assert del_body["deleted_ratings"] == 1

    assert temp_client.get("/api/auth/me").status_code == 401
    ov_after = admin_client.get("/api/admin/overview").json()
    assert all(u["id"] != temp_user["id"] for u in ov_after["users"])
    assert "Sad" not in {
        seg["majority_emotion"]
        for seg in admin_client.get("/api/admin/export.json").json()["segments"]
        if seg["segment_id"] == 2
    }
    assert all(r["user_id"] != temp_user["id"] for r in admin_client.get("/api/admin/export.json").json()["call_ratings"])


def test_get_client_ip_prefers_cf_connecting_ip_from_loopback_only() -> None:
    from types import SimpleNamespace
    from starlette.datastructures import Headers

    cf_req = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers=Headers({
            "CF-Connecting-IP": " 203.0.113.5 ",
            "X-Forwarded-For": "198.51.100.2, 10.0.0.1",
        }),
    )
    assert auth_module.get_client_ip(cf_req) == "203.0.113.5"

    xff_req = SimpleNamespace(
        client=SimpleNamespace(host="::1"),
        headers=Headers({"X-Forwarded-For": "198.51.100.2, 10.0.0.1"}),
    )
    assert auth_module.get_client_ip(xff_req) == "198.51.100.2"

    spoofed_req = SimpleNamespace(
        client=SimpleNamespace(host="198.51.100.77"),
        headers=Headers({
            "CF-Connecting-IP": "203.0.113.5",
            "X-Forwarded-For": "198.51.100.2",
        }),
    )
    assert auth_module.get_client_ip(spoofed_req) == "198.51.100.77"
