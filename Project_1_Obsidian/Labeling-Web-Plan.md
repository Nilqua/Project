# Implementation Plan: Talmo-Styled Self-Labeling Web App (`ser-labeling`)

> **Status:** Approved by master (`2026-11-30`) — paused before launching Gemini-only `/swarm` due to quota exhaustion; ready to execute immediately on resume.

## Goal Description

Build a private, responsive (Phone & PC) **Talmo Matte Monochrome + live `matugen` Pop** web application at `/home/naslia/Study/Project1/Code/labeling_app/`, bound to `127.0.0.1:8085`, for 3+ annotators to label the 15 curated Thai-H2H calls (`380` raw turns, filtered & split into `.mp3 64kbps` clips) with:
- **Utterance-level emotion labels** (`Angry`, `Frustrated`, `Sad`, `Neutral`, `Happy`, plus `Unclear`)
- **Paper-backed Call-Level QA ratings** (**Schmitt & Ultes, 2015** `Interaction Quality 1–5` + **Feng & Devillers, 2023** `Agent Empathy 0–10`, `Agent Engagement 0–10`, `Client Satisfaction 0–10`, `Resolution`)
- **1-Person = 1-Code Authentication** (personal Access Code login, Admin progress & code generator, strict auth guard on all audio/API endpoints)
- **Live Agreement & Export Analytics** (`Majority Vote`, `Class Distribution`, `Fleiss' Kappa`, `ICC(2,1)`, `Krippendorff's Alpha`, `Tie Cases`, and `CSV/JSON` export)
- **`systemd --user` + `homeDashboard` integration** on `:8085`, proxy-ready for **Cloudflare Tunnel**.

---

## User Review Required

> [!IMPORTANT]
> **Python Environment Packages:** We need to install `fastapi`, `uvicorn[standard]`, `pytest`, and `httpx` into `/home/naslia/Study/Project1/Code/.venv` (not currently installed).

> [!IMPORTANT]
> **Systemd Service & `homeDashboard` Registration:** We will create `~/.config/systemd/user/ser-labeling.service`, add `ser-labeling` (`127.0.0.1:8085`, `https://laptop.warg-wall.ts.net:8085`) to `/home/naslia/Projects/homeDashboard/services.json`, and update the web-group service assertion in `/home/naslia/Projects/homeDashboard/tests/server.test.mjs`, then restart `home-dashboard.service` and `ser-labeling.service`.

> [!WARNING]
> **Dataset Licensing & Privacy (`CC BY-NC 4.0`):** `labeling_app/data/` (sliced `.mp3` clips, SQLite DB, `.session_secret`, and `initial_codes.txt`) MUST be added to `/home/naslia/Study/Project1/Code/.gitignore` so Thai-H2H audio and user access codes are never committed or pushed to GitHub.

> [!NOTE]
> **Cloudflare Tunnel Readiness:** Authentication uses an HMAC-SHA256 signed `HttpOnly` `SameSite=Lax` cookie, automatically toggling `Secure` when `X-Forwarded-Proto: https` is present, and permits dynamic tunnel `Host` headers while enforcing session auth (`401`) on every `/api/*` and `/api/audio/*` request.

---

## Architecture Overview

```mermaid
flowchart LR
    U["Phone / PC Browser<br/>(Local :8085 / Tailscale / Cloudflare Tunnel)"] -->|"HTTPS / Range Audio / JSON"| API["FastAPI + Uvicorn<br/>(127.0.0.1:8085)"]
    API -->|"Auth Guard (1-Code Cookie)"| AUTH["auth.py<br/>(HMAC Session + Rate Limit)"]
    API -->|"ETag / 304 Live Palette"| THM["theme.py<br/>(matugen colors.json <=64KB)"]
    API -->|"HTTP 206 Range Stream"| AUD["labeling_app/data/audio/<br/>(.mp3 64kbps mono 16kHz)"]
    API -->|"Read / Upsert"| DB["SQLite WAL<br/>(labeling_app/data/labeling.db)"]
    API -->|"Admin Analytics"| MET["metrics.py<br/>(Majority Vote, Kappa, ICC, Alpha)"]
    HD["homeDashboard (:8080)"] -->|"systemctl --user"| API
```

---

## Proposed Changes

### 1. Data & Audio Preparation (`labeling_app/scripts/`)

#### [NEW] prepare_data.py
Reads `/home/naslia/Study/Project1/Dataset_local/ThaiH2H_selected_15/selected_15_manifest.json` and `scriptfiles/*.txt` + `audiofiles/*.wav`:
- Filters out pure `Noise` / empty turns.
- Splits any turn longer than `20.0s` into balanced `10–15s` sub-segments (preferring silence points via `ffmpeg` `silencedetect`, falling back to clean midpoint split).
- Encodes each segment as mono `16kHz` `.mp3` (`64kbps`) into `labeling_app/data/audio/call_<id>/seg_<seq>.mp3` for smooth mobile/iOS playback over cellular data.
- Seeds `labeling_app/data/labeling.db` with all 15 calls and ordered segments, plus initial users (`admin` for master + 3 annotator slots: `chatmongkol`, `friend1`, `friend2`) writing their one-time personal codes to `labeling_app/data/initial_codes.txt` (`chmod 600`).

---

### 2. FastAPI Backend (`labeling_app/backend/`)

#### [NEW] db.py
SQLite connection helper (WAL mode, foreign keys enabled) and schema initialization:
- `users`: `id`, `display_name`, `role` (`admin` | `annotator`), `code_hash`, `code_hint`, `active`, `created_at`
- `calls`: `id`, `call_code`, `category`, `duration_sec`, `total_segments`
- `segments`: `id`, `call_id`, `seq_no`, `speaker` (`Customer` | `Agent`), `start_sec`, `end_sec`, `transcript`, `audio_path`
- `segment_labels`: `user_id`, `segment_id`, `emotion`, `listened_sec`, `updated_at` (`UNIQUE(user_id, segment_id)`)
- `call_ratings`: `user_id`, `call_id`, `interaction_quality` (`1–5`), `agent_empathy` (`0–10`), `agent_engagement` (`0–10`), `client_satisfaction` (`0–10`), `resolution`, `note`, `updated_at` (`UNIQUE(user_id, call_id)`)

#### [NEW] auth.py
- Single-code login (`POST /api/auth/login`), logout (`POST /api/auth/logout`), and current user check (`GET /api/auth/me`).
- HMAC-SHA256 signed `HttpOnly` cookie (`ser_session`, `SameSite=Lax`, `Secure` set automatically on HTTPS / `X-Forwarded-Proto: https`) using secret persisted in `labeling_app/data/.session_secret` (`0600`).
- Per-IP login rate limiter against code guessing; `require_user` and `require_admin` FastAPI dependencies.

#### [NEW] theme.py
- Python port of `homeDashboard/lib/theme-store.mjs`: bounded (`<=64KB`) TOCTOU-safe read of `~/.local/state/quickshell/user/generated/colors.json`, `ETag` + `304 Not Modified`, serving `/api/theme.css` and `/api/theme`.

#### [NEW] metrics.py
- Exact statistical calculations for Admin dashboard & Export:
  - **Majority Vote** per segment (excluding `Unclear` when computing consensus or flagging 1–1–1 ties explicitly into `tie_cases`)
  - **Class Distribution** (raw annotator counts & Majority-Vote distribution)
  - **`Fleiss' Kappa`** across annotators for 5-class utterance labels + Landis & Koch band label
  - **`ICC(2,1)`** (two-way random, single measures) & **Krippendorff's Alpha** (interval) for call-level ratings (`1–5` and `0–10`)
  - Clean `CSV` and `JSON` export builders.

#### [NEW] app.py
- FastAPI application with strict CSP headers (`default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; media-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'`).
- Endpoints:
  - `GET /api/health`
  - `GET /api/theme.css` & `GET /api/theme`
  - `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
  - `GET /api/calls` (15 calls + per-user progress counts + call rating status)
  - `GET /api/calls/{call_id}` (ordered segments + user's existing labels + user's call rating)
  - `PUT /api/segments/{segment_id}/label` (upserts emotion + `listened_sec`, supporting edits anytime)
  - `PUT /api/calls/{call_id}/rating` (upserts Schmitt & Ultes 1–5 + Feng & Devillers 0–10 + resolution)
  - `GET /api/audio/{segment_id}` (auth-required HTTP `206 Partial Content` Range streaming with path-traversal guard)
  - `GET /api/admin/overview`, `POST /api/admin/users` (create user & issue personal code), `PATCH /api/admin/users/{id}` (toggle active / regenerate code), `GET /api/admin/export.json`, `GET /api/admin/export.csv`

---

### 3. Talmo Monochrome + `matugen` Pop Frontend (`labeling_app/static/`)

#### [NEW] fonts/urbanist-latin-variable.woff2
Self-hosted copy from `/home/naslia/Projects/homeDashboard/public/fonts/urbanist-latin-variable.woff2` (`font-src 'self'`).

#### [NEW] index.html, styles.css, theme.js, charts.js, app.js
Strict DOM-API construction (`document.createElement`, `createElementNS`, `.textContent` — zero `innerHTML`, zero inline `style="..."` attributes):
- **Design Tokens:** Exact Talmo Dark (`#0d0d0d` / `#161616` / `#080808`) & Light (`#e5e5e2` / `#f2f2f2` / `#080808`), `1px` hairlines, `24px` bento cards, luminance-safe `--pop` / `--pop-ink`, `tabular-nums`, `100svh` mobile viewport, fixed `#080808` mobile bottom pill dock with sliding thumb (`<=760px`), desktop View Transitions isolated to `.main-container`.
- **Login Gate:** `#080808` ink hero card accepting a single personal Access Code (supports `?code=` URL prefill if shared via link).
- **Calls Dashboard (`Calls`):** 4-KPI strip (Completed Calls, Labeled Turns, Remaining, Current Role) + 15-call bento grid with CSS `scaleX` progress meters (`ยังไม่เริ่ม` / `กำลังทำ X/Y` / `เสร็จแล้ว`) and one-click Resume / Edit.
- **Labeling Workspace (`Label`):**
  - Sequential turn player (`1 → N`) with `ลูกค้า` / `พนักงาน` badge.
  - Native `<audio>` player + **Play Previous Turn** context button + **Show/Hide Transcript** toggle (hidden by default).
  - **Quality Guard:** Emotion buttons require `>= 50%` playback of the current clip (or 1 play) on first label; revisiting an already-labeled turn allows instant editing.
  - Large thumb-friendly buttons on Phone (`Angry`, `Frustrated`, `Sad`, `Neutral`, `Happy`, `Unclear`) + PC hotkeys (`1–6`, `Space` play/pause, `← / →` prev/next) + auto-save toast.
  - Collapsible **Segment Timeline Drawer** showing all turns & current labels for instant jump/edit.
  - **Calibration Modal (`?` button):** 5-emotion guide highlighting `Angry` vs. `Frustrated` cues.
- **Call-Level QA Modal / View:** Opens automatically when the final turn of a call is labeled (and accessible anytime via button), presenting **Interaction Quality (1–5)** + **Agent Empathy (0–10)**, **Agent Engagement (0–10)**, **Client Satisfaction (0–10)**, and **Resolution** (`Resolved` / `Unresolved` / `Needs Further Action`).
- **Admin View (`Admin`, visible to admin only):** Annotator progress table, one-click create/copy personal Access Codes, live **Fleiss' Kappa**, **ICC(2,1)**, **Krippendorff's Alpha**, pure SVG **Class Distribution** capsule bars (`charts.js`), **Tie Cases** list, and **Export CSV / JSON**.

---

### 4. Service Integration & Git Hygiene

#### [NEW] ~/.config/systemd/user/ser-labeling.service
Runs `/home/naslia/Study/Project1/Code/.venv/bin/uvicorn labeling_app.backend.app:app --host 127.0.0.1 --port 8085 --proxy-headers --forwarded-allow-ips=127.0.0.1` with `WorkingDirectory=/home/naslia/Study/Project1/Code`.

#### [MODIFY] /home/naslia/Projects/homeDashboard/services.json & tests/server.test.mjs
Add `ser-labeling` (`name: "SER Labeling"`, `group: "web"`, `unit: "ser-labeling.service"`, `port: 8085`, `healthPort: 8085`, `url: "https://laptop.warg-wall.ts.net:8085"`) and update the web-group test expectation in `tests/server.test.mjs`.

#### [MODIFY] /home/naslia/Study/Project1/Code/.gitignore
Append `labeling_app/data/` so audio slices, SQLite DB, session secret, and generated personal codes remain local only.

#### [NEW] labeling_app/scripts/teardown.sh
Export-first clean teardown script (defaults to `--dry-run`; supports `--apply` and `--apply --purge-app`).

---

## Clean Teardown & Uninstall Design

- **Strict Containment:** All app code lives in `Study/Project1/Code/labeling_app/`, all runtime data/audio/secrets live solely in `labeling_app/data/`, plus 1 user unit (`~/.config/systemd/user/ser-labeling.service`) and 1 isolated `ser-labeling` entry in `homeDashboard/services.json`.
- **4-Step Safe Removal (`labeling_app/scripts/teardown.sh`):**
  1. **Export First:** Automatically dump final thesis ground truth (`majority_vote_labels.csv`, `call_ratings.csv`, `full_export.json`) into `/home/naslia/Study/Project1/Code/outputs/labeling_exports/` before deleting anything.
  2. **Remove Systemd Service:** Stop, disable, and delete `~/.config/systemd/user/ser-labeling.service`, then run `systemctl --user daemon-reload`.
  3. **Clean `homeDashboard`:** Surgically remove the `ser-labeling` entry from `homeDashboard/services.json` (and revert the assertion in `tests/server.test.mjs`), verify `node --test`, and restart `home-dashboard.service`.
  4. **Purge Data / App:** Delete `labeling_app/data/` (`--apply`) or remove the entire `labeling_app/` directory (`--apply --purge-app`), leaving `Dataset_local/` and `outputs/labeling_exports/` untouched.

---

## Gemini-Only `/swarm` Execution Plan

Per `Preferences.md`, assign Gemini models only:
1. **`audio-prep`** (`Gemini 4 Hydrogen (High)`): Write & run `labeling_app/scripts/prepare_data.py` to slice the 15 calls and seed `labeling.db`.
2. **`backend`** (`Gemini 4 Hydrogen (High)`): Build `labeling_app/backend/` (`db.py`, `auth.py`, `theme.py`, `metrics.py`, `app.py`) + `labeling_app/tests/`.
3. **`frontend`** (`Gemini 4 Hydrogen (High)`): Build Talmo Monochrome + `matugen` Pop SPA (`labeling_app/static/`).
4. **`infra`** (`Gemini 4 Hydrogen (High)`): Install Python web deps in `.venv`, update `.gitignore`, create & start `ser-labeling.service`, update `homeDashboard/services.json` + `tests/server.test.mjs`, restart `home-dashboard.service`, and create + `--dry-run` verify `labeling_app/scripts/teardown.sh`.
5. **`qa-visual-security`** (`Gemini 4 Neon (High)`): Run Playwright visual/responsive audit (Desktop Dark/Light + Mobile `390x844`), verify zero CSP/console errors, verify `401` on unauthenticated `/api/audio/*` & `/api/*`, test `X-Forwarded-Proto: https` cookie behavior, and audit all code.
6. **`monitor`** (`Gemini 3.8 Flash (Low)`): Swarm stall monitor (`swarm_monitor` skill).

---

## Verification Plan

### Automated Tests
1. Backend & statistical accuracy tests:
   ```bash
   /home/naslia/Study/Project1/Code/.venv/bin/pytest /home/naslia/Study/Project1/Code/labeling_app/tests/ -v
   ```
2. `homeDashboard` regression tests:
   ```bash
   node --test /home/naslia/Projects/homeDashboard/tests/server.test.mjs
   ```
3. Playwright UI, audio Range, theme contrast & CSP verification against `http://127.0.0.1:8085` (Desktop Dark/Light + Mobile `390x844`).

### Manual Verification & Tunnel Launch
- Verify `SER Labeling` appears and starts/opens from `homeDashboard` (`:8080`).
- Test logging in with one of the personal codes in `labeling_app/data/initial_codes.txt`, labeling a sample segment, and exposing via Cloudflare Tunnel when ready:
  ```bash
  cloudflared tunnel --url http://127.0.0.1:8085
  ```
