#!/usr/bin/env bash
set -euo pipefail

CODE_DIR="/home/naslia/Study/Project1/Code"
DATASET_DIR="/home/naslia/Study/Project1/Dataset_local"
APP_DIR="${CODE_DIR}/labeling_app"
DATA_DIR="${APP_DIR}/data"
DB_PATH="${DATA_DIR}/labeling.db"
EXPORT_DIR="${CODE_DIR}/outputs/labeling_exports"
VENV_PY="${CODE_DIR}/.venv/bin/python"

UNIT_NAME="ser-labeling.service"
UNIT_PATH="${HOME}/.config/systemd/user/${UNIT_NAME}"
TUNNEL_UNIT_NAME="cloudflared-ser.service"
TUNNEL_UNIT_PATH="${HOME}/.config/systemd/user/${TUNNEL_UNIT_NAME}"

DASHBOARD_DIR="/home/naslia/Projects/homeDashboard"
SERVICES_JSON="${DASHBOARD_DIR}/services.json"
SERVER_TEST="${DASHBOARD_DIR}/tests/server.test.mjs"

DRY_RUN=1
PURGE_APP=0

usage() {
  cat <<'EOF'
Usage: teardown.sh [--dry-run] [--apply] [--purge-app]

Options:
  --dry-run    Preview all teardown actions without modifying files or services (default)
  --apply      Export DB, disable/remove ser-labeling.service, cloudflared-ser.service & Tailscale Serve :8085 route,
               deregister from homeDashboard, and delete labeling_app/data/
  --purge-app  When used with --apply, delete entire labeling_app/ instead of only labeling_app/data/
               (never touches Dataset_local/ or outputs/labeling_exports/)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --apply)
      DRY_RUN=0
      shift
      ;;
    --purge-app)
      PURGE_APP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "=== SER Labeling Teardown ==="
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Mode: DRY-RUN (no changes will be made; pass --apply to execute)"
else
  echo "Mode: APPLY (purge_app=${PURGE_APP})"
fi
echo ""

echo "[Step 1/4] Export database before cleanup"
if [[ -f "$DB_PATH" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Would export majority_vote_labels.csv, call_ratings.csv, full_export.json from ${DB_PATH} to ${EXPORT_DIR}"
  else
    if [[ ! -x "$VENV_PY" ]]; then
      echo "Error: Python virtualenv not found at ${VENV_PY}" >&2
      exit 1
    fi
    PYTHONPATH="$CODE_DIR" "$VENV_PY" - "$DB_PATH" "$EXPORT_DIR" <<'PY'
import sys
from pathlib import Path
from labeling_app.backend.metrics import export_all_to_dir

db_path = Path(sys.argv[1])
export_dir = Path(sys.argv[2])
paths = export_all_to_dir(db_path, export_dir)
for key, path in paths.items():
    if not path.is_file():
        raise RuntimeError(f"Expected export file missing: {path}")
    print(f"Exported {key}: {path}")
PY
  fi
else
  echo "No database found at ${DB_PATH}; skipping export."
fi
echo ""

echo "[Step 2/4] Disable Tailscale Serve :8085 route and remove systemd user services (${UNIT_NAME}, ${TUNNEL_UNIT_NAME})"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] tailscale serve --https=8085 off || true"
  for unit_path in "$UNIT_PATH" "$TUNNEL_UNIT_PATH"; do
    unit="$(basename "$unit_path")"
    echo "[dry-run] systemctl --user disable --now ${unit} || true"
    if [[ -e "$unit_path" ]]; then
      echo "[dry-run] rm -f ${unit_path}"
    else
      echo "[dry-run] (unit file not present at ${unit_path})"
    fi
  done
  echo "[dry-run] systemctl --user daemon-reload"
else
  if command -v tailscale >/dev/null 2>&1; then
    tailscale serve --https=8085 off || true
  fi
  for unit_path in "$UNIT_PATH" "$TUNNEL_UNIT_PATH"; do
    unit="$(basename "$unit_path")"
    systemctl --user disable --now "$unit" || true
    rm -f "$unit_path"
  done
  systemctl --user daemon-reload
fi
echo ""

echo "[Step 3/4] Deregister ser-labeling and cloudflared-ser from homeDashboard and verify tests"
if [[ "$DRY_RUN" -eq 1 ]]; then
  node - "$SERVICES_JSON" "$SERVER_TEST" <<'NODE'
const fs = require('node:fs');
const [servicesPath, testPath] = process.argv.slice(2);
const servicesData = JSON.parse(fs.readFileSync(servicesPath, 'utf8'));
const testSrc = fs.readFileSync(testPath, 'utf8');
for (const id of ['ser-labeling', 'cloudflared-ser']) {
  const hasSvc = servicesData.services.some((s) => s.id === id);
  console.log(`[dry-run] services.json contains ${id}: ${hasSvc}`);
  const hasTestRef = testSrc.includes(`'${id}'`);
  console.log(`[dry-run] server.test.mjs contains ${id}: ${hasTestRef}`);
}
NODE
  echo "[dry-run] node --test ${SERVER_TEST}"
  echo "[dry-run] systemctl --user restart home-dashboard.service"
else
  node - "$SERVICES_JSON" "$SERVER_TEST" <<'NODE'
const fs = require('node:fs');

const [servicesPath, testPath] = process.argv.slice(2);
const servicesData = JSON.parse(fs.readFileSync(servicesPath, 'utf8'));
const targetIds = new Set(['ser-labeling', 'cloudflared-ser']);
const beforeCount = servicesData.services.length;
const filtered = servicesData.services.filter((s) => !targetIds.has(s.id));

if (filtered.length !== beforeCount) {
  servicesData.services = filtered;
  fs.writeFileSync(servicesPath, JSON.stringify(servicesData, null, 2) + '\n', 'utf8');
  console.log(`Removed SER entries from ${servicesPath} (${beforeCount} -> ${filtered.length})`);
} else {
  console.log(`SER entries not found in ${servicesPath}; leaving unchanged`);
}

let testSrc = fs.readFileSync(testPath, 'utf8');
if ([...targetIds].some((id) => testSrc.includes(`'${id}'`))) {
  const newCount = filtered.length;
  for (const id of targetIds) {
    testSrc = testSrc.replace(`, '${id}'`, '');
  }
  testSrc = testSrc.replace(
    /services\.json integrity: \d+ entries/,
    `services.json integrity: ${newCount} entries`,
  );
  testSrc = testSrc.replace(
    /assert\.equal\(services\.length, \d+\);/,
    `assert.equal(services.length, ${newCount});`,
  );
  testSrc = testSrc.replace(
    /assert\.equal\(svcJson\.services\.length, \d+\);/,
    `assert.equal(svcJson.services.length, ${newCount});`,
  );
  fs.writeFileSync(testPath, testSrc, 'utf8');
  console.log(`Updated ${testPath} (expected service count: ${newCount})`);
} else {
  console.log(`SER entries not found in ${testPath}; leaving unchanged`);
}
NODE
  node --test "$SERVER_TEST"
  systemctl --user restart home-dashboard.service
fi
echo ""

echo "[Step 4/4] Clean up runtime data / application files"
echo "Protected (never touched): ${DATASET_DIR} and ${EXPORT_DIR}"
if [[ "$PURGE_APP" -eq 1 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Would delete entire application directory: ${APP_DIR}"
  else
    rm -rf "$APP_DIR"
    echo "Deleted ${APP_DIR}"
  fi
else
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Would delete runtime data directory: ${DATA_DIR}"
  else
    rm -rf "$DATA_DIR"
    echo "Deleted ${DATA_DIR}"
  fi
fi

echo ""
echo "Teardown complete."
