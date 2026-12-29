#!/usr/bin/env bash
# Launch both RetroSchem web servers side-by-side:
#   - Public Storefront:  http://localhost:8000  (backend.main:app)
#   - Internal R&D Studio: http://localhost:8001 (backend.studio_main:app)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UVICORN="${ROOT_DIR}/.venv/bin/uvicorn"
if [[ ! -x "${UVICORN}" ]]; then
  UVICORN="uvicorn"
fi

STOREFRONT_PORT="${STOREFRONT_PORT:-8000}"
STUDIO_PORT="${STUDIO_PORT:-8001}"
BILLING_MODE="${RETROSCHEM_BILLING_MODE:-free}"

cd "${ROOT_DIR}"

echo "Starting RetroSchem Storefront on http://localhost:${STOREFRONT_PORT} (billing=${BILLING_MODE})"
RETROSCHEM_BILLING_MODE="${BILLING_MODE}" "${UVICORN}" backend.main:app --host 0.0.0.0 --port "${STOREFRONT_PORT}" &
PID_SF=$!

echo "Starting RetroSchem R&D Studio on http://127.0.0.1:${STUDIO_PORT}"
"${UVICORN}" backend.studio_main:app --host 127.0.0.1 --port "${STUDIO_PORT}" &
PID_STUDIO=$!

cleanup() {
  echo "Stopping RetroSchem servers..."
  kill "${PID_SF}" "${PID_STUDIO}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

wait "${PID_SF}" "${PID_STUDIO}"
