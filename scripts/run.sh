#!/usr/bin/env bash
# Zero-Gatekeeper macOS/Linux auto-setup & launch script for
# RGB Webcam Office Access Control.
#
# Usage:
#   bash scripts/run.sh
#   bash scripts/run.sh --port 5001 --camera 1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required. Install Python 3.10+ and re-run."
  exit 1
fi

VENV_DIR="${PROJECT_DIR}/venv"
VENV_PY="${VENV_DIR}/bin/python"

if [ ! -x "${VENV_PY}" ]; then
  echo "[1/3] Creating virtual environment in ./venv ..."
  python3 -m venv "${VENV_DIR}"
fi

if ! "${VENV_PY}" -c "import flask, deepface, cv2, pandas, tf_keras" >/dev/null 2>&1; then
  echo "[2/3] Installing dependencies from requirements.txt ..."
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install -r "${PROJECT_DIR}/requirements.txt"
else
  echo "[2/3] Dependencies already installed in ./venv."
fi

echo "[3/3] Launching RGB Biometric Office Access Control on http://127.0.0.1:5001 ..."
exec "${VENV_PY}" "${PROJECT_DIR}/app.py" "$@"
