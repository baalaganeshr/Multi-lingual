#!/usr/bin/env bash
set -euo pipefail

if [ -z "${PYTHON:-}" ]; then
  PYTHON=python3
fi

if [ $# -lt 1 ]; then
  ENV_DIR=".venv"
else
  ENV_DIR="$1"
fi

$PYTHON -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

echo "Environment ready in $ENV_DIR"
