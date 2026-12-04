#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Use the interpreter already provided by the lab image. No pip/conda/venv install.
exec python members/vedant/serving/lab.py "$@"
