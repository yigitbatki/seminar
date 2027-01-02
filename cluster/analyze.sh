#!/usr/bin/env bash
# Tables (CSV, LaTeX) and figures from all finished runs in $DRIVE_ROOT; CPU only, a few minutes.
# usage: bash cluster/analyze.sh [OUT_DIR]      (default $DRIVE_ROOT/report)
set -euo pipefail
source "$(dirname "$0")/env.sh"
OUT=${1:-$DRIVE_ROOT/report}
[ -x "$BASE/analysis-venv/bin/python" ] || { uv venv -q -p 3.10 "$BASE/analysis-venv" \
  && uv pip install -q --python "$BASE/analysis-venv/bin/python" numpy pandas scipy matplotlib; }
"$BASE/analysis-venv/bin/python" "$SEMINAR_REPO/report/report_analysis.py" "$DRIVE_ROOT" "$OUT"
echo "written to $OUT"
