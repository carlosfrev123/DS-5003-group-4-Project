#!/usr/bin/env bash
# Rebuild everything from data/raw/: cleaned data -> models -> figures -> key numbers -> notebooks.
# Usage:  bash run_all.sh            (full run, ~2 minutes)
#         bash run_all.sh --no-notebooks
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"

echo "== 1/5 Data preparation (data/raw -> data/processed)"
"$PYTHON" src/data_prep.py

echo "== 2/5 Models (results/tables)"
"$PYTHON" src/models.py

echo "== 3/5 Figures (results/figures)"
"$PYTHON" src/figures.py

echo "== 4/5 Key numbers (results/key_numbers.md)"
"$PYTHON" src/summarize.py > /dev/null
echo "Wrote results/key_numbers.md"

if [[ "${1:-}" != "--no-notebooks" ]]; then
  echo "== 5/5 Executing notebooks"
  "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=900 notebooks/*.ipynb
fi

echo "Done."
