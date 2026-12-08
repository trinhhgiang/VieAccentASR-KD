#!/usr/bin/env bash
# Assemble a self-contained Hugging Face Space folder: app + the two vieasr_kd modules it imports.
#   bash demo/build_space.sh build/space
#   hf upload <hf-user>/vieasr-kd-demo build/space . --repo-type space     # Space created as PRIVATE
set -euo pipefail
OUT=${1:-build/space}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$OUT" && mkdir -p "$OUT/vieasr_kd/data" "$OUT/vieasr_kd/models"
cp "$ROOT/demo/app.py" "$ROOT/demo/requirements.txt" "$OUT/"
cp "$ROOT/demo/SPACE_README.md" "$OUT/README.md"
cp "$ROOT/src/vieasr_kd/__init__.py" "$OUT/vieasr_kd/"
touch "$OUT/vieasr_kd/data/__init__.py" "$OUT/vieasr_kd/models/__init__.py"
cp "$ROOT/src/vieasr_kd/data/text.py" "$OUT/vieasr_kd/data/"
cp "$ROOT/src/vieasr_kd/models/teacher.py" "$OUT/vieasr_kd/models/"
echo "Space folder ready: $OUT"
