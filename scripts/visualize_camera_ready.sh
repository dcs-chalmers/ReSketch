#!/usr/bin/env bash

set -euo pipefail

# Generate single-column (acmsmall) camera-ready figures.
# Usage: bash scripts/visualize_camera_ready.sh [DATA_FOLDER] [OUT_DIR]
FOLDER="${1:-results/raw}"
if [ -n "${2:-}" ]; then
    OUT_DIR="$2"
elif [ "$FOLDER" = "results/raw" ]; then
    OUT_DIR="output/acmsmall"
else
    OUT_DIR="${FOLDER}/acmsmall"
fi

if [ ! -d "$FOLDER" ]; then
    echo "Error: Directory '$FOLDER' does not exist"
    exit 1
fi

mkdir -p "$OUT_DIR"

if [ -x ".venv/bin/python" ]; then
    PYTHON_CMD=".venv/bin/python"
elif [ -x "venv/bin/python" ]; then
    PYTHON_CMD="venv/bin/python"
else
    PYTHON_CMD="${PYTHON:-python3}"
fi

echo "Generating acmsmall single-column figures from: $FOLDER -> $OUT_DIR"

"$PYTHON_CMD" scripts/visualize_sensitivity_single.py \
    --zipf05-input "${FOLDER}/zipf05/sensitivity_results.json" \
    --caida-input "${FOLDER}/sensitivity_results.json" \
    --imc-input "${FOLDER}/imc/sensitivity_results.json" \
    --zipf15-input "${FOLDER}/zipf15/sensitivity_results.json" \
    --memory-budget 512 --layout acmsmall \
    --output "${OUT_DIR}/sensitivity_combined"

"$PYTHON_CMD" scripts/visualize_performance_breakdown.py \
    --input "${FOLDER}/performance_breakdown_results.json" \
    --layout acmsmall \
    --output "${OUT_DIR}/performance_breakdown"

"$PYTHON_CMD" scripts/visualize_expansion_shrinking_combined.py \
    -i "${FOLDER}/expansion_shrinking_results.json" \
    --input2 "${FOLDER}/imc/expansion_shrinking_results.json" \
    --layout acmsmall \
    -o "${OUT_DIR}/expansion_shrinking_combined"

"$PYTHON_CMD" scripts/visualize_merge_quantiles_ratio.py \
    --input "${FOLDER}/merge_results.json" \
    --show-elastic --layout acmsmall \
    --output "${OUT_DIR}/merge_quantiles_ratio"

"$PYTHON_CMD" scripts/visualize_partition_quantiles_ratio.py \
    --input "${FOLDER}/partition_results.json" \
    --layout acmsmall \
    --output "${OUT_DIR}/partition_quantiles_ratio"

echo "Done generating acmsmall figures in: $OUT_DIR"
