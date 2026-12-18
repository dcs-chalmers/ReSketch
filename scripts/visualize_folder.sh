#!/usr/bin/env bash

set -e

# Visualize all results in a given folder
FOLDER=$1

if [ ! -d "$FOLDER" ]; then
    echo "Error: Directory '$FOLDER' does not exist"
    exit 1
fi

echo "Visualizing results in: $FOLDER"

# Activate Python venv if available
[ -d "venv" ] && source venv/bin/activate
[ -d ".venv" ] && source .venv/bin/activate

PYTHON_CMD="${PYTHON:-python3}"
if ! command -v "$PYTHON_CMD" >/dev/null 2>&1; then
    PYTHON_CMD="python"
fi

if ! command -v "$PYTHON_CMD" >/dev/null 2>&1; then
    echo "Error: No Python interpreter found. Set PYTHON=/path/to/python or install python3."
    exit 1
fi

# Function to visualize a specific experiment type
visualize_if_exists() {
    local exp_name=$1
    local json_pattern="${FOLDER}/${exp_name}_results.json"
    
    if [ -f "$json_pattern" ]; then
        echo "Visualizing ${exp_name}..."
        "$PYTHON_CMD" "scripts/visualize_${exp_name}.py" --input "$json_pattern" --output "${FOLDER}/${exp_name}" 2>&1
        echo "${exp_name} visualization complete"
    else
        echo "No ${exp_name}_results.json found, skipping"
    fi
}

visualize_if_exists_with_plot_every() {
    local exp_name=$1
    local plot_every=$2
    local json_pattern="${FOLDER}/${exp_name}_results.json"
    
    if [ -f "$json_pattern" ]; then
        echo "Visualizing ${exp_name}..."
        "$PYTHON_CMD" "scripts/visualize_${exp_name}.py" --input "$json_pattern" --output "${FOLDER}/${exp_name}" --plot-every "$plot_every" 2>&1
        echo "${exp_name} visualization complete"
    else
        echo "No ${exp_name}_results.json found, skipping"
    fi
}

visualize_if_exists_with_plot_every "expansion" 20
visualize_if_exists_with_plot_every "shrinking" 4
visualize_if_exists_with_plot_every "expansion_shrinking" 4

if [ -f "${FOLDER}/imc/expansion_shrinking_results.json" ]; then
    echo "Visualizing IMC expansion/shrinking..."
    "$PYTHON_CMD" "scripts/visualize_expansion_shrinking.py" \
        --input "${FOLDER}/imc/expansion_shrinking_results.json" \
        --output "${FOLDER}/imc/expansion_shrinking" --plot-every 4 2>&1
fi

# Combined CAIDA and IMC expansion/shrinking
if [ -f "${FOLDER}/expansion_shrinking_results.json" ] && [ -f "${FOLDER}/imc/expansion_shrinking_results.json" ]; then
    echo "Visualizing expansion_shrinking_combined..."
    "$PYTHON_CMD" "scripts/visualize_expansion_shrinking_combined.py" \
        -i "${FOLDER}/expansion_shrinking_results.json" \
        --input2 "${FOLDER}/imc/expansion_shrinking_results.json" \
        -o "${FOLDER}/expansion_shrinking_combined" 2>&1
    echo "expansion_shrinking combined visualization complete"
fi

# Paper partition ARE ratios
PARTITION_INPUT="${FOLDER}/partition_results.json"
if [ -f "$PARTITION_INPUT" ]; then
    echo "Visualizing partition_quantiles_ratio..."
    "$PYTHON_CMD" "scripts/visualize_partition_quantiles_ratio.py" --input "$PARTITION_INPUT" --output "${FOLDER}/partition_quantiles_ratio" 2>&1
    echo "partition_quantiles_ratio visualization complete"
fi

# Paper merge ARE ratios
MERGE_INPUT="${FOLDER}/merge_results.json"
if [ -f "$MERGE_INPUT" ]; then
    echo "Visualizing merge_quantiles_ratio..."
    "$PYTHON_CMD" "scripts/visualize_merge_quantiles_ratio.py" --input "$MERGE_INPUT" --output "${FOLDER}/merge_quantiles_ratio" --show-elastic 2>&1
    echo "merge_quantiles_ratio visualization complete"
fi

# Sensitivity with specific memory budget
for sensitivity_folder in "$FOLDER" "$FOLDER/zipf05" "$FOLDER/imc" "$FOLDER/zipf15"; do
    if [ -f "$sensitivity_folder/sensitivity_results.json" ]; then
        echo "Visualizing sensitivity in $sensitivity_folder..."
        "$PYTHON_CMD" "scripts/visualize_sensitivity_single.py" \
            --input "$sensitivity_folder/sensitivity_results.json" \
            --output "$sensitivity_folder/sensitivity" --memory-budget 512 2>&1
    fi
done

if [ -f "${FOLDER}/sensitivity_results.json" ] && \
   [ -f "${FOLDER}/zipf05/sensitivity_results.json" ] && \
   [ -f "${FOLDER}/imc/sensitivity_results.json" ] && \
   [ -f "${FOLDER}/zipf15/sensitivity_results.json" ]; then
    echo "Visualizing sensitivity_combined..."
    "$PYTHON_CMD" "scripts/visualize_sensitivity_single.py" \
        --zipf05-input "${FOLDER}/zipf05/sensitivity_results.json" \
        --caida-input "${FOLDER}/sensitivity_results.json" \
        --imc-input "${FOLDER}/imc/sensitivity_results.json" \
        --zipf15-input "${FOLDER}/zipf15/sensitivity_results.json" \
        --memory-budget 512 --output "${FOLDER}/sensitivity_combined" 2>&1
fi

visualize_if_exists "dag"
visualize_if_exists "performance_breakdown"

# Distributed results
echo "  Looking for distributed results..."
DIST_FOUND=0
for dist_json in "${FOLDER}"/mininet*_results.json "${FOLDER}"/test_distributed*_results.json "${FOLDER}/distributed_results.json"; do
    if [ -f "$dist_json" ]; then
        dist_basename=$(basename -- "$dist_json" .json)
        dist_basename=${dist_basename%_results}
        echo "Visualizing ${dist_basename}..."
        "$PYTHON_CMD" "scripts/visualize_dag.py" -i "$dist_json" -o "${FOLDER}/${dist_basename}" 2>&1
        echo "${dist_basename} visualization complete"
        DIST_FOUND=1
    fi
done
if [ $DIST_FOUND -eq 0 ]; then
    echo "No distributed results found, skipping"
fi

echo ""
echo "Done visualizing: $FOLDER"
