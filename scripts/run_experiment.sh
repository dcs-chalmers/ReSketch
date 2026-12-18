run_and_viz() {
    local exp_name=$1
    local viz_name=$2
    shift 2
    local extra_args="$@"
    
    echo ""
    echo "Running ${exp_name} (${OUTPUT_DIR})..."
    mkdir -p "$OUTPUT_DIR"
    build/release/bin/release/$exp_name $extra_args > "$OUTPUT_DIR/${exp_name}.txt" 2>&1
    
    # Find the most recent JSON file for this experiment
    local json_file=$(ls -t output/${viz_name}_results_*.json 2>/dev/null | head -1)
    
    if [ -n "$json_file" ] && [ -f "$json_file" ]; then
        mkdir -p "$OUTPUT_DIR"

        # Move to output directory with clean name
        local new_name="$OUTPUT_DIR/${viz_name}_results.json"
        if mv "$json_file" "$new_name" 2>/dev/null; then
            echo "Visualizing ${viz_name}..."
            "$PYTHON_CMD" "scripts/visualize_${viz_name}.py" --input "$new_name" --output "$OUTPUT_DIR/$viz_name" 2>&1
        else
            echo "Warning: Failed to move JSON file for ${viz_name}"
        fi
    else
        echo "Warning: No JSON output found for ${viz_name}"
    fi

    echo
    echo "Finished ${exp_name}"
}

DEFAULT_DAG_FILE="examples/dag/simple_dag.YAML"

help() {
  echo "Run ReSketch experiments with default settings."
  echo
  echo "Syntax: $0 <experiment> [<dag_path>]"
  echo "Experiments:"
  echo -e "\tsensitivity: Sensitivity Analysis"
  echo -e "\tperformance_breakdown: Update and query breakdown, including KLL compaction"
  echo -e "\texpand: Expansion performance"
  echo -e "\tshrink: Shrinking performance"
  echo -e "\tmerge: Merging accuracy"
  echo -e "\tpartition: Partitioning accuracy"
  echo -e "\texpand_shrink: Combined expansion and shrinking"
  echo -e "\tdag: Run execution DAG (default: ${DEFAULT_DAG_FILE}, or pass a path as next argument)"
  echo -e "\tall: Run all above experiments"
}

# If no arguments are passed, show help
if [ $# -eq 0 ]; then
  help
  exit 1
fi

# First argument is the experiment name
exp="$1"

# Second argment is the dag file path, or the default if not present
dag_file="${2:-$DEFAULT_DAG_FILE}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="output/run_${exp}_${TIMESTAMP}"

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

case "$exp" in
  all)
    run_and_viz "sensitivity_experiment" "sensitivity" &
    run_and_viz "expansion_experiment" "expansion" &
    run_and_viz "shrinking_experiment" "shrinking" &
    run_and_viz "expansion_shrinking_experiment" "expansion_shrinking" &
    run_and_viz "merge_experiment" "merge" &
    run_and_viz "partition_experiment" "partition" &
    run_and_viz "dag_experiment" "dag" $dag_file &
    ;;
  performance_breakdown)
    run_and_viz "performance_breakdown_experiment" "performance_breakdown"
    ;;
  sensitivity)
    run_and_viz "sensitivity_experiment" "sensitivity" &
    ;;
  expand)
    run_and_viz "expansion_experiment" "expansion" &
    ;;
  shrink)
    run_and_viz "shrinking_experiment" "shrinking" &
    ;;
  merge)
    run_and_viz "merge_experiment" "merge" &
    ;;
  partition)
    run_and_viz "partition_experiment" "partition" &
    ;;
  expand_shrink)
    run_and_viz "expansion_shrinking_experiment" "expansion_shrinking" &
    ;;
  dag)
    run_and_viz "dag_experiment" "dag" $dag_file &
    ;;
  *)
    echo "Invalid experiment ${exp}"
    help
    ;;
esac

wait
