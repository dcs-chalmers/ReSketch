# Reproduce experiments

# Arguments for each experiment
sensitivity_args=(
  "--app.dataset_type caida_full"
  "--app.repetitions 10"
  "--app.total_items 20000000"
  "--app.stream_size 20000000"
)

# sensitivity_args=(
#   "--app.dataset_type zipf"
#   "--app.repetitions 10"
#   "--app.total_items 20000000"
#   "--app.stream_size 20000000"
#   "--app.zipf 0.5"
#   "--app.stream_diversity 1000000"
# )

expansion_args=(
  "--app.dataset_type caida_full"
  "--app.repetitions 10"
  "--app.memory_increment_kb 8"
  "--app.initial_memory_kb 64"
  "--app.expansion_interval 100000"
  "--app.total_items 10000000"
  "--app.stream_size 20000000"
)

shrinking_args=(
  "--app.dataset_type caida_full"
  "--app.repetitions 10"
  "--app.initial_memory_kb 64"
  "--app.max_memory_kb 864"
  "--app.final_memory_kb 16"
  "--app.memory_decrement_kb 8"
  "--app.shrinking_interval 100000"
  "--app.total_items 1000000"
  "--app.stream_size 2000000"
)

merge_args=(
  "--app.dataset_type caida_full"
  "--app.repetitions 1"
  "--app.memory_budget_kb 512"
  "--app.stream_size 20000000"
  "--app.memory_ratios 1:9,3:7,5:5"
)

partition_args=(
  "--app.dataset_type caida_full"
  "--app.memory_budget_kb 512"
  "--app.repetitions 1"
  "--app.stream_size 20000000"
  "--app.split_ratios 1:9,3:7,5:5"
)

expansion_shrinking_args=(
  "--app.dataset_type caida_full"
  "--app.repetitions 10"
  "--app.m0_kb 64"
  "--app.m2_kb 16"
  "--app.memory_increment_kb 32"
  "--app.expansion_interval 800000"
  "--app.expansion_items 20000000"
  "--app.shrinking_items 6000000"
  "--app.stream_size 20000000"
)

# expansion_shrinking_args=(
#   "--app.dataset_type zipf"
#   "--app.repetitions 10"
#   "--app.m0_kb 64"
#   "--app.m2_kb 16"
#   "--app.memory_increment_kb 32"
#   "--app.expansion_interval 800000"
#   "--app.expansion_items 20000000"
#   "--app.shrinking_items 6000000"
#   "--app.stream_size 20000000"
#   "--app.zipf 1.5"
#   "--app.stream_diversity 1000000"
# )

dag_args=(
  "examples/dag/simple_dag.YAML"
)

distributed_args=(
  "examples/dag/test_distributed.yaml"
)

distributed_elastic_args=(
  "examples/dag/test_distributed_elastic.yaml"
)

distributed_cms_args=(
  "examples/dag/test_distributed_cms.yaml"
)

mininet_local_args=(
  "examples/dag/test_distributed.yaml"
  "0.05" # latency in ms
  "10000" # bandwidth in Mbps
  "local_resketch"
)

mininet_distributed_args=(
  "examples/dag/test_distributed.yaml"
  "10.0" # latency in ms
  "1000" # bandwidth in Mbps
  "distributed_resketch"
)

mininet_local_elastic_args=(
  "examples/dag/test_distributed_elastic.yaml"
  "0.05"
  "10000"
  "local_elastic"
)

mininet_distributed_elastic_args=(
  "examples/dag/test_distributed_elastic.yaml"
  "10.0"
  "1000"
  "distributed_elastic"
)

mininet_local_cms_args=(
  "examples/dag/test_distributed_cms.yaml"
  "0.05"
  "10000"
  "local_cms"
)

mininet_distributed_cms_args=(
  "examples/dag/test_distributed_cms.yaml"
  "10.0"
  "1000"
  "distributed_cms"
)

mininet_local_dcms_args=(
  "examples/dag/test_distributed_dcms.yaml"
  "0.05"
  "10000"
  "local_dcms"
)

mininet_distributed_dcms_args=(
  "examples/dag/test_distributed_dcms.yaml"
  "10.0"
  "1000"
  "distributed_dcms"
)

mininet_local_gs_args=(
  "examples/dag/test_distributed_gs.yaml"
  "0.05"
  "10000"
  "local_gs"
)

mininet_distributed_gs_args=(
  "examples/dag/test_distributed_gs.yaml"
  "10.0"
  "1000"
  "distributed_gs"
)

move_yaml_copy() {
  local yaml_file=$1
  local dest_dir=$2

  if [ -z "$yaml_file" ] || [[ "$yaml_file" != *.yaml && "$yaml_file" != *.YAML ]]; then
    return 0
  fi

  local yaml_basename=$(basename -- "$yaml_file")
  mkdir -p "$dest_dir"

  if [ -f "output/$yaml_basename" ]; then
    mv "output/$yaml_basename" "$dest_dir/$yaml_basename"
  fi
}

run_and_viz() {
    local exp_name=$1
    local viz_name=$2
    local yaml_file=""
    if [ $# -ge 3 ] && [[ "$3" == *.yaml || "$3" == *.YAML ]]; then
        yaml_file=$3
    fi
    shift 2
    local extra_args="$@"

    echo ""
    echo "Running ${exp_name}..."
    mkdir -p "$OUTPUT_DIR"
    build/release/bin/release/$exp_name $extra_args > "$OUTPUT_DIR/${exp_name}.txt" 2>&1

    # Find the most recent JSON file for this experiment
    local json_file=$(ls -t output/${viz_name}_results_*.json 2>/dev/null | head -1)

    if [ -n "$json_file" ] && [ -f "$json_file" ]; then
        mkdir -p "$OUTPUT_DIR"

        # Move to output directory with clean name
        local new_name="$OUTPUT_DIR/${viz_name}_results.json"
        if mv "$json_file" "$new_name" 2>/dev/null; then
            # Determine --plot-every flag per experiment type
            local plot_every_flag=""
            case "$viz_name" in
                expansion) plot_every_flag="--plot-every 20" ;;
                shrinking) plot_every_flag="--plot-every 4" ;;
                expansion_shrinking) plot_every_flag="--plot-every 4" ;;
            esac

            echo "Visualizing ${viz_name}..."
            if [ "$viz_name" = "sensitivity" ]; then
                "$PYTHON_CMD" scripts/visualize_sensitivity_single.py \
                    --input "$new_name" --memory-budget 512 \
                    --output "$OUTPUT_DIR/sensitivity" 2>&1
            else
                "$PYTHON_CMD" "scripts/visualize_${viz_name}.py" --input "$new_name" --output "$OUTPUT_DIR/$viz_name" $plot_every_flag 2>&1
            fi

            # Also generate the paper partition ARE-ratio plot
            if [ "$viz_name" = "partition" ]; then
                echo "Visualizing partition_quantiles_ratio..."
                "$PYTHON_CMD" "scripts/visualize_partition_quantiles_ratio.py" --input "$new_name" --output "$OUTPUT_DIR/partition_quantiles_ratio" 2>&1
            fi

            # Also generate the paper merge ARE-ratio plot
            if [ "$viz_name" = "merge" ]; then
                echo "Visualizing merge_quantiles_ratio..."
                "$PYTHON_CMD" "scripts/visualize_merge_quantiles_ratio.py" --input "$new_name" --output "$OUTPUT_DIR/merge_quantiles_ratio" --show-elastic 2>&1
            fi
        else
            echo "Warning: Failed to move JSON file for ${viz_name}"
        fi
        move_yaml_copy "$yaml_file" "$OUTPUT_DIR"
    else
        echo "Warning: No JSON output found for ${viz_name}"
        move_yaml_copy "$yaml_file" "$OUTPUT_DIR"
    fi

    echo
    echo "Finished reproducing ${viz_name} experiment"
}

run_paper_sensitivity() {
    local OUTPUT_DIR
    local sensitivity_dataset
    local dataset_args

    # CAIDA sensitivity was already measured by the full run.
    for sensitivity_dataset in zipf05 imc zipf15; do
        OUTPUT_DIR="$ROOT_OUTPUT_DIR/$sensitivity_dataset"
        dataset_args=("${sensitivity_args[@]}")
        case "$sensitivity_dataset" in
            zipf05)
                dataset_args[0]="--app.dataset_type zipf"
                dataset_args+=("--app.zipf 0.5" "--app.stream_diversity 1000000")
                ;;
            imc)
                dataset_args[0]="--app.dataset_type imc"
                ;;
            zipf15)
                dataset_args[0]="--app.dataset_type zipf"
                dataset_args+=("--app.zipf 1.5" "--app.stream_diversity 1000000")
                ;;
        esac
        echo "Running sensitivity for $sensitivity_dataset..."
        run_and_viz "sensitivity_experiment" "sensitivity" ${dataset_args[@]}
        [ -f "$OUTPUT_DIR/sensitivity_results.json" ] || return 1
    done

    echo "Visualizing sensitivity for all four datasets..."
    "$PYTHON_CMD" scripts/visualize_sensitivity_single.py \
        --zipf05-input "$ROOT_OUTPUT_DIR/zipf05/sensitivity_results.json" \
        --caida-input "$ROOT_OUTPUT_DIR/sensitivity_results.json" \
        --imc-input "$ROOT_OUTPUT_DIR/imc/sensitivity_results.json" \
        --zipf15-input "$ROOT_OUTPUT_DIR/zipf15/sensitivity_results.json" \
        --memory-budget 512 --output "$ROOT_OUTPUT_DIR/sensitivity_combined"
}

run_distributed() {
    local yaml_file=$1
    local exp_name=$(basename -- "$yaml_file" .yaml)
    
    echo ""
    echo "Running distributed experiment: $exp_name..."
    mkdir -p "$OUTPUT_DIR"
    
    # Kill any existing workers from previous runs
    echo "Cleaning up old worker processes..."
    pkill -9 distributed_worker 2>/dev/null || true
    sleep 1
    
    # Start workers
    echo "Starting workers..."
    build/release/bin/release/distributed_worker 127.0.0.1 5001 > "$OUTPUT_DIR/${exp_name}_worker1.txt" 2>&1 &
    WORKER1_PID=$!
    build/release/bin/release/distributed_worker 127.0.0.1 5002 > "$OUTPUT_DIR/${exp_name}_worker2.txt" 2>&1 &
    WORKER2_PID=$!
    
    # Wait for workers to start and bind to ports
    echo "Waiting for workers to initialize..."
    sleep 5
    
    # Verify workers are running
    if ! kill -0 $WORKER1_PID 2>/dev/null; then
        echo "Error: Worker 1 failed to start. Check log: $OUTPUT_DIR/${exp_name}_worker1.txt"
        cat "$OUTPUT_DIR/${exp_name}_worker1.txt"
        kill $WORKER2_PID 2>/dev/null
        exit 1
    fi
    if ! kill -0 $WORKER2_PID 2>/dev/null; then
        echo "Error: Worker 2 failed to start. Check log: $OUTPUT_DIR/${exp_name}_worker2.txt"
        cat "$OUTPUT_DIR/${exp_name}_worker2.txt"
        kill $WORKER1_PID 2>/dev/null
        exit 1
    fi
    
    # Run coordinator
    echo "Running coordinator..."
    build/release/bin/release/distributed_coordinator "$yaml_file" > "$OUTPUT_DIR/${exp_name}_coordinator.txt" 2>&1
    COORD_EXIT=$?
    
    # Cleanup workers
    kill $WORKER1_PID 2>/dev/null
    kill $WORKER2_PID 2>/dev/null
    wait $WORKER1_PID 2>/dev/null
    wait $WORKER2_PID 2>/dev/null
    
    # Move results (check for both success and error JSON files)
    if [ -f "output/distributed_results.json" ]; then
        mv "output/distributed_results.json" "$OUTPUT_DIR/${exp_name}_results.json"
        echo "Visualizing ${exp_name}..."
        "$PYTHON_CMD" "scripts/visualize_dag.py" -i "$OUTPUT_DIR/${exp_name}_results.json" -o "$OUTPUT_DIR/${exp_name}" 2>&1
        
        move_yaml_copy "$yaml_file" "$OUTPUT_DIR"
    elif ls output/distributed_results_error_*.json 1>/dev/null 2>&1; then
        local err_json=$(ls -t output/distributed_results_error_*.json 2>/dev/null | head -1)
        mv "$err_json" "$OUTPUT_DIR/${exp_name}_results.json"
        echo "Visualizing ${exp_name} (with errors)..."
        "$PYTHON_CMD" "scripts/visualize_dag.py" -i "$OUTPUT_DIR/${exp_name}_results.json" -o "$OUTPUT_DIR/${exp_name}" 2>&1

        move_yaml_copy "$yaml_file" "$OUTPUT_DIR"
    else
        echo "Warning: No JSON output found for ${exp_name}"
        move_yaml_copy "$yaml_file" "$OUTPUT_DIR"
    fi
    
    echo
    echo "Finished distributed experiment: $exp_name (exit code: $COORD_EXIT)"
}

run_mininet_distributed() {
    local yaml_file=$1
    local latency_ms=$2
    local bandwidth_mbps=$3
    local profile_name=$4
    local background_load=${5:-0}
    if [ "$background_load" != "0" ]; then
        profile_name="${profile_name}_contention"
    fi
    local exp_name="mininet_${profile_name}"
    local exp_output_dir="$OUTPUT_DIR/$exp_name"
    local mininet_log="$OUTPUT_DIR/${exp_name}.txt"

    echo ""
    echo "Running Mininet distributed experiment: $profile_name (latency=${latency_ms}ms, bandwidth=${bandwidth_mbps}Mbps, background load=${background_load})..."
    mkdir -p "$exp_output_dir"

    local python_cmd="${PYTHON:-python3}"
    if ! command -v "$python_cmd" >/dev/null 2>&1; then
      python_cmd="python"
    fi

    if ! "$python_cmd" -c 'import mininet' >/dev/null 2>&1; then
        echo "Error: Python Mininet bindings were not found. Install Mininet or use the Docker target."
        return 1
    fi

    local runner=("$python_cmd" "scripts/mininet_topology.py")
    if [ "${EUID:-$(id -u)}" -ne 0 ]; then
        sudo -n true 2>/dev/null
        local sudo_status=$?
        if [ $sudo_status -ne 0 ]; then
            echo "Error: host Mininet requires root. Use 'bash scripts/reproduce.sh mininet_docker' to run it through Docker without host sudo."
            return 1
        fi
        runner=(sudo "$python_cmd" "scripts/mininet_topology.py")
    fi

    "${runner[@]}" "$yaml_file" "$latency_ms" "$bandwidth_mbps" \
        --background-load "$background_load" --output-dir "$exp_output_dir" > "$mininet_log" 2>&1
    local mininet_exit=$?

    if [ -f "$exp_output_dir/distributed_results.json" ]; then
        mv "$exp_output_dir/distributed_results.json" "$OUTPUT_DIR/${exp_name}_results.json"
        echo "Visualizing ${exp_name}..."
        "$python_cmd" "scripts/visualize_dag.py" -i "$OUTPUT_DIR/${exp_name}_results.json" -o "$OUTPUT_DIR/${exp_name}" 2>&1
    else
        echo "Warning: No JSON output found for ${exp_name}. Check log: $mininet_log"
    fi

    echo
    echo "Finished Mininet distributed experiment: $profile_name (exit code: $mininet_exit)"
    return $mininet_exit
}

run_mininet_local_all() {
    run_mininet_distributed ${mininet_local_args[@]}
    run_mininet_distributed ${mininet_local_elastic_args[@]}
    run_mininet_distributed ${mininet_local_cms_args[@]}
    run_mininet_distributed ${mininet_local_dcms_args[@]}
    run_mininet_distributed ${mininet_local_gs_args[@]}
}

run_mininet_distributed_all() {
    run_mininet_distributed ${mininet_distributed_args[@]}
    run_mininet_distributed ${mininet_distributed_elastic_args[@]}
    run_mininet_distributed ${mininet_distributed_cms_args[@]}
    run_mininet_distributed ${mininet_distributed_dcms_args[@]}
    run_mininet_distributed ${mininet_distributed_gs_args[@]}
}

run_mininet_contention_all() {
    run_mininet_distributed ${mininet_distributed_args[@]} 0.8
    run_mininet_distributed ${mininet_distributed_elastic_args[@]} 0.8
    run_mininet_distributed ${mininet_distributed_cms_args[@]} 0.8
    run_mininet_distributed ${mininet_distributed_dcms_args[@]} 0.8
    run_mininet_distributed ${mininet_distributed_gs_args[@]} 0.8
}

run_mininet_all() {
    run_mininet_local_all
    run_mininet_distributed_all
}

run_mininet_docker() {
    local docker_exp=$1
    local image_name="resketch-mininet:latest"
    local docker_platform="${DOCKER_PLATFORM:-linux/amd64}"

    if ! command -v docker >/dev/null 2>&1; then
      echo "Error: Docker was not found."
      return 1
    fi

    echo ""
    echo "Building Docker image for Mininet reproduction..."
    docker build --platform "$docker_platform" -f docker/mininet/Dockerfile -t "$image_name" .
    local build_exit=$?
    if [ $build_exit -ne 0 ]; then
      return $build_exit
    fi

    echo "Running Mininet reproduction in Docker: $docker_exp"
    docker run --rm --privileged --platform "$docker_platform" \
      -v "$PWD:/workspace" \
      -w /workspace \
      -e RESKETCH_BIN_DIR=/tmp/resketch-build/release/bin/release \
      -e REPRODUCE_OUTPUT_DIR="$OUTPUT_DIR" \
      "$image_name" \
      bash -lc "cmake -S /workspace -B /tmp/resketch-build/release -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/resketch-build/release --target distributed_coordinator distributed_worker -j\$(nproc) && bash scripts/reproduce.sh $docker_exp"
}

DEFAULT_DAG_FILE="examples/dag/simple_dag.YAML"

help() {
  echo "Reproduce ReSketch evaluation benchmarks."
  echo
  echo "CAIDA runs all non-Mininet experiments by default. IMC runs only the combined"
  echo "expansion/shrinking experiment by default. Multiple experiments can be specified."
  echo "The full CAIDA run also measures sensitivity on Zipf 0.5, IMC, and Zipf 1.5."
  echo
  echo "Syntax: $0 [--dataset caida|imc|both] [<experiment> ...]"
  echo "The default dataset is caida. With both, IMC results go in imc/ and the"
  echo "combined expansion/shrinking figure is generated after both datasets finish."
  echo "Experiments:"
  echo -e "\tsensitivity: Sensitivity Analysis"
  echo -e "\tsensitivity_all: Sensitivity on CAIDA, Zipf 0.5, IMC, and Zipf 1.5"
  echo -e "\tperformance_breakdown: Update and query breakdown, including KLL compaction"
  echo -e "\texpand: Expansion performance"
  echo -e "\tshrink: Shrinking performance"
  echo -e "\tmerge: Merging accuracy"
  echo -e "\tpartition: Partitioning accuracy"
  echo -e "\texpand_shrink: Combined expansion and shrinking"
  echo -e "\tdag: Run execution DAG"
  echo -e "\tdistributed: Run distributed DAG (ReSketch)"
  echo -e "\tdistributed_elastic: Run distributed DAG (ElasticSketch)"
  echo -e "\tdistributed_cms: Run distributed DAG (CMSCompressible)"
  echo -e "\tmininet_all: Run all sketches under local and distributed Mininet latency"
  echo -e "\tmininet_local_all: Run all sketches under local Mininet latency"
  echo -e "\tmininet_distributed_all: Run all sketches under distributed Mininet latency"
  echo -e "\tmininet_contention_all: Run distributed Mininet experiments with background UDP traffic"
  echo -e "\tmininet_local_resketch: Run ReSketch under local Mininet latency"
  echo -e "\tmininet_local_elastic: Run ElasticSketch under local Mininet latency"
  echo -e "\tmininet_local_cms: Run CMS under local Mininet latency"
  echo -e "\tmininet_distributed_resketch: Run ReSketch under distributed Mininet latency"
  echo -e "\tmininet_distributed_elastic: Run ElasticSketch under distributed Mininet latency"
  echo -e "\tmininet_distributed_cms: Run CMS under distributed Mininet latency"
  echo -e "\tmininet_docker_all: Run all sketches under local and distributed Mininet latency inside Docker"
  echo -e "\tmininet_docker_local_all: Run all sketches under local Mininet latency inside Docker"
  echo -e "\tmininet_docker_distributed_all: Run all sketches under distributed Mininet latency inside Docker"
  echo -e "\tmininet_docker_contention_all: Run distributed Mininet experiments with background UDP traffic inside Docker"
  echo -e "\tmininet_docker_local_resketch: Run ReSketch under local Mininet latency inside Docker"
  echo -e "\tmininet_docker_local_elastic: Run ElasticSketch under local Mininet latency inside Docker"
  echo -e "\tmininet_docker_local_cms: Run CMS under local Mininet latency inside Docker"
  echo -e "\tmininet_docker_distributed_resketch: Run ReSketch under distributed Mininet latency inside Docker"
  echo -e "\tmininet_docker_distributed_elastic: Run ElasticSketch under distributed Mininet latency inside Docker"
  echo -e "\tmininet_docker_distributed_cms: Run CMS under distributed Mininet latency inside Docker"
}

dataset_selection="caida"
experiments=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dataset)
      if [ $# -lt 2 ]; then
        echo "Error: --dataset requires caida, imc, or both."
        exit 1
      fi
      dataset_selection="$2"
      shift 2
      ;;
    -h|--help)
      help
      exit 0
      ;;
    *)
      experiments+=("$1")
      shift
      ;;
  esac
done

case "$dataset_selection" in
  caida|imc) datasets=("$dataset_selection") ;;
  both) datasets=("caida" "imc") ;;
  *)
    echo "Error: Unknown dataset: $dataset_selection"
    exit 1
    ;;
esac

if [ ${#experiments[@]} -eq 0 ]; then
  experiments=("all")
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
exp_label=$(IFS=_; echo "${experiments[*]}")
OUTPUT_DIR="${REPRODUCE_OUTPUT_DIR:-output/reproduce_${exp_label}_${dataset_selection}_${TIMESTAMP}}"
ROOT_OUTPUT_DIR="$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "Running reproduction experiments -> $OUTPUT_DIR"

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

run_experiment() {
  local exp="$1"
  case "$exp" in
    all)
      run_and_viz "sensitivity_experiment" "sensitivity" ${sensitivity_args[@]} &
      run_and_viz "expansion_experiment" "expansion" ${expansion_args[@]} &
      run_and_viz "shrinking_experiment" "shrinking" ${shrinking_args[@]} &
      run_and_viz "expansion_shrinking_experiment" "expansion_shrinking" ${expansion_shrinking_args[@]} &
      run_and_viz "merge_experiment" "merge" ${merge_args[@]} &
      run_and_viz "partition_experiment" "partition" ${partition_args[@]} &
      run_and_viz "dag_experiment" "dag" ${dag_args[@]} &
      ( run_distributed ${distributed_args[0]}; \
        run_distributed ${distributed_elastic_args[0]}; \
        run_distributed ${distributed_cms_args[0]} ) &
      ;;
    performance_breakdown)
      run_and_viz "performance_breakdown_experiment" "performance_breakdown" \
        --app.dataset_type "$dataset_type" --app.total_items 20000000 --app.stream_size 20000000 \
        --app.repetitions 10 --app.memory_budget_kb 512 --resketch.depth 4 --resketch.kll_k 50
      ;;
    sensitivity)
      run_and_viz "sensitivity_experiment" "sensitivity" ${sensitivity_args[@]} &
      ;;
    sensitivity_all)
      if [ "$dataset" = "${datasets[0]}" ]; then
        local OUTPUT_DIR="$ROOT_OUTPUT_DIR"
        local sensitivity_args=("${sensitivity_args[@]}")
        sensitivity_args[0]="--app.dataset_type caida_full"
        run_and_viz "sensitivity_experiment" "sensitivity" ${sensitivity_args[@]}
        run_paper_sensitivity
      fi
      ;;
    expand)
      run_and_viz "expansion_experiment" "expansion" ${expansion_args[@]} &
      ;;
    shrink)
      run_and_viz "shrinking_experiment" "shrinking" ${shrinking_args[@]} &
      ;;
    merge)
      run_and_viz "merge_experiment" "merge" ${merge_args[@]} &
      ;;
    partition)
      run_and_viz "partition_experiment" "partition" ${partition_args[@]} &
      ;;
    expand_shrink)
      run_and_viz "expansion_shrinking_experiment" "expansion_shrinking" ${expansion_shrinking_args[@]} &
      ;;
    dag)
      run_and_viz "dag_experiment" "dag" ${dag_args[@]} &
      ;;
    distributed)
      run_distributed ${distributed_args[0]} &
      ;;
    distributed_elastic)
      run_distributed ${distributed_elastic_args[0]} &
      ;;
    distributed_cms)
      run_distributed ${distributed_cms_args[0]} &
      ;;
    mininet_all|mininet_compare)
      run_mininet_all &
      ;;
    mininet_local_all)
      run_mininet_local_all &
      ;;
    mininet_distributed_all)
      run_mininet_distributed_all &
      ;;
    mininet_contention_all)
      wait
      run_mininet_contention_all
      ;;
    mininet_local_resketch|mininet_local)
      run_mininet_distributed ${mininet_local_args[@]} &
      ;;
    mininet_local_elastic)
      run_mininet_distributed ${mininet_local_elastic_args[@]} &
      ;;
    mininet_local_cms)
      run_mininet_distributed ${mininet_local_cms_args[@]} &
      ;;
    mininet_distributed_resketch|mininet_distributed)
      run_mininet_distributed ${mininet_distributed_args[@]} &
      ;;
    mininet_distributed_elastic)
      run_mininet_distributed ${mininet_distributed_elastic_args[@]} &
      ;;
    mininet_distributed_cms)
      run_mininet_distributed ${mininet_distributed_cms_args[@]} &
      ;;
    mininet|mininet_resketch)
      ( run_mininet_distributed ${mininet_local_args[@]}; \
        run_mininet_distributed ${mininet_distributed_args[@]} ) &
      ;;
    mininet_docker_all|mininet_compare_docker)
      wait
      run_mininet_docker "mininet_all"
      ;;
    mininet_docker_local_all)
      run_mininet_docker "mininet_local_all" &
      ;;
    mininet_docker_distributed_all)
      run_mininet_docker "mininet_distributed_all" &
      ;;
    mininet_docker_contention_all)
      wait
      run_mininet_docker "mininet_contention_all"
      ;;
    mininet_docker_local_resketch|mininet_local_docker)
      run_mininet_docker "mininet_local_resketch" &
      ;;
    mininet_docker_local_elastic|mininet_local_elastic_docker)
      run_mininet_docker "mininet_local_elastic" &
      ;;
    mininet_docker_local_cms|mininet_local_cms_docker)
      run_mininet_docker "mininet_local_cms" &
      ;;
    mininet_docker_distributed_resketch|mininet_distributed_docker)
      run_mininet_docker "mininet_distributed_resketch" &
      ;;
    mininet_docker_distributed_elastic|mininet_distributed_elastic_docker)
      run_mininet_docker "mininet_distributed_elastic" &
      ;;
    mininet_docker_distributed_cms|mininet_distributed_cms_docker)
      run_mininet_docker "mininet_distributed_cms" &
      ;;
    *)
      echo "Invalid experiment: ${exp}"
      help
      exit 1
      ;;
  esac
}

exit_code=0
for dataset in "${datasets[@]}"; do
  (
    dataset_type="caida_full"
    dataset_experiments=("${experiments[@]}")
    if [ "$dataset" = "imc" ]; then
      dataset_type="imc"
      if [ "$dataset_selection" = "both" ]; then
        OUTPUT_DIR="$ROOT_OUTPUT_DIR/imc"
      fi
      for exp in "${experiments[@]}"; do
        if [ "$exp" = "all" ]; then
          dataset_experiments=("expand_shrink")
          break
        fi
      done
    fi

    sensitivity_args[0]="--app.dataset_type $dataset_type"
    expansion_args[0]="--app.dataset_type $dataset_type"
    shrinking_args[0]="--app.dataset_type $dataset_type"
    expansion_shrinking_args[0]="--app.dataset_type $dataset_type"
    merge_args[0]="--app.dataset_type $dataset_type"
    partition_args[0]="--app.dataset_type $dataset_type"

    echo "Running dataset: $dataset -> $OUTPUT_DIR"
    dataset_exit_code=0
    for exp in "${dataset_experiments[@]}"; do
      if [ "$dataset" = "imc" ]; then
        case "$exp" in
          dag|distributed*|mininet*)
            echo "Skipping $exp for IMC: the PoC uses CAIDA."
            continue
            ;;
        esac
      fi
      run_experiment "$exp" || dataset_exit_code=1
    done
    wait || dataset_exit_code=1
    exit "$dataset_exit_code"
  ) || exit_code=1
done

if [ "$dataset_selection" = "both" ] && \
   [ -f "$ROOT_OUTPUT_DIR/expansion_shrinking_results.json" ] && \
   [ -f "$ROOT_OUTPUT_DIR/imc/expansion_shrinking_results.json" ]; then
  echo "Visualizing expansion/shrinking for CAIDA and IMC..."
  "$PYTHON_CMD" scripts/visualize_expansion_shrinking_combined.py \
    --input "$ROOT_OUTPUT_DIR/expansion_shrinking_results.json" \
    --input2 "$ROOT_OUTPUT_DIR/imc/expansion_shrinking_results.json" \
    --output "$ROOT_OUTPUT_DIR/expansion_shrinking_combined" || exit_code=1
fi

if [ "$dataset_selection" != "imc" ]; then
  for exp in "${experiments[@]}"; do
    if [ "$exp" = "all" ]; then
      run_paper_sensitivity || exit_code=1
      break
    fi
  done
fi

exit "$exit_code"
