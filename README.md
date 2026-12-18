# ReSketch: A Mergeable, Partitionable, and Resizable Sketch

This is the artifact (source code and experimental results) for the SIGMOD 2027 paper "ReSketch: A Mergeable, Partitionable, and Resizable Sketch" by Vinh Quang Ngo, Martin Hilgendorf, and Marina Papatriantafilou (Proceedings of the ACM on Management of Data, Vol. 5, No. 1, Article 51, DOI [10.1145/3875403](https://doi.org/10.1145/3875403)).

- **Manuscript:** https://doi.org/10.1145/3875403
- **Extended version:** https://doi.org/10.5281/zenodo.25383161
- **Source code and experimental results (on Zenodo):** https://doi.org/10.5281/zenodo.25378541

## Abstract

Tracking item frequencies is fundamental in data-intensive systems. Sketches offer fast, sublinear-memory solutions with provable accuracy. However, as recent work noted, a conventional sketch fixes its dimensions, and thus its accuracy, at construction, limiting its ability to adapt to variable possibilities and constraints during execution. In distributed, parallel, or rolling time-window situations, this is further compounded by the need to make resources and operations efficient and to scale elastically. Existing designs address these demands only partially and in isolation.

We formalize three properties that address these challenges: *resizability*, *enhanced mergeability* (merging differently-sized sketches with controllable accuracy), and *partitionability* (splitting accumulated state across workers); we also propose ReSketch, a novel matrix-based frequency estimation sketch design that achieves all three, enabled by a key observation identifying a common challenge, and an idea combining consistent hashing, per-bucket quantile sketching, and partition-aware hashing. We provide an analysis methodology that can be of general interest, bounding the runtime error across sequences of resize, merge, and partition operations. Besides, we present an empirical study of the properties and trade-offs of ReSketch, in comparison with baselines where possible, demonstrating its new functionality and its strong benefits in accuracy, while maintaining competitive and stable timeliness. As ReSketch mechanisms are orthogonal to other matrix-based sketches, we expect them to enable new use cases in modern, dynamic systems.

## Key Implementation

The core implementation is in [`src/frequency_summary/resketchv2.hpp`](src/frequency_summary/resketchv2.hpp), which provides:
- **Resizability**: `expand()` and `shrink()` operations.
- **Enhanced Mergeability**: `merge()` operation.
- **Partitionability**: `split()` operation.

## Quick Start

### Clone and Setup
```bash
git clone <REPO_URL>
cd ReSketch
./scripts/setup_submodules.sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Datasets

Experiments support different dataset types, selectable via `--app.dataset_type`.

Download and preprocess the real traces before running experiments that use them:
```bash
./scripts/setup_caida_data.sh <caida_username>   # CAIDA
./scripts/setup_imc_data.sh                       # IMC
```

### Build
```bash
cmake --preset=release
cmake --build build/release -j$(nproc)
```

### Run Single Experiment

All binaries accept `-h` for help and support overriding parameters via `--app.<param> <value>`.

```bash
# Example: Run expansion experiment
./build/release/bin/release/expansion_experiment -h 
./build/release/bin/release/expansion_experiment

# Example: Run shrinking experiment
./build/release/bin/release/shrinking_experiment -h 
./build/release/bin/release/shrinking_experiment

# Example: Run expansion then shrinking experiment
./build/release/bin/release/expansion_shrinking_experiment  -h 
./build/release/bin/release/expansion_shrinking_experiment 

# Example: Run merge experiment
./build/release/bin/release/merge_experiment -h
./build/release/bin/release/merge_experiment

# Example: Run partition experiment
./build/release/bin/release/partition_experiment -h
./build/release/bin/release/partition_experiment

# Example: Run DAG experiment
./build/release/bin/release/dag_experiment -h
./build/release/bin/release/dag_experiment examples/dag/simple_dag.YAML
```

### Distributed Experiments

Distributed runs use a coordinator/worker architecture driven by YAML configs in `examples/dag/`:

```bash
# Start two workers (background)
./build/release/bin/release/distributed_worker 127.0.0.1 5001 &
./build/release/bin/release/distributed_worker 127.0.0.1 5002 &

# Run the coordinator with a distributed DAG config
./build/release/bin/release/distributed_coordinator examples/dag/test_distributed.yaml
./build/release/bin/release/distributed_coordinator examples/dag/test_distributed_elastic.yaml
./build/release/bin/release/distributed_coordinator examples/dag/test_distributed_cms.yaml
./build/release/bin/release/distributed_coordinator examples/dag/test_distributed_dcms.yaml
./build/release/bin/release/distributed_coordinator examples/dag/test_distributed_gs.yaml
```

The distributed DAG can be emulated under controlled latency/bandwidth using [Mininet](https://github.com/mininet/mininet). The topology (`scripts/mininet_topology.py`) creates point-to-point links between a coordinator and two workers.

```bash
sudo apt-get install mininet python3-matplotlib python3-numpy python3-scipy
cmake --preset=release && cmake --build build/release -j$(nproc) --target distributed_coordinator distributed_worker

sudo python3 scripts/mininet_topology.py examples/dag/test_distributed.yaml 0.05 10000 local_resketch
sudo python3 scripts/mininet_topology.py examples/dag/test_distributed.yaml 10.0 1000 distributed_resketch
```

### Visualize Single Experiment
```bash
# Visualize expansion results
python3 scripts/visualize_expansion.py --input output/expansion_results_*.json --output expansion.png

# Visualize shrinking results
python3 scripts/visualize_shrinking.py --input output/shrinking_results_*.json --output shrinking.png

# Visualize expansion_shrinking results
python3 scripts/visualize_expansion_shrinking.py --input output/expansion_shrinking_results_*.json --output expansion_shrinking.png

# Plot CAIDA and IMC expansion/shrinking together (use the actual result paths)
python3 scripts/visualize_expansion_shrinking_combined.py \
    --input output/caida_results.json --input2 output/imc_results.json \
    --output expansion_shrinking_combined

# Visualize merge results
python3 scripts/visualize_merge.py --input output/merge_results_*.json --output merge.png
python3 scripts/visualize_merge_quantiles.py --input output/merge_results_*.json --output merge_quantiles
python3 scripts/visualize_merge_quantiles_ratio.py --input output/merge_results_*.json --output merge_quantiles_ratio --show-elastic

# Visualize partition results
python3 scripts/visualize_partition.py --input output/partition_results_*.json --output partition.png
python3 scripts/visualize_partition_quantiles.py --input output/partition_results_*.json --output partition_quantiles
python3 scripts/visualize_partition_quantiles_ratio.py --input output/partition_results_*.json --output partition_quantiles_ratio --y-min 0.8 --y-max 1.1

# Visualize sensitivity results
python3 scripts/visualize_sensitivity.py --input output/sensitivity_results_*.json --output sensitivity
python3 scripts/visualize_sensitivity_single.py --input output/sensitivity_results_*.json --output sensitivity_single --memory-budget 512

# Visualize DAG result
python3 scripts/visualize_dag.py -i output/distributed_results_*.json -o dag

# Visualize all figures in a result folder
bash scripts/visualize_folder.sh path/to/result_folder
```

### Reproduce experimental results from the paper
```bash
./scripts/reproduce.sh [--dataset caida|imc|both] [<experiment> ...]
./scripts/reproduce.sh --dataset both all mininet_docker_all mininet_docker_contention_all performance_breakdown

# Generate camera-ready (acmsmall) paper figures (defaults to bundled results/raw)
bash scripts/visualize_camera_ready.sh [path/to/result_folder] [out_dir]

# IMC expansion/shrinking only
./scripts/reproduce.sh --dataset imc

# Expansion/shrinking for both datasets
./scripts/reproduce.sh --dataset both expand_shrink

# Sensitivity for all four datasets
./scripts/reproduce.sh sensitivity_all

# Contention without Docker (Linux with Mininet, iperf3, and root/sudo)
./scripts/reproduce.sh mininet_contention_all
```
Runs all experiments with the paper settings, saving results to `output/reproduce_<experiments>_<dataset>_<timestamp>/`.

## Requirements

- CMake 3.10+
- C++20 compiler
- Python 3.x (for visualization)
- Required Python packages: `matplotlib`, `numpy`, `scipy`
- `tshark` (Wireshark CLI)
- [Mininet](https://github.com/mininet/mininet)
- `iperf3` (for background traffic)
- [Docker](https://www.docker.com/)

## Acknowledgements

This repository includes modified KLL sketch headers in [`3rd/kll/`](3rd/kll/) adapted from [Apache DataSketches C++](https://github.com/apache/datasketches-cpp), licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
