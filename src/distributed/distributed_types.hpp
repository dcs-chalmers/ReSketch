#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace distributed
{

// Dataset configuration
struct DatasetConfig
{
    std::string name;
    std::string dataset_type;    // "caida", "caida_full", "imc", "zipf"
    std::string caida_path;      // Path for CAIDA datasets
    std::string imc_path;        // Path for IMC dataset
    uint64_t stream_size = 0;    // Total stream size
    uint64_t stream_diversity = 0;   // Diversity for zipf
    double zipf_param = 0.0;         // Zipf parameter
};

// Reference to a dataset
struct DatasetReference
{
    std::string dataset_name;
    uint64_t num_items;
    uint64_t start_offset;
};

// Sketch node in DAG
struct SketchNode
{
    std::string name;
    std::string operation;     // "create", "ingest" (implicit), "expand", "shrink", "merge", "split"
    std::string sketch_type;   // "resketch", "elastic", "cms"
    std::string node;          // Worker node name
    uint32_t memory_budget_kb;
    std::vector<std::string> sources;
    std::vector<DatasetReference> datasets;
    std::string target_sketch;   // For "ingest" operations: which sketch to ingest into
};

// Sketch configuration parameters
struct SketchConfig
{
    // ReSketch parameters
    uint32_t resketch_depth = 4;
    uint32_t resketch_kll_k = 10;

    // CMS/CMSCompressible parameters
    uint32_t cms_depth = 4;
    float cms_epsilon = 0.01f;
    float cms_delta = 0.01f;

    // DCMS parameters
    uint32_t dcms_depth = 4;
    bool dcms_same_seed = false;

    // GeometricSketch parameters
    uint32_t gs_depth = 4;
    uint32_t gs_branching_factor = 2;

    // ElasticSketch parameters
    float elastic_heavy_ratio = 0.25f;
};

// Metrics struct
struct OperationMetrics
{
    std::string sketch_name;   // For results reporting
    std::string operation;     // "create", "ingest", "expand", etc.
    uint64_t memory_bytes = 0;
    double throughput_mops = 0.0;
    double query_throughput_mops = 0.0;
    uint64_t items_processed = 0;
    double are = 0.0;
    double aae = 0.0;
    double are_variance = 0.0;
    double aae_variance = 0.0;
    uint32_t sketch_width = 0;
    double network_latency_s = 0.0;
    double operation_latency_s = 0.0;
    double metrics_latency_s = 0.0;
};

// Backward-compatible
using Checkpoint = OperationMetrics;
using StructuralOpResult = OperationMetrics;

}   // namespace distributed
