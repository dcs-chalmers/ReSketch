#pragma once

#include "frequency_summary/frequency_summary_config.hpp"

#include "frequency_summary/cms_compressible.hpp"
#include "frequency_summary/dynamic_sketch_wrapper.hpp"
#include "frequency_summary/frequency_summary.hpp"
#include "frequency_summary/geometric_sketch_wrapper.hpp"
#include "frequency_summary/resketchv2.hpp"

#include <json/json.hpp>
#include <yaml-cpp/yaml.h>

#include "distributed_types.hpp"
#include "message.hpp"
#include "tcp_socket.hpp"
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace distributed
{

struct NodeConfig
{
    std::string ip;
    uint16_t port;
    std::string role;   // "coordinator" or "worker"
};

struct DistributedConfig
{
    std::string coordinator_ip;
    uint16_t coordinator_port;
    std::map<std::string, NodeConfig> nodes;
    double latency_ms;
    double bandwidth_gbps;
    double loss_percent;
};

class Coordinator
{
public:
    Coordinator(const std::string &yaml_file)
    {
        m_original_yaml_file = yaml_file;
        load_config(yaml_file);
        std::cout << "[Coordinator] Original YAML file path: " << yaml_file << std::endl;
        std::cout << "[Coordinator] Loaded config from " << yaml_file << std::endl;
    }

    void run()
    {
        std::cout << "[Coordinator] Starting distributed DAG execution" << std::endl;
        std::cout << "[Coordinator] Coordinator: " << m_config.coordinator_ip << ":" << m_config.coordinator_port << std::endl;

        // Determine base seeds: use YAML values when provided (reproducible), otherwise random.
        uint32_t base_master_seed, base_partition_seed;
        if (m_seed_from_config)
        {
            base_master_seed = m_config_master_seed;
            base_partition_seed = m_config_partition_seed;
            std::cout << "[Coordinator] Using config seeds master_seed=" << base_master_seed << " partition_seed=" << base_partition_seed << std::endl;
        }
        else
        {
            std::random_device rd;
            base_master_seed = rd();
            base_partition_seed = rd();
            std::cout << "[Coordinator] Generated random master_seed=" << base_master_seed << " partition_seed=" << base_partition_seed << std::endl;
        }

        // Print warnings for no-op operations
        warn_operations();

        // Connect to all workers
        connect_to_workers();

        // Execute the DAG once per repetition. Each repetition re-seeds (base + rep) like the
        // single-node runner, so accuracy can be averaged with across-rep variance.
        try
        {
            for (uint32_t rep = 0; rep < m_repetitions; ++rep)
            {
                m_master_seed = base_master_seed + rep;
                m_partition_seed = base_partition_seed + rep;

                std::cout << "\n[Coordinator] ===== Repetition " << (rep + 1) << "/" << m_repetitions << " (master_seed=" << m_master_seed << ") =====" << std::endl;

                // Reset per-repetition state. The sketch id counter stays monotonic across reps
                // so ids never collide with sketches still held by workers from earlier reps.
                m_sketch_id_map.clear();
                m_sketch_location.clear();
                m_operation_results.clear();
                m_ground_truth_transfer_times.clear();

                execute_dag();

                m_all_rep_results.push_back(m_operation_results);
            }
        }
        catch (const std::exception &e)
        {
            m_last_error = e.what();
            std::cerr << "[Coordinator] Error during DAG execution: " << m_last_error << std::endl;
            m_execution_failed = true;
            m_all_rep_results.push_back(m_operation_results);
        }

        // Save results (partial if failed, complete if succeeded)
        save_results();

        // Shutdown workers
        shutdown_workers();

        if (m_execution_failed)
        {
            std::cout << "[Coordinator] DAG execution completed with errors" << std::endl;
            throw std::runtime_error(m_last_error);
        }
        else
        {
            std::cout << "[Coordinator] DAG execution complete" << std::endl;
        }
    }

private:
    uint32_t m_master_seed;
    uint32_t m_partition_seed;
    bool m_seed_from_config = false;   // True when seeds are specified in YAML (reproducible runs)
    uint32_t m_config_master_seed = 0;
    uint32_t m_config_partition_seed = 0;
    uint32_t m_repetitions = 1;   // Number of repetitions (default 1)
    SketchConfig m_sketch_config;
    std::map<uint32_t, std::string> m_sketch_location;   // sketch_id -> worker_name
    std::mutex m_coordinator_mutex;                      // For thread-safe access to shared maps

    std::unordered_map<std::string, const SketchNode *> m_sketch_node_map;

    const SketchNode *find_sketch_node(const std::string &name) const
    {
        auto it = m_sketch_node_map.find(name);
        return (it != m_sketch_node_map.end()) ? it->second : nullptr;
    }

    static SketchNode make_auto_ingest(const SketchNode &source)
    {
        SketchNode n;
        n.name = source.name + "_ingest";
        n.operation = "ingest";
        n.sketch_type = source.sketch_type;
        n.node = source.node;
        n.memory_budget_kb = source.memory_budget_kb;
        n.target_sketch = source.name;
        n.datasets = source.datasets;
        return n;
    }

    // Receive and validate an OPERATION_COMPLETE message from a client.
    OperationCompletePayload recv_operation_complete(TCPClient *client)
    {
        auto msg = recv_message(client);
        if (msg.type != MessageType::OPERATION_COMPLETE) { throw std::runtime_error("Expected OPERATION_COMPLETE message"); }
        auto p = OperationCompletePayload::deserialize(msg.payload);
        if (!p.success) { throw std::runtime_error("Operation failed: " + p.error_message); }
        return p;
    }

    // Convert an OperationCompletePayload to OperationMetrics.
    static OperationMetrics payload_to_metrics(const OperationCompletePayload &p)
    {
        OperationMetrics m;
        m.memory_bytes = p.memory_bytes;
        m.throughput_mops = p.throughput_mops;
        m.items_processed = p.items_processed;
        m.are = p.are;
        m.aae = p.aae;
        m.are_variance = p.are_variance;
        m.aae_variance = p.aae_variance;
        m.sketch_width = p.sketch_width;
        m.network_latency_s = p.network_latency_s;
        m.operation_latency_s = p.operation_latency_s;
        m.metrics_latency_s = p.metrics_latency_s;
        return m;
    }

    void load_config(const std::string &yaml_file)
    {
        try
        {
            YAML::Node root = YAML::LoadFile(yaml_file);

            // Parse distributed config
            auto distributed = root["distributed"];
            m_config.coordinator_ip = distributed["coordinator_ip"].as<std::string>();
            m_config.coordinator_port = distributed["coordinator_port"].as<uint16_t>();

            // Parse nodes
            auto nodes = root["nodes"];
            for (auto it = nodes.begin(); it != nodes.end(); ++it)
            {
                std::string node_name = it->first.as<std::string>();
                auto node = it->second;

                NodeConfig nc;
                nc.ip = node["ip"].as<std::string>();
                nc.port = node["port"].as<uint16_t>();
                nc.role = node["role"].as<std::string>();

                m_config.nodes[node_name] = nc;
            }

            // Parse network config (optional)
            if (root["network"])
            {
                auto network = root["network"];
                m_config.latency_ms = network["latency_ms"] ? network["latency_ms"].as<double>() : 0.0;
                m_config.bandwidth_gbps = network["bandwidth_gbps"] ? network["bandwidth_gbps"].as<double>() : 100.0;
                m_config.loss_percent = network["loss_percent"] ? network["loss_percent"].as<double>() : 0.0;
            }
            else
            {
                m_config.latency_ms = 0.0;
                m_config.bandwidth_gbps = 100.0;
                m_config.loss_percent = 0.0;
            }

            // Parse sketch configuration
            if (root["sketch_config"])
            {
                auto sketch_config = root["sketch_config"];

                // ReSketch parameters
                if (sketch_config["resketch"])
                {
                    auto rs = sketch_config["resketch"];
                    m_sketch_config.resketch_depth = rs["depth"] ? rs["depth"].as<uint32_t>() : 4;
                    m_sketch_config.resketch_kll_k = rs["kll_k"] ? rs["kll_k"].as<uint32_t>() : 10;
                }

                // CMS/CMSCompressible parameters
                if (sketch_config["cms"])
                {
                    auto cms = sketch_config["cms"];
                    m_sketch_config.cms_depth = cms["depth"] ? cms["depth"].as<uint32_t>() : 4;
                    m_sketch_config.cms_epsilon = cms["epsilon"] ? cms["epsilon"].as<float>() : 0.01f;
                    m_sketch_config.cms_delta = cms["delta"] ? cms["delta"].as<float>() : 0.01f;
                }

                // ElasticSketch parameters
                if (sketch_config["elastic"])
                {
                    auto elastic = sketch_config["elastic"];
                    m_sketch_config.elastic_heavy_ratio = elastic["heavy_ratio"] ? elastic["heavy_ratio"].as<float>() : 0.25f;
                }

                // DynamicSketch parameters
                if (sketch_config["dcms"])
                {
                    auto dcms = sketch_config["dcms"];
                    if (dcms["depth"]) m_sketch_config.dcms_depth = dcms["depth"].as<uint32_t>();
                    if (dcms["is_same_seed"]) m_sketch_config.dcms_same_seed = dcms["is_same_seed"].as<bool>();
                }

                // GeometricSketch parameters
                if (sketch_config["gs"])
                {
                    auto gs = sketch_config["gs"];
                    if (gs["depth"]) m_sketch_config.gs_depth = gs["depth"].as<uint32_t>();
                    if (gs["branching_factor"]) m_sketch_config.gs_branching_factor = gs["branching_factor"].as<uint32_t>();
                }
            }

            // Parse dataset configurations
            if (root["datasets"])
            {
                auto datasets = root["datasets"];
                for (auto it = datasets.begin(); it != datasets.end(); ++it)
                {
                    std::string dataset_name = it->first.as<std::string>();
                    auto dataset = it->second;

                    DatasetConfig dc;
                    dc.name = dataset_name;
                    dc.dataset_type = dataset["dataset_type"].as<std::string>();

                    if (dc.dataset_type == "caida" || dc.dataset_type == "caida_full")
                    {
                        dc.caida_path = dataset["caida_path"].as<std::string>();
                        dc.stream_size = dataset["stream_size"].as<uint64_t>();
                    }
                    else if (dc.dataset_type == "zipf")
                    {
                        dc.stream_size = dataset["stream_size"].as<uint64_t>();
                        dc.stream_diversity = dataset["stream_diversity"].as<uint64_t>();
                        dc.zipf_param = dataset["zipf_param"].as<double>();
                    }

                    m_dataset_configs[dataset_name] = dc;
                }
            }

            // Parse sketch assignments
            auto sketches = root["sketches"];
            for (auto it = sketches.begin(); it != sketches.end(); ++it)
            {
                std::string sketch_name = it->first.as<std::string>();
                auto sketch = it->second;

                SketchNode sa;
                sa.name = sketch_name;
                sa.operation = sketch["operation"].as<std::string>();
                sa.sketch_type = sketch["sketch_type"].as<std::string>();
                sa.node = sketch["node"].as<std::string>();
                sa.memory_budget_kb = sketch["memory_budget_kb"].as<uint32_t>();

                if (sketch["sources"])
                {
                    for (const auto &src : sketch["sources"]) { sa.sources.push_back(src.as<std::string>()); }
                }
                else if (sketch["source"]) { sa.sources.push_back(sketch["source"].as<std::string>()); }

                if (sketch["datasets"])
                {
                    for (const auto &ds : sketch["datasets"])
                    {
                        DatasetReference ref;
                        ref.dataset_name = ds["dataset"].as<std::string>();
                        ref.num_items = ds["num_items"].as<uint64_t>();
                        ref.start_offset = ds["start_offset"] ? ds["start_offset"].as<uint64_t>() : 0;
                        sa.datasets.push_back(ref);
                    }
                }

                if (sketch["target_sketch"]) { sa.target_sketch = sketch["target_sketch"].as<std::string>(); }

                m_sketch_assignments.push_back(sa);
            }

            // Build O(1) lookup map
            for (const auto &sa : m_sketch_assignments) { m_sketch_node_map[sa.name] = &sa; }

            // Parse experiment options: seeds (for reproducibility) and repetitions.
            // Accept either a top-level "other_options" block (matches single-node) or "metadata".
            for (const char *section : {"other_options", "metadata"})
            {
                if (!root[section]) { continue; }
                auto opts = root[section];
                if (opts["master_seed"])
                {
                    m_config_master_seed = opts["master_seed"].as<uint32_t>();
                    m_config_partition_seed = opts["partition_seed"] ? opts["partition_seed"].as<uint32_t>() : m_config_master_seed;
                    m_seed_from_config = true;
                }
                if (opts["repetitions"]) { m_repetitions = opts["repetitions"].as<uint32_t>(); }
            }
            if (m_repetitions == 0) { m_repetitions = 1; }
        }
        catch (const YAML::Exception &e)
        {
            std::cerr << "[Coordinator] YAML parsing error: " << e.what() << std::endl;
            throw;
        }
    }

    void warn_operations()
    {
        bool has_warnings = false;
        auto warn = [&](const std::string &msg)
        {
            std::cout << "[Coordinator] Warning: " << msg << std::endl;
            has_warnings = true;
        };

        for (const auto &sa : m_sketch_assignments)
        {
            if (sa.sketch_type == "cms" && sa.operation == "expand") { warn("CMS expand is a no-op"); }
            if (sa.sketch_type == "cms" && sa.operation == "split") { warn("CMS does not support split. Execution will halt at '" + sa.name + "'"); }
            if (sa.sketch_type == "elastic" && sa.operation == "split") { warn("ElasticSketch does not support split. Execution will halt at '" + sa.name + "'"); }
            if (sa.operation == "merge" && sa.sources.size() != 2)
            {
                warn("Merge requires exactly 2 sources, but '" + sa.name + "' has " + std::to_string(sa.sources.size()) + ". Execution will halt at runtime.");
            }
        }

        // Check for split operations that lack a sibling (each split requires a partner on the same source).
        // Group split operations by source so we can detect orphans.
        {
            std::map<std::string, std::vector<std::string>> split_sources;
            for (const auto &sa : m_sketch_assignments)
            {
                if (sa.operation == "split" && !sa.sources.empty()) { split_sources[sa.sources[0]].push_back(sa.name); }
            }
            for (const auto &[src, names] : split_sources)
            {
                if (names.size() == 1) { warn("Split '" + names[0] + "' on source '" + src + "' has no sibling split. Execution will halt at runtime."); }
                else if (names.size() > 2)
                {
                    warn("Source '" + src + "' has " + std::to_string(names.size()) + " split operations (expected exactly 2). Execution will halt at runtime.");
                }
            }
        }

        if (!has_warnings) { std::cout << "[Coordinator] No operation warnings" << std::endl; }
    }

    void connect_to_workers()
    {
        for (const auto &[name, node_config] : m_config.nodes)
        {
            if (node_config.role == "worker")
            {
                std::cout << "[Coordinator] Connecting to worker " << name << " at " << node_config.ip << ":" << node_config.port << std::endl;

                auto client = std::make_unique<TCPClient>(node_config.ip, node_config.port);
                // Set receive timeout to 30 seconds to prevent coordinator hangs if workers fail
                client->set_timeout(30);
                m_worker_connections[name] = std::move(client);
            }
        }
    }

    std::vector<std::string> topological_sort()
    {
        std::map<std::string, int> in_degree;
        std::map<std::string, std::vector<std::string>> adj;

        // Initialize in_degree for all operations
        for (const auto &sa : m_sketch_assignments) { in_degree[sa.name] = 0; }

        // Track the timeline for each sketch name.
        std::map<std::string, std::vector<std::string>> write_timeline;

        // First pass: pre-populate the defining operations for non-ingest sketches.
        for (const auto &sa : m_sketch_assignments)
        {
            if (sa.operation != "ingest") { write_timeline[sa.name].push_back(sa.name); }
        }

        // Second pass: process operations in YAML order to build timelines and dependency edges.
        for (const auto &sa : m_sketch_assignments)
        {
            if (sa.operation == "ingest")
            {
                if (!sa.target_sketch.empty())
                {
                    auto &timeline = write_timeline[sa.target_sketch];
                    if (!timeline.empty())
                    {
                        std::string prev_write = timeline.back();
                        adj[prev_write].push_back(sa.name);
                        in_degree[sa.name]++;
                    }
                    timeline.push_back(sa.name);
                }
            }
            else
            {
                // For other operations, sa.sources are the inputs
                for (const auto &src : sa.sources)
                {
                    auto &timeline = write_timeline[src];
                    if (!timeline.empty())
                    {
                        std::string prev_write = timeline.back();
                        adj[prev_write].push_back(sa.name);
                        in_degree[sa.name]++;
                    }
                }
            }
        }

        // Kahn's algorithm for topological sort
        std::queue<std::string> q;
        for (const auto &[name, deg] : in_degree)
        {
            if (deg == 0) { q.push(name); }
        }

        std::vector<std::string> order;
        while (!q.empty())
        {
            std::string curr = q.front();
            q.pop();
            order.push_back(curr);

            for (const auto &next : adj[curr])
            {
                in_degree[next]--;
                if (in_degree[next] == 0) { q.push(next); }
            }
        }

        if (order.size() != m_sketch_assignments.size()) { throw std::runtime_error("Cycle detected in DAG dependency graph"); }

        return order;
    }

    // Group operations into waves for parallel execution
    std::vector<std::vector<std::string>> compute_waves(const std::vector<std::string> &order)
    {
        std::map<std::string, int> wave_num;

        // Track the latest wave number for each sketch name
        std::map<std::string, int> latest_sketch_wave;

        // Compute wave number for each operation
        for (const auto &name : order)
        {
            const auto *sa = find_sketch_node(name);
            int max_dep_wave = -1;

            if (sa->operation == "ingest")
            {
                if (!sa->target_sketch.empty())
                {
                    auto it = latest_sketch_wave.find(sa->target_sketch);
                    if (it != latest_sketch_wave.end()) { max_dep_wave = std::max(max_dep_wave, it->second); }
                }
            }
            else
            {
                for (const auto &src : sa->sources)
                {
                    auto it = latest_sketch_wave.find(src);
                    if (it != latest_sketch_wave.end()) { max_dep_wave = std::max(max_dep_wave, it->second); }
                }
            }

            int my_wave = max_dep_wave + 1;
            wave_num[name] = my_wave;

            if (sa->operation == "ingest")
            {
                if (!sa->target_sketch.empty()) { latest_sketch_wave[sa->target_sketch] = my_wave; }
            }
            else
            {
                latest_sketch_wave[sa->name] = my_wave;
            }
        }

        // Group by wave number
        int max_wave = 0;
        for (const auto &[name, wave] : wave_num) { max_wave = std::max(max_wave, wave); }

        std::vector<std::vector<std::string>> waves(max_wave + 1);
        for (const auto &name : order) { waves[wave_num[name]].push_back(name); }

        return waves;
    }

    // Throw if a wave schedules more than one independent task on the same worker node.
    void enforce_one_task_per_node(const std::vector<std::string> &wave)
    {
        std::map<std::string, std::pair<std::string, std::string>> node_to_op;   // node -> {op_desc, op_name}
        std::set<std::string> counted_split_sources;                             // split sources already counted once

        auto claim_node = [&](const std::string &node_name, const std::string &op_desc, const std::string &op_name)
        {
            auto existing = node_to_op.find(node_name);
            if (existing != node_to_op.end())
            {
                if (existing->second.second != op_name)
                {
                    throw std::runtime_error(
                        "Invalid DAG: node '" + node_name + "' has more than one independent task in the same wave ('" + existing->second.first + "' and '" + op_desc +
                        "'). Each node may run only one task at a time; serialize them via a dependency or move one to another node.");
                }
            }
            node_to_op[node_name] = {op_desc, op_name};
        };

        // Helper to claim a remote worker node if the sketch is not local
        auto claim_remote_source = [&](const std::string &sketch_name, const std::string &target_node, const std::string &op_name, const std::string &role = "transfer source")
        {
            auto id_it = m_sketch_id_map.find(sketch_name);
            if (id_it != m_sketch_id_map.end())
            {
                uint32_t src_id = id_it->second;
                auto loc_it = m_sketch_location.find(src_id);
                if (loc_it != m_sketch_location.end())
                {
                    std::string src_worker = loc_it->second;
                    if (src_worker != target_node) { claim_node(src_worker, op_name + " (" + role + ")", op_name); }
                }
            }
        };

        for (const auto &name : wave)
        {
            const SketchNode *sa = find_sketch_node(name);
            if (sa == nullptr) { continue; }

            // Collapse sibling splits: only the first split reading a given source counts.
            if (sa->operation == "split" && !sa->sources.empty())
            {
                const std::string &src = sa->sources[0];
                if (counted_split_sources.count(src) > 0) { continue; }
                counted_split_sources.insert(src);
            }

            claim_node(sa->node, name, name);

            // If it is a merge operation, claim the nodes holding the remote source sketches (since they will be involved in transfers)
            if (sa->operation == "merge")
            {
                for (const auto &src_name : sa->sources) { claim_remote_source(src_name, sa->node, name); }
            }
            // If it is a resize operation, claim the node holding the remote source sketch
            else if (sa->operation == "expand" || sa->operation == "shrink")
            {
                std::string source_name = sa->sources.empty() ? sa->name : sa->sources[0];
                claim_remote_source(source_name, sa->node, name);
            }
            // If it is a split operation, claim the node holding the remote source sketch
            else if (sa->operation == "split")
            {
                if (!sa->sources.empty()) { claim_remote_source(sa->sources[0], sa->node, name); }
            }
            // If it is an ingest operation, claim the node holding the remote target sketch
            else if (sa->operation == "ingest")
            {
                std::string sketch_name = sa->target_sketch.empty() ? sa->name : sa->target_sketch;
                claim_remote_source(sketch_name, sa->node, name, "transfer target");
            }
        }
    }

    bool has_items_to_ingest(const SketchNode &sa) const
    {
        for (const auto &ds : sa.datasets)
        {
            if (ds.num_items > 0) return true;
        }
        return false;
    }

    void execute_stage(const SketchNode &sa, std::set<std::string> &processed_splits)
    {
        try
        {
            execute_operation(sa, processed_splits);
        }
        catch (const std::exception &)
        {
            m_failed_sketch_name = find_sketch_node(sa.name) ? sa.name : get_target_sketch_name(sa.name);
            throw;
        }
    }

    void execute_dag()
    {
        // Perform topological sort
        auto order = topological_sort();
        std::cout << "\n[Coordinator] Topological order: ";
        for (const auto &name : order) { std::cout << name << " "; }
        std::cout << std::endl;

        // Compute waves for parallel execution
        m_waves = compute_waves(order);
        std::cout << "[Coordinator] Computed " << m_waves.size() << " wave(s) for parallel execution:" << std::endl;
        for (size_t wave_idx = 0; wave_idx < m_waves.size(); ++wave_idx)
        {
            std::cout << "  Wave " << wave_idx << ":" << std::endl;
            for (const auto &name : m_waves[wave_idx])
            {
                const SketchNode *sa = find_sketch_node(name);
                if (sa)
                {
                    std::cout << "    - " << name << " (op=" << sa->operation << ", node=" << sa->node << ", type=" << sa->sketch_type;
                    if (!sa->sources.empty())
                    {
                        std::cout << ", sources=[";
                        for (size_t i = 0; i < sa->sources.size(); ++i) { std::cout << sa->sources[i] << (i + 1 < sa->sources.size() ? ", " : ""); }
                        std::cout << "]";
                    }
                    if (!sa->target_sketch.empty()) { std::cout << ", target=" << sa->target_sketch; }
                    std::cout << ")" << std::endl;
                }
                else
                {
                    std::cout << "    - " << name << std::endl;
                }
            }
        }

        // Track which split operations have been processed (to skip siblings)
        std::set<std::string> processed_splits;

        // Execute each wave
        for (size_t wave_idx = 0; wave_idx < m_waves.size(); ++wave_idx)
        {
            const auto &wave = m_waves[wave_idx];
            std::cout << "\n[Coordinator] === Wave " << wave_idx << " (" << wave.size() << " operation(s)) ===" << std::endl;

            // Enforce one task per node per wave.
            enforce_one_task_per_node(wave);

            if (wave.size() == 1)
            {
                // Single operation - execute directly
                const SketchNode *sa = find_sketch_node(wave[0]);
                if (sa == nullptr) continue;

                bool is_skipped_split = (sa->operation == "split" && processed_splits.count(sa->name) > 0);

                if (is_skipped_split) { std::cout << "\n[Coordinator] Skipping split operation for: " << sa->name << " (already processed as sibling split)" << std::endl; }
                else
                {
                    std::cout << "\n[Coordinator] Processing sketch: " << sa->name << " (op=" << sa->operation << ", node=" << sa->node << ")" << std::endl;
                    execute_stage(*sa, processed_splits);
                }

                // Auto-generate ingest if datasets specified
                if (has_items_to_ingest(*sa) && sa->operation != "ingest")
                {
                    std::cout << "[Coordinator] Auto-generating ingest for " << sa->name << " with " << sa->datasets.size() << " dataset(s)" << std::endl;
                    auto ingest_sa = make_auto_ingest(*sa);
                    execute_stage(ingest_sa, processed_splits);
                }
            }
            else
            {
                // Multiple operations in wave - execute in parallel
                std::cout << "[Coordinator] Executing " << wave.size() << " operations in parallel" << std::endl;

                // Pre-process split operations to identify sibling pairs
                std::set<std::string> splits_to_skip;
                std::map<std::string, std::string> split_source_map;   // split_name -> source_name

                for (const auto &name : wave)
                {
                    const SketchNode *sa = find_sketch_node(name);
                    if (sa == nullptr || sa->operation != "split") continue;

                    std::string source = sa->sources.empty() ? "" : sa->sources[0];
                    split_source_map[name] = source;

                    // Check if we've already seen a split on the same source
                    for (const auto &[other_name, other_source] : split_source_map)
                    {
                        if (other_name != name && other_source == source)
                        {
                            if (name < other_name) { splits_to_skip.insert(other_name); }
                            else
                            {
                                splits_to_skip.insert(name);
                            }
                            break;
                        }
                    }
                }

                // Mark skipped splits as processed
                for (const auto &name : splits_to_skip) { processed_splits.insert(name); }

                std::vector<std::pair<const SketchNode *, std::future<void>>> futures;
                std::vector<const SketchNode *> skipped_splits;

                for (const auto &name : wave)
                {
                    const SketchNode *sa = find_sketch_node(name);
                    if (sa == nullptr) continue;

                    bool is_skipped_split = (sa->operation == "split" && (processed_splits.count(sa->name) > 0 || splits_to_skip.count(sa->name) > 0));

                    if (is_skipped_split)
                    {
                        std::cout << "\n[Coordinator] Skipping split operation for: " << sa->name << " (already processed as sibling split)" << std::endl;
                        skipped_splits.push_back(sa);
                        continue;
                    }

                    std::cout << "\n[Coordinator] Processing sketch: " << sa->name << " (op=" << sa->operation << ", node=" << sa->node << ")" << std::endl;

                    // Launch async operation
                    futures.emplace_back(
                        sa,
                        std::async(
                            std::launch::async,
                            [this, sa, &processed_splits]()
                            {
                                execute_operation(*sa, processed_splits);

                                // Auto-generate ingest if datasets specified
                                if (has_items_to_ingest(*sa) && sa->operation != "ingest")
                                {
                                    std::cout << "[Coordinator] Auto-generating ingest for " << sa->name << " with " << sa->datasets.size() << " dataset(s)" << std::endl;
                                    auto ingest_sa = make_auto_ingest(*sa);
                                    execute_ingest(ingest_sa);
                                }
                            }));
                }

                // Wait for all operations in wave to complete
                for (auto &[sa, future] : futures)
                {
                    try
                    {
                        future.get();
                    }
                    catch (const std::exception &)
                    {
                        m_failed_sketch_name = sa->name;
                        throw;
                    }
                }

                // Now auto-generate ingest for skipped sibling splits (after primary splits have completed)
                for (const auto *sa : skipped_splits)
                {
                    if (has_items_to_ingest(*sa))
                    {
                        std::cout << "[Coordinator] Auto-generating ingest for skipped split " << sa->name << " with " << sa->datasets.size() << " dataset(s)" << std::endl;
                        auto ingest_sa = make_auto_ingest(*sa);
                        execute_stage(ingest_sa, processed_splits);
                    }
                }
            }
        }
    }

    void execute_operation(const SketchNode &sa, std::set<std::string> &processed_splits)
    {
        // Dynamic validation
        if (sa.sketch_type != "resketch" && sa.operation == "split") { throw std::domain_error("Only ReSketch supports partitioning"); }
        if ((sa.sketch_type == "dcms" || sa.sketch_type == "gs") && sa.operation == "merge") { throw std::domain_error("DCMS/GS merging is unsupported"); }

        if (sa.operation == "create") { execute_create(sa); }
        else if (sa.operation == "ingest") { execute_ingest(sa); }
        else if (sa.operation == "expand" || sa.operation == "shrink") { execute_resize(sa); }
        else if (sa.operation == "merge") { execute_merge(sa); }
        else if (sa.operation == "split") { execute_split(sa, processed_splits); }
    }

    void execute_create(const SketchNode &sa)
    {
        auto op_start = std::chrono::high_resolution_clock::now();

        auto it = m_worker_connections.find(sa.node);
        if (it == m_worker_connections.end()) { throw std::runtime_error("Worker not found: " + sa.node); }

        // Create config based on sketch type
        std::vector<uint8_t> config_data;
        if (sa.sketch_type == "resketch")
        {
            ReSketchConfig config;
            config.width = calculate_width(sa.memory_budget_kb * 1024, sa.sketch_type);
            config.depth = m_sketch_config.resketch_depth;
            config.kll_k = m_sketch_config.resketch_kll_k;
            config_data = config.serialize();
        }
        else if (sa.sketch_type == "elastic")
        {
            ElasticSketchConfig config;
            config.total_memory_bytes = sa.memory_budget_kb * 1024;
            config.heavy_ratio = m_sketch_config.elastic_heavy_ratio;
            config_data = config.serialize();
        }
        else if (sa.sketch_type == "cms")
        {
            CountMinConfig config;
            config.width = calculate_width(sa.memory_budget_kb * 1024, sa.sketch_type);
            config.depth = m_sketch_config.cms_depth;
            config.epsilon = m_sketch_config.cms_epsilon;
            config.delta = m_sketch_config.cms_delta;
            config.calculate_from = "WIDTH_DEPTH";
            config_data = config.serialize();
        }

        else if (sa.sketch_type == "dcms")
        {
            DynamicSketchConfig config{calculate_width(sa.memory_budget_kb * 1024, sa.sketch_type), m_sketch_config.dcms_depth, m_sketch_config.dcms_same_seed};
            config_data = config.serialize();
        }
        else if (sa.sketch_type == "gs")
        {
            GeometricSketchConfig config{calculate_width(sa.memory_budget_kb * 1024, sa.sketch_type), m_sketch_config.gs_depth, m_sketch_config.gs_branching_factor};
            config_data = config.serialize();
        }
        CreateSketchPayload p;
        p.sketch_type = string_to_sketch_type(sa.sketch_type);
        p.config_data = config_data;
        p.master_seed = m_master_seed;
        p.partition_seed = m_partition_seed;

        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            p.sketch_id = m_sketch_id_counter++;
            m_sketch_id_map[sa.name] = p.sketch_id;
            m_sketch_location[p.sketch_id] = sa.node;
        }

        std::cout << "[Coordinator] Creating sketch " << sa.name << " (id=" << p.sketch_id << ") on " << sa.node << " with master_seed=" << m_master_seed
                  << " partition_seed=" << m_partition_seed << std::endl;

        Message msg;
        msg.type = MessageType::CREATE_SKETCH;
        msg.payload = p.serialize();

        send_message(it->second.get(), msg);
        wait_for_completion(it->second.get(), p.sketch_id, sa.name, {}, op_start);
    }

    void execute_ingest(const SketchNode &sa)
    {
        auto op_start = std::chrono::high_resolution_clock::now();

        auto it = m_worker_connections.find(sa.node);
        if (it == m_worker_connections.end()) { throw std::runtime_error("Worker not found: " + sa.node); }

        // Use target_sketch if specified, otherwise use sa.name
        std::string sketch_name = sa.target_sketch.empty() ? sa.name : sa.target_sketch;

        // Check if sketch exists in map
        auto sketch_it = m_sketch_id_map.find(sketch_name);
        if (sketch_it == m_sketch_id_map.end()) { throw std::runtime_error("Sketch not found in map: " + sketch_name); }
        uint32_t sketch_id = sketch_it->second;

        // Check if target sketch is on a different worker
        transfer_if_remote(sketch_id, sketch_name, sa.node, "ingest");

        std::cout << "[Coordinator] Ingesting data into sketch '" << sketch_name << "' (id=" << sketch_id << ")" << std::endl;

        for (const auto &ds_ref : sa.datasets)
        {
            IngestDataPayload p{};
            p.sketch_id = sketch_id;
            p.start_offset = ds_ref.start_offset;
            p.num_items = ds_ref.num_items;

            // Look up dataset configuration and populate all fields
            auto dataset_it = m_dataset_configs.find(ds_ref.dataset_name);
            if (dataset_it != m_dataset_configs.end())
            {
                const auto &dc = dataset_it->second;
                p.dataset_type = dc.dataset_type;
                p.caida_path = dc.caida_path;
                p.stream_size = dc.stream_size;
                p.stream_diversity = dc.stream_diversity;
                p.zipf_param = dc.zipf_param;
            }
            else
            {
                // Fallback to legacy path format
                p.dataset_path = "data/" + ds_ref.dataset_name;
            }

            Message msg;
            msg.type = MessageType::INGEST_DATA;
            msg.payload = p.serialize();

            send_message(it->second.get(), msg);
            wait_for_completion(it->second.get(), sketch_id, sa.name, {}, op_start);
        }
    }

    void execute_resize(const SketchNode &sa)
    {
        auto op_start = std::chrono::high_resolution_clock::now();

        auto it = m_worker_connections.find(sa.node);
        if (it == m_worker_connections.end()) { throw std::runtime_error("Worker not found: " + sa.node); }

        // For expand/shrink, use the source sketch, not the operation name
        std::string source_name = sa.sources.empty() ? sa.name : sa.sources[0];
        uint32_t sketch_id = m_sketch_id_map[source_name];

        // Check if source sketch is on a different worker
        transfer_if_remote(sketch_id, source_name, sa.node, "resize");

        uint32_t new_width = calculate_width(sa.memory_budget_kb * 1024, sa.sketch_type);

        PerformOperationPayload p;
        p.sketch_id = sketch_id;
        p.operation = (sa.operation == "expand") ? OperationType::EXPAND : OperationType::SHRINK;
        p.param1 = (sa.sketch_type == "elastic" || ((sa.sketch_type == "dcms" || sa.sketch_type == "gs") && sa.operation == "expand")) ? (sa.memory_budget_kb * 1024) : new_width;

        Message msg;
        msg.type = MessageType::PERFORM_OPERATION;
        msg.payload = p.serialize();

        send_message(it->second.get(), msg);
        wait_for_completion(it->second.get(), sketch_id, sa.name, {}, op_start);

        // Update m_sketch_id_map to map the new sketch name to the same ID (thread-safe)
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            m_sketch_id_map[sa.name] = sketch_id;
        }
    }

    void execute_merge(const SketchNode &sa)
    {
        auto op_start = std::chrono::high_resolution_clock::now();

        auto it = m_worker_connections.find(sa.node);
        if (it == m_worker_connections.end()) { throw std::runtime_error("Worker not found: " + sa.node); }

        uint32_t target_id;
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            target_id = m_sketch_id_counter++;
            m_sketch_id_map[sa.name] = target_id;
        }

        std::vector<uint32_t> source_ids;
        for (const auto &src_name : sa.sources)
        {
            uint32_t src_id = m_sketch_id_map[src_name];
            source_ids.push_back(src_id);

            // Check if source sketch is on a different worker
            transfer_if_remote(src_id, src_name, sa.node, "merge");
        }

        std::cout << "[Coordinator] Merging sketches [";
        for (size_t i = 0; i < sa.sources.size(); ++i)
        {
            std::cout << sa.sources[i] << "(id=" << source_ids[i] << ")";
            if (i < sa.sources.size() - 1) std::cout << ", ";
        }
        std::cout << "] -> " << sa.name << "(id=" << target_id << ") on " << sa.node << std::endl;

        PerformOperationPayload p;
        p.sketch_id = target_id;
        p.operation = OperationType::MERGE;
        p.source_sketch_ids = source_ids;
        p.param1 = sa.memory_budget_kb * 1024;   // Pass target memory budget in bytes

        Message msg;
        msg.type = MessageType::PERFORM_OPERATION;
        msg.payload = p.serialize();

        send_message(it->second.get(), msg);
        wait_for_completion(it->second.get(), target_id, sa.name, source_ids, op_start);

        // Update location tracking (thread-safe)
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            m_sketch_location[target_id] = sa.node;
            for (uint32_t src_id : source_ids) { m_sketch_location.erase(src_id); }
        }
    }

    void transfer_if_remote(uint32_t sketch_id, const std::string &sketch_name, const std::string &target_worker, const std::string &context_desc)
    {
        std::string current_worker = m_sketch_location[sketch_id];
        const auto *source = find_sketch_node(sketch_name);
        if (current_worker != target_worker && source && (source->sketch_type == "dcms" || source->sketch_type == "gs"))
        {
            throw std::domain_error("DCMS/GS sketch-state transfer is unsupported");
        }
        if (current_worker != target_worker)
        {
            std::cout << "[Coordinator] Transferring sketch " << sketch_name << " (id=" << sketch_id << ") from " << current_worker << " to " << target_worker << " for "
                      << context_desc << std::endl;
            transfer_sketch(sketch_id, current_worker, target_worker);
        }
    }

    void transfer_sketch(uint32_t sketch_id, const std::string &from_worker, const std::string &to_worker)
    {
        auto from_it = m_worker_connections.find(from_worker);
        auto to_it = m_worker_connections.find(to_worker);

        if (from_it == m_worker_connections.end() || to_it == m_worker_connections.end()) { throw std::runtime_error("Worker not found for transfer"); }

        // Round trip includes source serialization, transport and destination deserialization.
        auto transfer_start = std::chrono::high_resolution_clock::now();

        // Send REQUEST_SKETCH to source worker
        RequestSketchPayload req;
        req.sketch_id = sketch_id;

        Message req_msg;
        req_msg.type = MessageType::REQUEST_SKETCH;
        req_msg.payload = req.serialize();

        send_message(from_it->second.get(), req_msg);

        // Forward directly
        auto raw_header = from_it->second->recv(8);
        ByteReader hr(raw_header);
        uint32_t type_val = hr.read<uint32_t>();
        uint32_t payload_size = hr.read<uint32_t>();
        if (static_cast<MessageType>(type_val) != MessageType::SEND_SKETCH) throw std::runtime_error("Expected SEND_SKETCH message");
        auto raw_payload = from_it->second->recv(payload_size);

        raw_header.insert(raw_header.end(), raw_payload.begin(), raw_payload.end());
        to_it->second->send(raw_header);
        wait_for_completion(to_it->second.get(), sketch_id, "");   // Transfer, not an operation

        auto transfer_end = std::chrono::high_resolution_clock::now();
        double transfer_s = std::chrono::duration<double>(transfer_end - transfer_start).count();

        std::cout << "[Coordinator] Transfer complete: " << transfer_s << "s" << std::endl;

        // Transfer ground truth for accuracy evaluation, excluding its time from sketch transport.
        auto ground_truth_start = std::chrono::steady_clock::now();
        send_message(from_it->second.get(), Message{MessageType::REQUEST_GROUND_TRUTH, req.serialize()});
        auto truth = recv_message(from_it->second.get());
        if (truth.type != MessageType::SEND_GROUND_TRUTH) { throw std::runtime_error("Ground-truth transfer failed"); }
        send_message(to_it->second.get(), truth);
        recv_operation_complete(to_it->second.get());
        double ground_truth_transfer_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ground_truth_start).count();
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            m_ground_truth_transfer_times[sketch_id] += ground_truth_transfer_s;
            m_sketch_location[sketch_id] = to_worker;
        }
    }

    void execute_split(const SketchNode &sa, std::set<std::string> &processed_splits)
    {
        auto op_start = std::chrono::high_resolution_clock::now();

        auto it = m_worker_connections.find(sa.node);
        if (it == m_worker_connections.end()) { throw std::runtime_error("Worker not found: " + sa.node); }

        uint32_t source_id = m_sketch_id_map[sa.sources[0]];

        // Check if source sketch is on a different worker
        transfer_if_remote(source_id, sa.sources[0], sa.node, "split");

        // Get the source sketch's actual width from the worker's report
        auto source_result_it = m_operation_results.find(sa.sources[0]);
        if (source_result_it == m_operation_results.end()) { throw std::runtime_error("Source sketch result not found: " + sa.sources[0]); }
        uint32_t source_width = source_result_it->second.sketch_width;

        if (source_width == 0) { throw std::runtime_error("Source sketch width is 0, cannot split"); }

        // Find the sibling split operation
        std::string sibling_name;
        const SketchNode *sibling_sa = nullptr;
        for (const auto &other_sa : m_sketch_assignments)
        {
            if (other_sa.name != sa.name && other_sa.operation == "split" && !other_sa.sources.empty() && other_sa.sources[0] == sa.sources[0])
            {
                sibling_name = other_sa.name;
                sibling_sa = &other_sa;
                break;
            }
        }

        if (sibling_sa == nullptr) { throw std::runtime_error("Split sibling not found"); }

        // Calculate the split widths proportionally based on memory budgets
        uint64_t total_memory = static_cast<uint64_t>(sa.memory_budget_kb) * 1024 + static_cast<uint64_t>(sibling_sa->memory_budget_kb) * 1024;
        uint32_t width1 =
            static_cast<uint32_t>(static_cast<double>(source_width) * static_cast<double>(static_cast<uint64_t>(sa.memory_budget_kb) * 1024) / static_cast<double>(total_memory));
        uint32_t width2 = source_width - width1;

        // Generate new IDs for split sketches
        uint32_t new_id1 = m_sketch_id_counter++;
        uint32_t new_id2 = m_sketch_id_counter++;

        PerformOperationPayload p;
        p.sketch_id = source_id;
        p.operation = OperationType::SPLIT;
        p.param1 = width1;
        p.param2 = width2;
        // Send new IDs to worker via source_sketch_ids field
        p.source_sketch_ids = {new_id1, new_id2};

        Message msg;
        msg.type = MessageType::PERFORM_OPERATION;
        msg.payload = p.serialize();

        send_message(it->second.get(), msg);

        // Wait for completion and store results for BOTH sketches
        auto p_result = recv_operation_complete(it->second.get());

        // Transfer the sibling sketch to its designated worker if it's different from the primary split's worker
        if (sibling_sa->node != sa.node)
        {
            std::cout << "[Coordinator] Transferring split result " << sibling_name << " (id=" << new_id2 << ") from " << sa.node << " to " << sibling_sa->node << std::endl;
            transfer_sketch(new_id2, sa.node, sibling_sa->node);
        }

        auto op_end = std::chrono::high_resolution_clock::now();
        double total_s = std::chrono::duration<double>(op_end - op_start).count();

        // First half metrics come from the primary fields; second half from the sibling_* fields.
        OperationMetrics m1;
        m1.memory_bytes = p_result.memory_bytes;
        m1.throughput_mops = p_result.throughput_mops;
        m1.items_processed = p_result.items_processed;
        m1.are = p_result.are;
        m1.aae = p_result.aae;
        m1.are_variance = p_result.are_variance;
        m1.aae_variance = p_result.aae_variance;
        m1.sketch_width = p_result.sketch_width ? p_result.sketch_width : width1;
        m1.operation_latency_s = p_result.operation_latency_s;
        m1.metrics_latency_s = p_result.metrics_latency_s;

        OperationMetrics m2;
        m2.memory_bytes = p_result.sibling_memory_bytes;
        m2.are = p_result.sibling_are;
        m2.aae = p_result.sibling_aae;
        m2.are_variance = p_result.sibling_are_variance;
        m2.aae_variance = p_result.sibling_aae_variance;
        m2.sketch_width = p_result.sibling_width ? p_result.sibling_width : width2;
        m2.operation_latency_s = p_result.operation_latency_s;
        m2.metrics_latency_s = p_result.metrics_latency_s;

        // Update m_sketch_id_map and m_sketch_location for both new sketches (thread-safe)
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            double ground_truth_transfer_s = m_ground_truth_transfer_times[source_id] + m_ground_truth_transfer_times[new_id2];
            m_ground_truth_transfer_times.erase(source_id);
            m_ground_truth_transfer_times.erase(new_id2);
            double net_s = total_s - p_result.operation_latency_s - p_result.metrics_latency_s - ground_truth_transfer_s;
            m1.network_latency_s = net_s;
            m2.network_latency_s = net_s;
            m_operation_results[sa.name] = m1;
            m_operation_results[sibling_name] = m2;
            m_sketch_id_map[sa.name] = new_id1;
            m_sketch_id_map[sibling_name] = new_id2;
            m_sketch_location[new_id1] = sa.node;
            m_sketch_location[new_id2] = sibling_sa->node;
            m_sketch_id_map.erase(sa.sources[0]);
            m_sketch_location.erase(source_id);
        }

        // Mark both splits as processed so we skip the sibling
        processed_splits.insert(sa.name);
        processed_splits.insert(sibling_name);

        std::cout << "[Coordinator] Split complete: " << sa.sources[0] << " -> " << sa.name << " (id=" << new_id1 << ", width=" << width1 << ") + " << sibling_name
                  << " (id=" << new_id2 << ", width=" << width2 << ")" << std::endl;
    }

    void wait_for_completion(
        TCPClient *client, uint32_t expected_sketch_id, const std::string &sketch_name = "", const std::vector<uint32_t> &extra_source_ids = {},
        std::chrono::high_resolution_clock::time_point op_start = {})
    {
        auto p = recv_operation_complete(client);

        std::cout << "[Coordinator] Operation complete for sketch " << p.sketch_id << " | memory=" << p.memory_bytes / 1024 << " KB"
                  << " | throughput=" << p.throughput_mops << " Mops"
                  << " | items=" << p.items_processed << std::endl;

        if (!sketch_name.empty())
        {
            std::lock_guard<std::mutex> lock(m_coordinator_mutex);
            auto metrics = payload_to_metrics(p);

            if (op_start != std::chrono::high_resolution_clock::time_point{})
            {
                auto now = std::chrono::high_resolution_clock::now();
                double total_s = std::chrono::duration<double>(now - op_start).count();
                double ground_truth_transfer_s = m_ground_truth_transfer_times[expected_sketch_id];
                for (auto source_id : extra_source_ids)
                {
                    ground_truth_transfer_s += m_ground_truth_transfer_times[source_id];
                    m_ground_truth_transfer_times.erase(source_id);
                }
                m_ground_truth_transfer_times.erase(expected_sketch_id);
                metrics.network_latency_s = total_s - p.operation_latency_s - p.metrics_latency_s - ground_truth_transfer_s;
            }

            m_operation_results[sketch_name] = metrics;
        }
    }

    void shutdown_workers()
    {
        for (auto &[name, client] : m_worker_connections)
        {
            std::cout << "[Coordinator] Shutting down worker " << name << std::endl;

            Message msg;
            msg.type = MessageType::SHUTDOWN;

            auto serialized = msg.serialize();
            client->send(serialized);
        }
    }

    uint32_t calculate_width(uint32_t memory_bytes, const std::string &sketch_type)
    {
        if (sketch_type == "resketch")
        {
            // Use the same sizing the single-node runner uses so memory budgets map to identical widths.
            return ReSketchV2::calculate_max_width(memory_bytes, m_sketch_config.resketch_depth, m_sketch_config.resketch_kll_k);
        }
        else if (sketch_type == "cms") { return CMSCompressible::calculate_max_width(memory_bytes, m_sketch_config.cms_depth); }
        else if (sketch_type == "dcms") { return DynamicSketchWrapper::calculate_max_width(memory_bytes, m_sketch_config.dcms_depth); }
        else if (sketch_type == "gs") { return GeometricSketchWrapper::calculate_max_width(memory_bytes, m_sketch_config.gs_depth); }
        return 0;   // For elastic, memory is handled differently
    }

    std::string get_target_sketch_name(const std::string &name) const
    {
        if (name.size() > 7 && name.substr(name.size() - 7) == "_ingest") { return name.substr(0, name.size() - 7); }
        const SketchNode *sa_ptr = find_sketch_node(name);
        if (sa_ptr && !sa_ptr->target_sketch.empty()) { return sa_ptr->target_sketch; }
        return name;
    }

    void save_results()
    {
        std::string output_file;
        if (m_execution_failed)
        {
            // Timestamp the error file so failed runs don't clobber each other.
            std::ostringstream oss;
            oss << "output/distributed_results_error_" << std::time(nullptr) << ".json";
            output_file = oss.str();
        }
        else
        {
            output_file = "output/distributed_results.json";
        }

        if (const char *path = std::getenv("RESKETCH_RESULTS_FILE")) { output_file = path; }

        std::string yaml_basename = m_original_yaml_file;
        size_t base_pos = yaml_basename.find_last_of('/');
        if (base_pos != std::string::npos) { yaml_basename = yaml_basename.substr(base_pos + 1); }

        // Save a copy of the YAML file to the output directory
        if (!m_original_yaml_file.empty())
        {
            std::string dir = "output";
            size_t pos = output_file.find_last_of('/');
            if (pos != std::string::npos) { dir = output_file.substr(0, pos); }
            mkdir(dir.c_str(), 0755);

            if (dir + "/" + yaml_basename != m_original_yaml_file)
            {
                std::ifstream in(m_original_yaml_file, std::ios::binary);
                std::ofstream out(dir + "/" + yaml_basename, std::ios::binary);
                if (in.is_open() && out.is_open()) { out << in.rdbuf(); }
            }
        }

        std::ofstream ofs(output_file);
        if (!ofs.is_open())
        {
            std::cerr << "[Coordinator] Failed to open output file: " << output_file << std::endl;
            return;
        }

        nlohmann::ordered_json j;

        // Config section
        std::string active_type = "resketch";
        for (const auto &sa : m_sketch_assignments)
        {
            if (!sa.sketch_type.empty())
            {
                active_type = sa.sketch_type;
                break;
            }
        }

        if (active_type == "elastic") { j["config"]["sketch_config"] = {{"sketch_type", "elastic"}, {"heavy_ratio", m_sketch_config.elastic_heavy_ratio}}; }
        else if (active_type == "cms")
        {
            j["config"]["sketch_config"] = {
                {"sketch_type", "cms"}, {"depth", m_sketch_config.cms_depth}, {"epsilon", m_sketch_config.cms_epsilon}, {"delta", m_sketch_config.cms_delta}};
        }
        else if (active_type == "dcms")
        {
            j["config"]["sketch_config"] = {{"sketch_type", active_type}, {"depth", m_sketch_config.dcms_depth}, {"is_same_seed", m_sketch_config.dcms_same_seed}};
        }
        else if (active_type == "gs")
        {
            j["config"]["sketch_config"] = {{"sketch_type", active_type}, {"depth", m_sketch_config.gs_depth}, {"branching_factor", m_sketch_config.gs_branching_factor}};
        }

        else
        {
            j["config"]["sketch_config"] = {{"sketch_type", "resketch"}, {"depth", m_sketch_config.resketch_depth}, {"kll_k", m_sketch_config.resketch_kll_k}};
        }

        nlohmann::ordered_json sketches_json = nlohmann::ordered_json::object();
        for (const auto &sa : m_sketch_assignments)
        {
            nlohmann::ordered_json sa_json;
            sa_json["memory_budget_kb"] = sa.memory_budget_kb;
            sa_json["node"] = sa.node;
            sa_json["operation"] = sa.operation;
            sa_json["sketch_type"] = sa.sketch_type;

            if (!sa.sources.empty())
            {
                sa_json["source"] = sa.sources[0];
                sa_json["sources"] = sa.sources;
            }

            if (!sa.target_sketch.empty()) { sa_json["target_sketch"] = sa.target_sketch; }

            // Add per-sketch execution status
            if (sa.name == m_failed_sketch_name)
            {
                sa_json["status"] = "failed";
                sa_json["error"] = m_last_error;
            }
            else if (m_execution_failed && !m_operation_results.contains(sa.name)) { sa_json["status"] = "not_executed"; }
            else
            {
                sa_json["status"] = "completed";
            }

            sketches_json[sa.name] = sa_json;
        }
        j["config"]["sketches"] = sketches_json;

        // Waves section
        nlohmann::json waves_json = nlohmann::json::array();
        for (const auto &wave : m_waves)
        {
            nlohmann::json wave_json = nlohmann::json::array();
            for (const auto &op_name : wave) { wave_json.push_back(op_name); }
            waves_json.push_back(wave_json);
        }
        j["config"]["waves"] = waves_json;

        // Metadata section
        j["metadata"] = {{"dag_name", "distributed_dag"},           {"distributed", true},
                         {"repetitions", m_all_rep_results.size()}, {"master_seed", m_master_seed},
                         {"timestamp", std::time(nullptr)},         {"success", !m_execution_failed},
                         {"original_yaml_file", yaml_basename}};
        if (m_execution_failed) { j["metadata"]["error"] = m_last_error; }

        // Results section
        nlohmann::json results_arr = nlohmann::json::array();
        for (size_t rep = 0; rep < m_all_rep_results.size(); ++rep)
        {
            nlohmann::json rep_json;

            // Checkpoints array
            nlohmann::json checkpoints_arr = nlohmann::json::array();
            nlohmann::json rep_checkpoints = nlohmann::json::array();
            for (const auto &[name, result] : m_all_rep_results[rep])
            {
                const SketchNode *sa_ptr = find_sketch_node(name);
                bool is_ingest = (name.size() > 7 && name.substr(name.size() - 7) == "_ingest") || (sa_ptr && sa_ptr->operation == "ingest");
                if (is_ingest)
                {
                    nlohmann::json cp_json;
                    cp_json["sketch_name"] = get_target_sketch_name(name);
                    cp_json["items_processed"] = result.items_processed;
                    cp_json["throughput_mops"] = result.throughput_mops;
                    cp_json["query_throughput_mops"] = 0.0;
                    cp_json["memory_kb"] = result.memory_bytes / 1024;
                    cp_json["are"] = result.are;
                    cp_json["aae"] = result.aae;
                    cp_json["are_variance"] = result.are_variance;
                    cp_json["aae_variance"] = result.aae_variance;
                    rep_checkpoints.push_back(cp_json);
                }
            }
            checkpoints_arr.push_back(rep_checkpoints);
            rep_json["checkpoints"] = checkpoints_arr;

            // Structural operations array
            nlohmann::json structural_arr = nlohmann::json::array();
            nlohmann::json rep_structural = nlohmann::json::array();
            for (const auto &[name, result] : m_all_rep_results[rep])
            {
                const SketchNode *sa_ptr = find_sketch_node(name);
                bool is_structural = sa_ptr && (sa_ptr->operation == "expand" || sa_ptr->operation == "shrink" || sa_ptr->operation == "merge" || sa_ptr->operation == "split") &&
                                     !(name.size() > 7 && name.substr(name.size() - 7) == "_ingest");
                if (is_structural)
                {
                    nlohmann::json op_json;
                    op_json["sketch_name"] = name;
                    op_json["operation"] = sa_ptr->operation;
                    op_json["network_latency_s"] = result.network_latency_s;
                    op_json["operation_latency_s"] = result.operation_latency_s;
                    op_json["metrics_latency_s"] = result.metrics_latency_s;
                    op_json["memory_kb"] = result.memory_bytes / 1024;
                    op_json["are"] = result.are;
                    op_json["aae"] = result.aae;
                    op_json["are_variance"] = result.are_variance;
                    op_json["aae_variance"] = result.aae_variance;
                    rep_structural.push_back(op_json);
                }
            }
            structural_arr.push_back(rep_structural);
            rep_json["structural_operations"] = structural_arr;

            results_arr.push_back(rep_json);
        }
        j["results"] = results_arr;

        ofs << j.dump(2);
        ofs.close();

        std::cout << "[Coordinator] Results saved to " << output_file << std::endl;
    }

    std::string m_original_yaml_file;
    DistributedConfig m_config;
    std::map<std::string, DatasetConfig> m_dataset_configs;
    std::vector<SketchNode> m_sketch_assignments;
    std::vector<std::vector<std::string>> m_waves;
    std::map<std::string, std::unique_ptr<TCPClient>> m_worker_connections;
    std::map<std::string, uint32_t> m_sketch_id_map;
    std::map<std::string, OperationMetrics> m_operation_results;
    std::map<uint32_t, double> m_ground_truth_transfer_times;
    std::vector<std::map<std::string, OperationMetrics>> m_all_rep_results;   // One entry per repetition
    uint32_t m_sketch_id_counter = 1;
    bool m_execution_failed = false;
    std::string m_failed_sketch_name;
    std::string m_last_error;
};

}   // namespace distributed
