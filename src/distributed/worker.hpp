#pragma once

#include "frequency_summary/cms_compressible.hpp"
#include "frequency_summary/dynamic_sketch_wrapper.hpp"
#include "frequency_summary/elastic_sketch_wrapper.hpp"
#include "frequency_summary/frequency_summary.hpp"
#include "frequency_summary/geometric_sketch_wrapper.hpp"
#include "frequency_summary/resketchv2.hpp"
#include "common.hpp"

#include "distributed_types.hpp"
#include "message.hpp"
#include "tcp_socket.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace distributed
{

class Worker
{
public:
    Worker(const std::string &ip, uint16_t port) : m_server(ip, port), m_running(true)
    {
        // Verbose tracing is off unless RESKETCH_WORKER_VERBOSE is set.
        const char *v = std::getenv("RESKETCH_WORKER_VERBOSE");
        m_verbose = (v != nullptr && v[0] != '0' && v[0] != '\0');
        std::cout << "[Worker] Starting on " << ip << ":" << port << std::endl;
    }

    void run()
    {
        std::cout << "[Worker] Waiting for coordinator connection..." << std::endl;
        auto client_socket = m_server.accept();
        std::cout << "[Worker] Coordinator connected" << std::endl;

        while (m_running)
        {
            try
            {
                // Receive message using the shared helper
                auto msg = recv_message(client_socket);

                // Handle message
                handle_message(client_socket, msg);
            }
            catch (const std::exception &e)
            {
                std::cerr << "[Worker] Error: " << e.what() << std::endl;
                break;
            }
        }

        std::cout << "[Worker] Shutting down" << std::endl;
    }

private:
    void handle_message(TCPSocket &socket, const Message &msg)
    {
        switch (msg.type)
        {
        case MessageType::CREATE_SKETCH:
            handle_create_sketch(socket, msg.payload);
            break;
        case MessageType::INGEST_DATA:
            handle_ingest_data(socket, msg.payload);
            break;
        case MessageType::PERFORM_OPERATION:
            handle_perform_operation(socket, msg.payload);
            break;
        case MessageType::QUERY_ESTIMATE:
            handle_query_estimate(socket, msg.payload);
            break;
        case MessageType::SEND_SKETCH:
            handle_send_sketch(socket, msg.payload);
            break;
        case MessageType::REQUEST_SKETCH:
            handle_request_sketch(socket, msg.payload);
            break;
        case MessageType::REQUEST_GROUND_TRUTH:
            handle_ground_truth(socket, msg.payload, false);
            break;
        case MessageType::SEND_GROUND_TRUTH:
            handle_ground_truth(socket, msg.payload, true);
            break;
        case MessageType::SHUTDOWN:
            m_running = false;
            send_completion(socket, 0, true, "");
            break;
        default:
            std::cerr << "[Worker] Unknown message type: " << static_cast<uint32_t>(msg.type) << std::endl;
        }
    }

    std::tuple<uint64_t, double, double, double, double, uint32_t> compute_sketch_metrics(uint32_t sketch_id)
    {
        auto it = m_sketches.find(sketch_id);
        if (it == m_sketches.end()) { return {0, 0.0, 0.0, 0.0, 0.0, 0}; }

        uint64_t memory_bytes = it->second->get_max_memory_usage();
        double are = 0.0, aae = 0.0, are_variance = 0.0, aae_variance = 0.0;

        auto gt_it = m_ground_truths.find(sketch_id);
        if (gt_it != m_ground_truths.end() && !gt_it->second.empty())
        {
            auto metrics = calculate_sketch_metrics(*it->second, gt_it->second);
            are = metrics.are;
            aae = metrics.aae;
            are_variance = metrics.are_variance;
            aae_variance = metrics.aae_variance;
        }

        uint32_t width = get_sketch_width(it->second.get());

        return {memory_bytes, are, aae, are_variance, aae_variance, width};
    }

    // Extract width from a sketch
    static uint32_t get_sketch_width(const FrequencySummary *sketch)
    {
        if (sketch->get_sketch_type() == "resketch")
        {
            auto *resketch = dynamic_cast<const ReSketchV2 *>(sketch);
            if (resketch) { return resketch->get_width(); }
        }
        else if (sketch->get_sketch_type() == "dcms")
        {
            auto *dcms = dynamic_cast<const DynamicSketchWrapper *>(sketch);
            return dcms->get_width();
        }
        else if (sketch->get_sketch_type() == "gs")
        {
            auto *gs = dynamic_cast<const GeometricSketchWrapper *>(sketch);
            return gs->get_width();
        }
        else if (sketch->get_sketch_type() == "cms")
        {
            auto *cms = dynamic_cast<const CMSCompressible *>(sketch);
            return cms->get_width();
        }
        return 0;
    }

    // Message handlers for each message type
    void handle_create_sketch(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        auto p = CreateSketchPayload::deserialize(payload);
        std::cout << "[Worker] CREATE_SKETCH: id=" << p.sketch_id << " type=" << static_cast<uint32_t>(p.sketch_type) << " master_seed=" << p.master_seed
                  << " partition_seed=" << p.partition_seed << std::endl;

        try
        {
            std::unique_ptr<FrequencySummary> sketch;

            switch (p.sketch_type)
            {
            case SketchType::RESKETCH:
            {
                auto config = ReSketchConfig::deserialize(p.config_data);
                // Create ReSketchV2 with seeds for deterministic behavior
                std::vector<uint32_t> seeds;
                std::mt19937_64 rng(p.master_seed);
                for (uint32_t i = 0; i < config.depth; ++i) { seeds.push_back(rng()); }
                sketch = std::make_unique<ReSketchV2>(config.depth, config.width, seeds, config.kll_k, p.partition_seed);
                break;
            }
            case SketchType::ELASTIC:
            {
                auto config = ElasticSketchConfig::deserialize(p.config_data);
                // Use master_seed for deterministic hash functions
                sketch = std::make_unique<ElasticSketchWrapper>(config, p.master_seed);
                break;
            }
            case SketchType::CMS:
            {
                auto config = CountMinConfig::deserialize(p.config_data);
                // Set seed for deterministic hash functions
                config.seed = p.master_seed;
                sketch = std::make_unique<CMSCompressible>(config);
                break;
            }
            case SketchType::DCMS:
            {
                auto config = DynamicSketchConfig::deserialize(p.config_data);
                std::srand(p.master_seed);
                sketch = std::make_unique<DynamicSketchWrapper>(config);
                m_dcms_layer_widths[p.sketch_id] = {config.width};
                break;
            }
            case SketchType::GS:
            {
                auto config = GeometricSketchConfig::deserialize(p.config_data);
                sketch = std::make_unique<GeometricSketchWrapper>(config);
                m_gs_initial_widths[p.sketch_id] = config.width;
                break;
            }
            }

            uint64_t memory_bytes = sketch->get_max_memory_usage();
            uint32_t sketch_width = get_sketch_width(sketch.get());
            m_sketches[p.sketch_id] = std::move(sketch);
            m_ground_truths[p.sketch_id] = std::map<uint64_t, uint64_t>();   // Initialize ground truth
            send_completion(socket, p.sketch_id, true, "", memory_bytes, 0, 0, 0.0, 0.0, 0.0, 0.0, sketch_width);
        }
        catch (const std::exception &e)
        {
            send_completion(socket, p.sketch_id, false, e.what());
        }
    }

    void handle_ingest_data(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        auto p = IngestDataPayload::deserialize(payload);
        std::cout << "[Worker] INGEST_DATA: sketch=" << p.sketch_id << " offset=" << p.start_offset << " items=" << p.num_items << " type=" << p.dataset_type << std::endl;

        try
        {
            auto it = m_sketches.find(p.sketch_id);
            if (it == m_sketches.end()) { throw std::runtime_error("Sketch not found"); }

            // Load dataset using common.cpp load_dataset function
            std::vector<uint64_t> data;
            if (!p.dataset_type.empty())
            {
                // New format: use common.cpp load_dataset
                data = load_dataset(p.dataset_type, p.caida_path, p.stream_size, p.stream_diversity, p.zipf_param);
            }
            else if (!p.dataset_path.empty())
            {
                // Legacy format: read binary file
                data = load_binary_dataset(p.dataset_path);
            }
            else
            {
                throw std::runtime_error("No dataset specified in ingest payload");
            }

            // Timed: sketch updates only (ground truth built separately below)
            auto start_time = std::chrono::high_resolution_clock::now();
            uint64_t items_ingested = 0;
            uint64_t items_skipped = 0;

            uint64_t end_idx = std::min(p.start_offset + p.num_items, static_cast<uint64_t>(data.size()));
            for (uint64_t i = p.start_offset; i < end_idx; ++i)
            {
                // For ReSketchV2, check partition responsibility
                if (it->second->get_sketch_type() == "resketch")
                {
                    auto *resketch = dynamic_cast<ReSketchV2 *>(it->second.get());
                    if (resketch && !resketch->is_responsible_for(data[i]))
                    {
                        items_skipped++;
                        continue;   // Skip items not in our partition
                    }
                }
                it->second->update(data[i]);
                items_ingested++;
            }

            auto end_time = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(end_time - start_time).count();
            double throughput = (elapsed > 0) ? (items_ingested / elapsed / 1e6) : 0;

            // Metrics helper (includes ground truth building)
            auto metrics_start = std::chrono::high_resolution_clock::now();

            if (items_ingested >= 1000000)
            {
                std::cout << "[Worker]   Ingested " << items_ingested << " items"
                          << " (" << items_skipped << " skipped)"
                          << " throughput=" << throughput << " Mops"
                          << " memory=" << it->second->get_max_memory_usage() / 1024 << " KB" << std::endl;
            }

            for (uint64_t i = p.start_offset; i < end_idx; ++i)
            {
                if (it->second->get_sketch_type() == "resketch")
                {
                    auto *resketch = dynamic_cast<ReSketchV2 *>(it->second.get());
                    if (resketch && !resketch->is_responsible_for(data[i])) { continue; }
                }
                m_ground_truths[p.sketch_id][data[i]]++;
            }
            auto [mem, are, aae, arev, aaev, sketch_width] = compute_sketch_metrics(p.sketch_id);

            std::cout << "[Worker] INGEST complete: " << items_ingested << " items"
                      << " (" << items_skipped << " skipped)"
                      << " throughput=" << throughput << " Mops"
                      << " memory=" << mem / 1024 << " KB"
                      << " ARE=" << are << " AAE=" << aae << std::endl;

            auto metrics_end = std::chrono::high_resolution_clock::now();
            double metrics_latency_s = std::chrono::duration<double>(metrics_end - metrics_start).count();

            send_completion(socket, p.sketch_id, true, "", mem, throughput, items_ingested, are, aae, arev, aaev, sketch_width, 0.0, elapsed, metrics_latency_s);
        }
        catch (const std::exception &e)
        {
            send_completion(socket, p.sketch_id, false, e.what());
        }
    }

    void handle_perform_operation(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        PerformOperationPayload p;
        try
        {
            p = PerformOperationPayload::deserialize(payload);
            if (m_verbose)
            {
                std::cout << "[Worker] PERFORM_OPERATION: sketch=" << p.sketch_id << " op=" << static_cast<uint32_t>(p.operation) << " param1=" << p.param1
                          << " param2=" << p.param2 << " num_sources=" << p.source_sketch_ids.size() << std::endl;
            }

            // For merge operations, the target sketch doesn't exist yet
            if (p.operation != OperationType::MERGE)
            {
                auto it = m_sketches.find(p.sketch_id);
                if (it == m_sketches.end()) { throw std::runtime_error("Sketch not found"); }
            }

            // Measure operation latency
            auto op_start = std::chrono::high_resolution_clock::now();

            switch (p.operation)
            {
            case OperationType::EXPAND:
                handle_expand(p.sketch_id, p.param1);
                break;
            case OperationType::SHRINK:
                handle_shrink(p.sketch_id, p.param1);
                break;
            case OperationType::MERGE:
                handle_merge(p.sketch_id, p.source_sketch_ids, p.param1);
                break;
            case OperationType::SPLIT:
                handle_split(p.sketch_id, p.param1, p.param2, p.source_sketch_ids);
                break;
            }

            auto op_end = std::chrono::high_resolution_clock::now();
            double operation_latency_s = std::chrono::duration<double>(op_end - op_start).count();

            // Split produces two new sketches: report real metrics for BOTH halves.
            if (p.operation == OperationType::SPLIT)
            {
                uint32_t new_id1 = p.source_sketch_ids[0];
                uint32_t new_id2 = p.source_sketch_ids[1];

                auto metrics_start = std::chrono::high_resolution_clock::now();
                split_ground_truths(p.sketch_id, new_id1, new_id2);
                auto [mem1, are1, aae1, arev1, aaev1, w1] = compute_sketch_metrics(new_id1);
                auto [mem2, are2, aae2, arev2, aaev2, w2] = compute_sketch_metrics(new_id2);
                auto metrics_end = std::chrono::high_resolution_clock::now();
                double metrics_latency_s = std::chrono::duration<double>(metrics_end - metrics_start).count();

                OperationCompletePayload op;
                op.sketch_id = p.sketch_id;
                op.success = true;
                op.memory_bytes = mem1;
                op.are = are1;
                op.aae = aae1;
                op.are_variance = arev1;
                op.aae_variance = aaev1;
                op.sketch_width = w1;
                op.operation_latency_s = operation_latency_s;
                op.metrics_latency_s = metrics_latency_s;
                op.sibling_memory_bytes = mem2;
                op.sibling_are = are2;
                op.sibling_aae = aae2;
                op.sibling_are_variance = arev2;
                op.sibling_aae_variance = aaev2;
                op.sibling_width = w2;

                Message msg;
                msg.type = MessageType::OPERATION_COMPLETE;
                msg.payload = op.serialize();
                socket.send_all(msg.serialize());
                return;
            }

            // Non-split
            auto metrics_start = std::chrono::high_resolution_clock::now();
            if (p.operation == OperationType::MERGE) { merge_ground_truths(p.sketch_id, p.source_sketch_ids); }
            auto [mem, are, aae, arev, aaev, sketch_width] = compute_sketch_metrics(p.sketch_id);
            auto metrics_end = std::chrono::high_resolution_clock::now();
            double metrics_latency_s = std::chrono::duration<double>(metrics_end - metrics_start).count();
            send_completion(socket, p.sketch_id, true, "", mem, 0, 0, are, aae, arev, aaev, sketch_width, 0.0, operation_latency_s, metrics_latency_s);
        }
        catch (const std::exception &e)
        {
            std::cerr << "[Worker] PERFORM_OPERATION error: " << e.what() << std::endl;
            send_completion(socket, p.sketch_id, false, e.what());
        }
    }

    void handle_query_estimate(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        auto p = QueryEstimatePayload::deserialize(payload);

        try
        {
            auto it = m_sketches.find(p.sketch_id);
            if (it == m_sketches.end()) { throw std::runtime_error("Sketch not found"); }

            double estimate = it->second->estimate(p.item);

            QueryResultPayload result;
            result.sketch_id = p.sketch_id;
            result.estimate = estimate;

            Message msg;
            msg.type = MessageType::QUERY_RESULT;
            msg.payload = result.serialize();

            auto serialized = msg.serialize();
            socket.send_all(serialized);
        }
        catch (const std::exception &e)
        {
            std::cerr << "[Worker] Query error: " << e.what() << std::endl;
        }
    }

    void handle_send_sketch(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        auto p = SendSketchPayload::deserialize(payload);
        std::cout << "[Worker] SEND_SKETCH: id=" << p.sketch_id << " type=" << static_cast<uint32_t>(p.sketch_type) << " data_size=" << p.sketch_data.size() << std::endl;

        try
        {
            std::unique_ptr<FrequencySummary> sketch;

            switch (p.sketch_type)
            {
            case SketchType::RESKETCH:
                sketch = ReSketchV2::deserialize(p.sketch_data);
                break;
            case SketchType::ELASTIC:
                sketch = ElasticSketchWrapper::deserialize(p.sketch_data);
                break;
            case SketchType::CMS:
                sketch = CMSCompressible::deserialize(p.sketch_data);
                break;
            case SketchType::DCMS:
            case SketchType::GS:
                throw std::domain_error("Sketch state transfer is unsupported for DCMS/GS");
            }

            std::cout << "[Worker] Storing sketch " << p.sketch_id << " in map" << std::endl;
            m_sketches[p.sketch_id] = std::move(sketch);
            m_ground_truths[p.sketch_id].clear();
            std::cout << "[Worker] Sketch map now contains " << m_sketches.size() << " sketches: ";
            for (const auto &[id, _] : m_sketches) { std::cout << id << " "; }
            std::cout << std::endl;

            send_completion(socket, p.sketch_id, true, "");
        }
        catch (const std::exception &e)
        {
            std::cerr << "[Worker] SEND_SKETCH error: " << e.what() << std::endl;
            send_completion(socket, p.sketch_id, false, e.what());
        }
    }

    void handle_request_sketch(TCPSocket &socket, const std::vector<uint8_t> &payload)
    {
        RequestSketchPayload p = RequestSketchPayload::deserialize(payload);
        std::cout << "[Worker] REQUEST_SKETCH: id=" << p.sketch_id << std::endl;

        try
        {
            auto it = m_sketches.find(p.sketch_id);
            if (it == m_sketches.end()) { throw std::runtime_error("Sketch not found"); }

            SendSketchPayload send_p;
            send_p.sketch_id = p.sketch_id;
            send_p.sketch_type = string_to_sketch_type(it->second->get_sketch_type());
            if (send_p.sketch_type == SketchType::DCMS || send_p.sketch_type == SketchType::GS) { throw std::domain_error("Sketch state transfer is unsupported for DCMS/GS"); }
            send_p.sketch_data = it->second->serialize();

            std::cout << "[Worker] Sending sketch " << p.sketch_id << " (" << send_p.sketch_data.size() << " bytes)" << std::endl;

            Message msg;
            msg.type = MessageType::SEND_SKETCH;
            msg.payload = send_p.serialize();

            auto serialized = msg.serialize();
            socket.send_all(serialized);
        }
        catch (const std::exception &e)
        {
            std::cerr << "[Worker] Request sketch error: " << e.what() << std::endl;
            send_completion(socket, p.sketch_id, false, e.what());
        }
    }

    void handle_ground_truth(TCPSocket &socket, const std::vector<uint8_t> &payload, bool receive)
    {
        ByteReader reader(payload);
        uint32_t id = reader.read<uint32_t>();
        try
        {
            if (receive)
            {
                uint64_t count = reader.read<uint64_t>();
                std::map<uint64_t, uint64_t> truth;
                for (uint64_t i = 0; i < count; ++i)
                {
                    uint64_t item = reader.read<uint64_t>();
                    truth[item] = reader.read<uint64_t>();
                }
                m_ground_truths[id] = std::move(truth);
                send_completion(socket, id, true, "");
            }
            else
            {
                const auto &truth = m_ground_truths.at(id);
                ByteWriter writer;
                writer.write(id);
                writer.write(static_cast<uint64_t>(truth.size()));
                for (const auto &[item, frequency] : truth)
                {
                    writer.write(item);
                    writer.write(frequency);
                }
                Message response{MessageType::SEND_GROUND_TRUTH, writer.finish()};
                socket.send_all(response.serialize());
            }
        }
        catch (const std::exception &e)
        {
            send_completion(socket, id, false, e.what());
        }
    }

    void handle_expand(uint32_t sketch_id, uint32_t new_width_or_budget)
    {
        auto *sketch = m_sketches.at(sketch_id).get();
        if (sketch->get_sketch_type() == "resketch")
        {
            auto *resketch = dynamic_cast<ReSketchV2 *>(sketch);
            resketch->expand(new_width_or_budget);
        }
        else if (sketch->get_sketch_type() == "elastic")
        {
            auto *elastic = dynamic_cast<ElasticSketchWrapper *>(sketch);
            while (true)
            {
                uint32_t next_heavy_bucket_num = elastic->get_heavy_bucket_num() * 2;
                uint32_t bucket_size_bytes = elastic->get_entries_per_bucket() * 2 * sizeof(uint32_t);
                uint64_t next_memory = static_cast<uint64_t>(next_heavy_bucket_num) * bucket_size_bytes + elastic->get_light_memory();
                if (next_memory <= new_width_or_budget) { elastic->expand_heavy(); }
                else
                {
                    break;
                }
            }
        }
        else if (sketch->get_sketch_type() == "dcms")
        {
            auto *dcms = dynamic_cast<DynamicSketchWrapper *>(sketch);
            uint32_t width = DynamicSketchWrapper::calculate_max_width(new_width_or_budget, dcms->get_depth());
            if (width > dcms->get_width())
            {
                uint32_t added = width - dcms->get_width();
                auto &layers = m_dcms_layer_widths.at(sketch_id);
                if (added > layers.back())
                {
                    dcms->expand(width);
                    layers.push_back(added);
                }
            }
        }
        else if (sketch->get_sketch_type() == "gs")
        {
            auto *gs = dynamic_cast<GeometricSketchWrapper *>(sketch);
            uint32_t width = GeometricSketchWrapper::calculate_max_width(new_width_or_budget, gs->get_depth());
            if (width > gs->get_width()) { gs->expand(width); }
        }
        else if (sketch->get_sketch_type() == "cms")
        {
            // CMS expand is a no-op
            std::cout << "[Worker] CMS expand is a no-op" << std::endl;
        }
    }

    void handle_shrink(uint32_t sketch_id, uint32_t new_width_or_budget)
    {
        auto *sketch = m_sketches.at(sketch_id).get();
        if (sketch->get_sketch_type() == "resketch")
        {
            auto *resketch = dynamic_cast<ReSketchV2 *>(sketch);
            resketch->shrink(new_width_or_budget);
        }
        else if (sketch->get_sketch_type() == "elastic")
        {
            auto *elastic = dynamic_cast<ElasticSketchWrapper *>(sketch);
            while (elastic->get_max_memory_usage() > new_width_or_budget)
            {
                if (!elastic->compress_heavy()) { break; }
            }
        }
        else if (sketch->get_sketch_type() == "dcms")
        {
            auto *dcms = dynamic_cast<DynamicSketchWrapper *>(sketch);
            auto &layers = m_dcms_layer_widths.at(sketch_id);
            if (new_width_or_budget < layers.front()) { throw std::domain_error("DCMS cannot shrink below its initial allocation"); }
            uint32_t remaining = dcms->get_width();
            size_t layer_count = layers.size();
            while (layer_count > 1 && remaining > new_width_or_budget)
            {
                if (layers[layer_count - 1] % layers[layer_count - 2] != 0) { throw std::domain_error("DCMS can fold back only divisible layer widths"); }
                remaining -= layers[--layer_count];
            }
            if (remaining != new_width_or_budget) { throw std::domain_error("DCMS cannot remove its initial layer or part of a layer"); }
            dcms->shrink(new_width_or_budget);
            layers.resize(layer_count);
        }
        else if (sketch->get_sketch_type() == "gs")
        {
            auto *gs = dynamic_cast<GeometricSketchWrapper *>(sketch);
            if (new_width_or_budget < m_gs_initial_widths.at(sketch_id)) { throw std::domain_error("GS cannot undo its initial allocation"); }
            gs->shrink(new_width_or_budget);
        }
        else if (sketch->get_sketch_type() == "cms")
        {
            auto *cms = dynamic_cast<CMSCompressible *>(sketch);
            cms->shrink(new_width_or_budget);
        }
    }

    void handle_merge(uint32_t target_id, const std::vector<uint32_t> &source_ids, uint32_t target_budget_bytes)
    {
        if (m_verbose)
        {
            std::cout << "[Worker] MERGE: target=" << target_id << " sources=[";
            for (size_t i = 0; i < source_ids.size(); ++i)
            {
                std::cout << source_ids[i];
                if (i < source_ids.size() - 1) std::cout << ",";
            }
            std::cout << "]" << std::endl;

            std::cout << "[Worker] Current sketch map contains " << m_sketches.size() << " sketches: ";
            for (const auto &[id, _] : m_sketches) { std::cout << id << " "; }
            std::cout << std::endl;
        }

        if (source_ids.size() != 2)
        {
            std::cerr << "[Worker] MERGE ERROR: Expected 2 sources, got " << source_ids.size() << std::endl;
            throw std::runtime_error("Merge requires exactly 2 sources");
        }

        auto it1 = m_sketches.find(source_ids[0]);
        if (it1 == m_sketches.end())
        {
            std::cerr << "[Worker] MERGE ERROR: source " << source_ids[0] << " not found" << std::endl;
            throw std::runtime_error("Source sketch " + std::to_string(source_ids[0]) + " not found");
        }

        auto it2 = m_sketches.find(source_ids[1]);
        if (it2 == m_sketches.end())
        {
            std::cerr << "[Worker] MERGE ERROR: source " << source_ids[1] << " not found" << std::endl;
            throw std::runtime_error("Source sketch " + std::to_string(source_ids[1]) + " not found");
        }

        // Verify both sketches have the same type
        if (it1->second->get_sketch_type() != it2->second->get_sketch_type())
        {
            std::cerr << "[Worker] MERGE ERROR: Cannot merge sketches of different types: " << it1->second->get_sketch_type() << " vs " << it2->second->get_sketch_type()
                      << std::endl;
            throw std::runtime_error("Cannot merge sketches of different types");
        }

        std::unique_ptr<FrequencySummary> merged;

        try
        {
            if (it1->second->get_sketch_type() == "resketch")
            {
                auto *s1 = dynamic_cast<ReSketchV2 *>(it1->second.get());
                auto *s2 = dynamic_cast<ReSketchV2 *>(it2->second.get());
                auto resketch_merged = std::make_unique<ReSketchV2>(ReSketchV2::merge(*s1, *s2));
                if (target_budget_bytes > 0)
                {
                    uint32_t target_width = ReSketchV2::calculate_max_width(target_budget_bytes, resketch_merged->get_depth(), resketch_merged->get_kll_config().k);
                    if (resketch_merged->get_width() > target_width) { resketch_merged->shrink(target_width); }
                    else if (resketch_merged->get_width() < target_width) { resketch_merged->expand(target_width); }
                }
                merged = std::move(resketch_merged);
            }
            else if (it1->second->get_sketch_type() == "elastic")
            {
                auto *s1 = dynamic_cast<ElasticSketchWrapper *>(it1->second.get());
                auto *s2 = dynamic_cast<ElasticSketchWrapper *>(it2->second.get());
                auto elastic_merged = std::make_unique<ElasticSketchWrapper>(ElasticSketchWrapper::merge(*s1, *s2));
                if (target_budget_bytes > 0)
                {
                    while (elastic_merged->get_max_memory_usage() > target_budget_bytes)
                    {
                        if (!elastic_merged->compress_heavy()) { break; }
                    }
                    while (true)
                    {
                        uint32_t next_heavy_bucket_num = elastic_merged->get_heavy_bucket_num() * 2;
                        uint32_t bucket_size_bytes = elastic_merged->get_entries_per_bucket() * 2 * sizeof(uint32_t);
                        uint64_t next_memory = static_cast<uint64_t>(next_heavy_bucket_num) * bucket_size_bytes + elastic_merged->get_light_memory();
                        if (next_memory <= target_budget_bytes) { elastic_merged->expand_heavy(); }
                        else
                        {
                            break;
                        }
                    }
                }
                merged = std::move(elastic_merged);
            }
            else if (it1->second->get_sketch_type() == "cms")
            {
                auto *s1 = dynamic_cast<CMSCompressible *>(it1->second.get());
                auto *s2 = dynamic_cast<CMSCompressible *>(it2->second.get());
                auto cms_merged = std::make_unique<CMSCompressible>(s1->clone_empty());
                cms_merged->merge(*s1);
                cms_merged->merge(*s2);
                if (target_budget_bytes > 0)
                {
                    uint32_t target_width = CMSCompressible::calculate_max_width(target_budget_bytes, cms_merged->get_depth());
                    if (cms_merged->get_width() > target_width) { cms_merged->shrink(target_width); }
                }
                merged = std::move(cms_merged);
            }
            else
            {
                std::cerr << "[Worker] MERGE ERROR: Unknown sketch type or unsupported merge" << std::endl;
                throw std::runtime_error("Unknown sketch type or unsupported merge");
            }
        }
        catch (const std::exception &e)
        {
            std::cerr << "[Worker] MERGE EXCEPTION: " << e.what() << std::endl;
            throw;
        }

        m_sketches[target_id] = std::move(merged);

        std::cout << "[Worker] Removing source sketches..." << std::endl;
        // Remove source sketches
        m_sketches.erase(source_ids[0]);
        m_sketches.erase(source_ids[1]);

        if (m_verbose) { std::cout << "[Worker] Merge complete. Sketch map now contains " << m_sketches.size() << " sketches" << std::endl; }
    }

    void merge_ground_truths(uint32_t target_id, const std::vector<uint32_t> &source_ids)
    {
        m_ground_truths[target_id] = std::map<uint64_t, uint64_t>();
        for (uint32_t source_id : source_ids)
        {
            if (m_ground_truths.find(source_id) != m_ground_truths.end())
            {
                for (const auto &[item, freq] : m_ground_truths[source_id]) { m_ground_truths[target_id][item] += freq; }
            }
        }
        m_ground_truths.erase(source_ids[0]);
        m_ground_truths.erase(source_ids[1]);
    }

    void handle_split(uint32_t source_id, uint32_t width1, uint32_t width2, const std::vector<uint32_t> &new_ids)
    {
        auto it = m_sketches.find(source_id);
        if (it == m_sketches.end()) { throw std::runtime_error("Source sketch not found"); }

        if (it->second->get_sketch_type() != "resketch") { throw std::runtime_error("Only ReSketchV2 supports split"); }

        auto *resketch = dynamic_cast<ReSketchV2 *>(it->second.get());
        auto [s1, s2] = ReSketchV2::split(*resketch, width1, width2);

        // Use IDs provided by coordinator
        if (new_ids.size() != 2) { throw std::runtime_error("Split requires exactly 2 new IDs"); }
        uint32_t new_id1 = new_ids[0];
        uint32_t new_id2 = new_ids[1];

        m_sketches[new_id1] = std::make_unique<ReSketchV2>(std::move(s1));
        m_sketches[new_id2] = std::make_unique<ReSketchV2>(std::move(s2));

        // Remove source sketch
        m_sketches.erase(source_id);
    }

    void split_ground_truths(uint32_t source_id, uint32_t new_id1, uint32_t new_id2)
    {
        m_ground_truths[new_id1] = std::map<uint64_t, uint64_t>();
        m_ground_truths[new_id2] = std::map<uint64_t, uint64_t>();

        if (m_ground_truths.find(source_id) != m_ground_truths.end())
        {
            auto *resketch_dest1 = dynamic_cast<ReSketchV2 *>(m_sketches[new_id1].get());
            if (resketch_dest1)
            {
                for (const auto &[item, freq] : m_ground_truths[source_id])
                {
                    if (resketch_dest1->is_responsible_for(item)) { m_ground_truths[new_id1][item] = freq; }
                    else
                    {
                        m_ground_truths[new_id2][item] = freq;
                    }
                }
            }
            else
            {
                m_ground_truths[new_id1] = m_ground_truths[source_id];
            }
        }
        m_ground_truths.erase(source_id);
    }

    void send_completion(
        TCPSocket &socket, uint32_t sketch_id, bool success, const std::string &error_msg, uint64_t memory_bytes = 0, double throughput_mops = 0, uint64_t items_processed = 0,
        double are = 0.0, double aae = 0.0, double are_variance = 0.0, double aae_variance = 0.0, uint32_t sketch_width = 0, double network_latency_s = 0.0,
        double operation_latency_s = 0.0, double metrics_latency_s = 0.0)
    {
        OperationCompletePayload p;
        p.sketch_id = sketch_id;
        p.success = success;
        p.error_message = error_msg;
        p.memory_bytes = memory_bytes;
        p.throughput_mops = throughput_mops;
        p.items_processed = items_processed;
        p.are = are;
        p.aae = aae;
        p.are_variance = are_variance;
        p.aae_variance = aae_variance;
        p.sketch_width = sketch_width;
        p.network_latency_s = network_latency_s;
        p.operation_latency_s = operation_latency_s;
        p.metrics_latency_s = metrics_latency_s;

        Message msg;
        msg.type = MessageType::OPERATION_COMPLETE;
        msg.payload = p.serialize();

        auto serialized = msg.serialize();
        socket.send_all(serialized);
    }

    // Legacy binary dataset loader (for backward compatibility)
    std::vector<uint64_t> load_binary_dataset(const std::string &path)
    {
        std::vector<uint64_t> data;
        std::ifstream file(path, std::ios::binary);

        if (!file) { throw std::runtime_error("Cannot open dataset: " + path); }

        // Read all uint64_t values
        uint64_t value;
        while (file.read(reinterpret_cast<char *>(&value), sizeof(value))) { data.push_back(value); }

        return data;
    }

    TCPServer m_server;
    std::map<uint32_t, std::unique_ptr<FrequencySummary>> m_sketches;
    std::map<uint32_t, std::vector<uint32_t>> m_dcms_layer_widths;
    std::map<uint32_t, uint32_t> m_gs_initial_widths;
    std::map<uint32_t, std::map<uint64_t, uint64_t>> m_ground_truths;   // sketch_id -> (item -> frequency)
    bool m_running;
    bool m_verbose = false;   // Gate noisy per-operation tracing
};

}   // namespace distributed
