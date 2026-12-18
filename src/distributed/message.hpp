#pragma once

#include "byte_stream.hpp"
#include "tcp_socket.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace distributed
{

enum class MessageType : uint32_t
{
    // Coordinator -> Worker
    CREATE_SKETCH = 1,
    INGEST_DATA = 2,
    PERFORM_OPERATION = 3,
    QUERY_ESTIMATE = 4,
    SHUTDOWN = 5,

    // Worker -> Coordinator
    NODE_READY = 10,
    OPERATION_COMPLETE = 11,
    QUERY_RESULT = 12,
    METRICS_REPORT = 13,
    ERROR = 14,

    // Worker -> Worker
    SEND_SKETCH = 20,
    REQUEST_SKETCH = 21,
    REQUEST_GROUND_TRUTH = 22,
    SEND_GROUND_TRUTH = 23,
};

enum class SketchType : uint32_t
{
    RESKETCH = 0,
    ELASTIC = 1,
    CMS = 2,
    DCMS = 3,
    GS = 4,
};

enum class OperationType : uint32_t
{
    EXPAND = 0,
    SHRINK = 1,
    MERGE = 2,
    SPLIT = 3,
};

inline SketchType string_to_sketch_type(const std::string &type)
{
    if (type == "resketch") return SketchType::RESKETCH;
    if (type == "elastic") return SketchType::ELASTIC;
    if (type == "cms") return SketchType::CMS;
    if (type == "dcms") return SketchType::DCMS;
    if (type == "gs") return SketchType::GS;
    throw std::runtime_error("Unknown sketch type: " + type);
}

// Base message structure
struct Message
{
    MessageType type;
    std::vector<uint8_t> payload;

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(static_cast<uint32_t>(type));
        w.write(static_cast<uint32_t>(payload.size()));
        if (!payload.empty())
        {
            auto buf = w.finish();
            buf.insert(buf.end(), payload.begin(), payload.end());
            return buf;
        }
        return w.finish();
    }

    static Message deserialize(const std::vector<uint8_t> &data)
    {
        if (data.size() < 8) { throw std::runtime_error("Message too short"); }

        ByteReader r(data);
        Message msg;
        msg.type = static_cast<MessageType>(r.read<uint32_t>());
        uint32_t payload_size = r.read<uint32_t>();

        if (data.size() < 8 + payload_size) { throw std::runtime_error("Message payload incomplete"); }

        msg.payload.resize(payload_size);
        if (payload_size > 0) { std::memcpy(msg.payload.data(), data.data() + 8, payload_size); }

        return msg;
    }
};

// Helpers to send/receive messages through TCPSocket or TCPClient.
inline Message recv_message(TCPSocket &socket)
{
    auto header = socket.recv_all(8);
    ByteReader hr(header);
    uint32_t type_val = hr.read<uint32_t>();
    uint32_t payload_size = hr.read<uint32_t>();

    Message msg;
    msg.type = static_cast<MessageType>(type_val);
    if (payload_size > 0) { msg.payload = socket.recv_all(payload_size); }
    return msg;
}

inline Message recv_message(TCPClient *client)
{
    auto header = client->recv(8);
    ByteReader hr(header);
    uint32_t type_val = hr.read<uint32_t>();
    uint32_t payload_size = hr.read<uint32_t>();

    Message msg;
    msg.type = static_cast<MessageType>(type_val);
    if (payload_size > 0) { msg.payload = client->recv(payload_size); }
    return msg;
}

inline void send_message(TCPClient *client, const Message &msg) { client->send(msg.serialize()); }

// CREATE_SKETCH message payload
struct CreateSketchPayload
{
    uint32_t sketch_id;
    SketchType sketch_type;
    std::vector<uint8_t> config_data;   // Serialized sketch config
    uint32_t master_seed;               // Seed for deterministic hash functions
    uint32_t partition_seed;            // Seed for partition hash (ReSketchV2 only)

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(static_cast<uint32_t>(sketch_type));
        w.write_bytes(config_data);
        w.write(master_seed);
        w.write(partition_seed);
        return w.finish();
    }

    static CreateSketchPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        CreateSketchPayload p;
        p.sketch_id = r.read<uint32_t>();
        p.sketch_type = static_cast<SketchType>(r.read<uint32_t>());
        p.config_data = r.read_bytes();
        p.master_seed = r.read<uint32_t>();
        p.partition_seed = r.read<uint32_t>();
        return p;
    }
};

// INGEST_DATA message payload
struct IngestDataPayload
{
    uint32_t sketch_id;
    uint64_t start_offset;
    uint64_t num_items;
    std::string dataset_path;   // Legacy: for binary files

    // Fields for common.cpp load_dataset support
    std::string dataset_type;    // "caida", "caida_full", "zipf"
    std::string caida_path;      // Path for CAIDA datasets
    uint64_t stream_size;        // Total stream size for zipf
    uint64_t stream_diversity;   // Diversity for zipf
    double zipf_param;           // Zipf parameter

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(start_offset);
        w.write(num_items);
        w.write_string(dataset_path);
        w.write_string(dataset_type);
        w.write_string(caida_path);
        w.write(stream_size);
        w.write(stream_diversity);
        w.write(zipf_param);
        return w.finish();
    }

    static IngestDataPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        IngestDataPayload p;
        p.sketch_id = r.read<uint32_t>();
        p.start_offset = r.read<uint64_t>();
        p.num_items = r.read<uint64_t>();
        p.dataset_path = r.read_string();
        p.dataset_type = r.read_string();
        p.caida_path = r.read_string();
        p.stream_size = r.read<uint64_t>();
        p.stream_diversity = r.read<uint64_t>();
        p.zipf_param = r.read<double>();
        return p;
    }
};

// PERFORM_OPERATION message payload
struct PerformOperationPayload
{
    uint32_t sketch_id;
    OperationType operation;
    uint32_t param1 = 0;                       // e.g., new_width for expand/shrink
    uint32_t param2 = 0;                       // e.g., second width for split
    std::vector<uint32_t> source_sketch_ids;   // For merge

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(static_cast<uint32_t>(operation));
        w.write(param1);
        w.write(param2);
        w.write_u32_vec(source_sketch_ids);
        return w.finish();
    }

    static PerformOperationPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        PerformOperationPayload p;
        p.sketch_id = r.read<uint32_t>();
        p.operation = static_cast<OperationType>(r.read<uint32_t>());
        p.param1 = r.read<uint32_t>();
        p.param2 = r.read<uint32_t>();
        p.source_sketch_ids = r.read_u32_vec();
        return p;
    }
};

// QUERY_ESTIMATE message payload
struct QueryEstimatePayload
{
    uint32_t sketch_id;
    uint64_t item;

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(item);
        return w.finish();
    }

    static QueryEstimatePayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        QueryEstimatePayload p;
        p.sketch_id = r.read<uint32_t>();
        p.item = r.read<uint64_t>();
        return p;
    }
};

// QUERY_RESULT message payload
struct QueryResultPayload
{
    uint32_t sketch_id;
    double estimate;

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(estimate);
        return w.finish();
    }

    static QueryResultPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        QueryResultPayload p;
        p.sketch_id = r.read<uint32_t>();
        p.estimate = r.read<double>();
        return p;
    }
};

// REQUEST_SKETCH message payload
struct RequestSketchPayload
{
    uint32_t sketch_id;

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        return w.finish();
    }

    static RequestSketchPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        RequestSketchPayload p;
        p.sketch_id = r.read<uint32_t>();
        return p;
    }
};

// OPERATION_COMPLETE message payload
struct OperationCompletePayload
{
    uint32_t sketch_id;
    bool success;
    std::string error_message;
    uint64_t memory_bytes;        // Current memory usage
    double throughput_mops;       // Million operations per second
    uint64_t items_processed;     // Total items processed
    double are;                   // Average Relative Error
    double aae;                   // Average Absolute Error
    double are_variance;          // Variance of ARE
    double aae_variance;          // Variance of AAE
    uint32_t sketch_width;        // Actual width of the sketch (for ReSketch)
    double network_latency_s;     // Network transfer time (for cross-worker operations)
    double operation_latency_s;   // Actual operation execution time
    double metrics_latency_s;     // Ground-truth/metrics computation time

    // Sibling metrics (for split: the second resulting sketch). Zero for all other operations.
    uint64_t sibling_memory_bytes = 0;
    double sibling_are = 0.0;
    double sibling_aae = 0.0;
    double sibling_are_variance = 0.0;
    double sibling_aae_variance = 0.0;
    uint32_t sibling_width = 0;

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write_bool(success);
        w.write_string(error_message);
        w.write(memory_bytes);
        w.write(throughput_mops);
        w.write(items_processed);
        w.write(are);
        w.write(aae);
        w.write(are_variance);
        w.write(aae_variance);
        w.write(sketch_width);
        w.write(network_latency_s);
        w.write(operation_latency_s);
        w.write(metrics_latency_s);
        w.write(sibling_memory_bytes);
        w.write(sibling_are);
        w.write(sibling_aae);
        w.write(sibling_are_variance);
        w.write(sibling_aae_variance);
        w.write(sibling_width);
        return w.finish();
    }

    static OperationCompletePayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        OperationCompletePayload p;
        p.sketch_id = r.read<uint32_t>();
        p.success = r.read_bool();
        p.error_message = r.read_string();
        p.memory_bytes = r.read<uint64_t>();
        p.throughput_mops = r.read<double>();
        p.items_processed = r.read<uint64_t>();
        p.are = r.read<double>();
        p.aae = r.read<double>();
        p.are_variance = r.read<double>();
        p.aae_variance = r.read<double>();
        p.sketch_width = r.read<uint32_t>();
        p.network_latency_s = r.read<double>();
        p.operation_latency_s = r.read<double>();
        p.metrics_latency_s = r.read<double>();
        p.sibling_memory_bytes = r.read<uint64_t>();
        p.sibling_are = r.read<double>();
        p.sibling_aae = r.read<double>();
        p.sibling_are_variance = r.read<double>();
        p.sibling_aae_variance = r.read<double>();
        p.sibling_width = r.read<uint32_t>();
        return p;
    }
};

// SEND_SKETCH message payload (worker-to-worker)
struct SendSketchPayload
{
    uint32_t sketch_id;
    SketchType sketch_type;
    std::vector<uint8_t> sketch_data;   // Serialized sketch

    std::vector<uint8_t> serialize() const
    {
        ByteWriter w;
        w.write(sketch_id);
        w.write(static_cast<uint32_t>(sketch_type));
        w.write_bytes(sketch_data);
        return w.finish();
    }

    static SendSketchPayload deserialize(const std::vector<uint8_t> &data)
    {
        ByteReader r(data);
        SendSketchPayload p;
        p.sketch_id = r.read<uint32_t>();
        p.sketch_type = static_cast<SketchType>(r.read<uint32_t>());
        p.sketch_data = r.read_bytes();
        return p;
    }
};

}   // namespace distributed
