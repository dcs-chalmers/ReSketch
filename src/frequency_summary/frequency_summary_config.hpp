#pragma once

#include "utils/ConfigParser.hpp"
#include "utils/ConfigPrinter.hpp"

#include "distributed/byte_stream.hpp"

#include <cstring>
#include <string>
#include <tuple>
#include <vector>

struct CountMinConfig
{
    uint32_t width;
    uint32_t depth;
    float epsilon;
    float delta;
    std::string calculate_from;
    uint64_t seed = 0;

    static void add_params_to_config_parser(CountMinConfig &c, ConfigParser &p)
    {
        p.AddParameter(new UnsignedInt32Parameter("countmin.width", "1024", &c.width, false, "Width of CM sketch"));
        p.AddParameter(new UnsignedInt32Parameter("countmin.depth", "8", &c.depth, false, "Depth of CM sketch"));
        p.AddParameter(new FloatParameter("countmin.epsilon", "0.01", &c.epsilon, false, "Epsilon for CM sketch"));
        p.AddParameter(new FloatParameter("countmin.delta", "0.01", &c.delta, false, "Delta for CM sketch"));
        p.AddParameter(new StringParameter("countmin.calculate_from", "WIDTH_DEPTH", &c.calculate_from, false, "Calculate from WIDTH_DEPTH or EPSILON_DELTA"));
        p.AddParameter(new UnsignedInt64Parameter("countmin.seed", "0", &c.seed, false, "Seed for hash functions (0 = random, non-zero = deterministic for merge)"));
    }
    auto to_tuple() const { return std::make_tuple("width", width, "depth", depth, "epsilon", epsilon, "delta", delta, "calculate_from", calculate_from, "seed", seed); }
    friend std::ostream &operator<<(std::ostream &os, const CountMinConfig &c)
    {
        ConfigPrinter<CountMinConfig>::print(os, c);
        return os;
    }

    std::vector<uint8_t> serialize() const
    {
        distributed::ByteWriter w;
        w.write(width);
        w.write(depth);
        w.write(epsilon);
        w.write(delta);
        w.write_string(calculate_from);
        w.write(seed);
        return w.finish();
    }

    static CountMinConfig deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);
        CountMinConfig c;
        c.width = r.read<uint32_t>();
        c.depth = r.read<uint32_t>();
        c.epsilon = r.read<float>();
        c.delta = r.read<float>();
        c.calculate_from = r.read_string();
        c.seed = r.read<uint64_t>();
        return c;
    }
};

struct ReSketchConfig
{
    uint32_t width;
    uint32_t depth;
    uint32_t kll_k;
    static void add_params_to_config_parser(ReSketchConfig &c, ConfigParser &p)
    {
        p.AddParameter(new UnsignedInt32Parameter("resketch.width", "64", &c.width, false, "Initial width of ReSketch"));
        p.AddParameter(new UnsignedInt32Parameter("resketch.depth", "4", &c.depth, false, "Depth of ReSketch"));
        p.AddParameter(new UnsignedInt32Parameter("resketch.kll_k", "10", &c.kll_k, false, "K for inner KLL sketches"));
    }
    auto to_tuple() const { return std::make_tuple("width", width, "depth", depth, "kll_k", kll_k); }
    friend std::ostream &operator<<(std::ostream &os, const ReSketchConfig &c)
    {
        ConfigPrinter<ReSketchConfig>::print(os, c);
        return os;
    }

    std::vector<uint8_t> serialize() const
    {
        distributed::ByteWriter w;
        w.write(width);
        w.write(depth);
        w.write(kll_k);
        return w.finish();
    }

    static ReSketchConfig deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);
        ReSketchConfig c;
        c.width = r.read<uint32_t>();
        c.depth = r.read<uint32_t>();
        c.kll_k = r.read<uint32_t>();
        return c;
    }
};

struct GeometricSketchConfig
{
    uint32_t width;
    uint32_t depth;
    uint32_t branching_factor;
    static void add_params_to_config_parser(GeometricSketchConfig &c, ConfigParser &p)
    {
        p.AddParameter(new UnsignedInt32Parameter("geometric.width", "1024", &c.width, false, "Width of Geometric Sketch"));
        p.AddParameter(new UnsignedInt32Parameter("geometric.depth", "8", &c.depth, false, "Depth of Geometric Sketch"));
        p.AddParameter(new UnsignedInt32Parameter("geometric.branching_factor", "2", &c.branching_factor, false, "Branching factor of Geometric Sketch"));
    }
    auto to_tuple() const { return std::make_tuple("width", width, "depth", depth, "branching_factor", branching_factor); }
    friend std::ostream &operator<<(std::ostream &os, const GeometricSketchConfig &c)
    {
        ConfigPrinter<GeometricSketchConfig>::print(os, c);
        return os;
    }

    std::vector<uint8_t> serialize() const
    {
        distributed::ByteWriter w;
        w.write(width);
        w.write(depth);
        w.write(branching_factor);
        return w.finish();
    }

    static GeometricSketchConfig deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);
        GeometricSketchConfig c;
        c.width = r.read<uint32_t>();
        c.depth = r.read<uint32_t>();
        c.branching_factor = r.read<uint32_t>();
        return c;
    }
};

struct DynamicSketchConfig
{
    uint32_t width;
    uint32_t depth;
    bool is_same_seed;
    static void add_params_to_config_parser(DynamicSketchConfig &c, ConfigParser &p)
    {
        p.AddParameter(new UnsignedInt32Parameter("dynamic.width", "1024", &c.width, false, "Width of Dynamic Sketch"));
        p.AddParameter(new UnsignedInt32Parameter("dynamic.depth", "8", &c.depth, false, "Depth of Dynamic Sketch"));
        p.AddParameter(new BooleanParameter("dynamic.is_same_seed", "false", &c.is_same_seed, false, "Use same seed for all layers in Dynamic Sketch"));
    }
    auto to_tuple() const { return std::make_tuple("width", width, "depth", depth, "is_same_seed", is_same_seed); }
    friend std::ostream &operator<<(std::ostream &os, const DynamicSketchConfig &c)
    {
        ConfigPrinter<DynamicSketchConfig>::print(os, c);
        return os;
    }

    std::vector<uint8_t> serialize() const
    {
        distributed::ByteWriter w;
        w.write(width);
        w.write(depth);
        w.write_bool(is_same_seed);
        return w.finish();
    }

    static DynamicSketchConfig deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);
        DynamicSketchConfig c;
        c.width = r.read<uint32_t>();
        c.depth = r.read<uint32_t>();
        c.is_same_seed = r.read_bool();
        return c;
    }
};

struct ElasticSketchConfig
{
    uint32_t total_memory_bytes = 65536;
    uint32_t light_depth = 4;          // Light part depth (paper default: 1? (really strange, should be at least 4))
    float heavy_ratio = 0.25f;         // Fraction of memory for heavy part (paper: 150KB/600KB = 25%)
    uint32_t entries_per_bucket = 8;   // Number of entries per bucket (paper: 8 in software version)
    uint32_t lambda = 8;               // Eviction threshold (paper: lambda = 8)

    static void add_params_to_config_parser(ElasticSketchConfig &c, ConfigParser &p)
    {
        p.AddParameter(new UnsignedInt32Parameter("elastic.total_memory", "65536", &c.total_memory_bytes, false, "Total memory in bytes"));
        p.AddParameter(new UnsignedInt32Parameter("elastic.light_depth", "4", &c.light_depth, false, "Light part depth (paper default: 4)"));
        p.AddParameter(new FloatParameter("elastic.heavy_ratio", "0.25", &c.heavy_ratio, false, "Fraction of memory for heavy part"));
        p.AddParameter(new UnsignedInt32Parameter("elastic.entries_per_bucket", "8", &c.entries_per_bucket, false, "Number of entries per bucket"));
        p.AddParameter(new UnsignedInt32Parameter("elastic.lambda", "8", &c.lambda, false, "Eviction threshold lambda"));
    }

    auto to_tuple() const
    {
        return std::make_tuple(
            "total_memory", total_memory_bytes, "light_depth", light_depth, "heavy_ratio", heavy_ratio, "entries_per_bucket", entries_per_bucket, "lambda", lambda);
    }
    friend std::ostream &operator<<(std::ostream &os, const ElasticSketchConfig &c)
    {
        ConfigPrinter<ElasticSketchConfig>::print(os, c);
        return os;
    }

    std::vector<uint8_t> serialize() const
    {
        distributed::ByteWriter w;
        w.write(total_memory_bytes);
        w.write(light_depth);
        w.write(heavy_ratio);
        w.write(entries_per_bucket);
        w.write(lambda);
        return w.finish();
    }

    static ElasticSketchConfig deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);
        ElasticSketchConfig c;
        c.total_memory_bytes = r.read<uint32_t>();
        c.light_depth = r.read<uint32_t>();
        c.heavy_ratio = r.read<float>();
        c.entries_per_bucket = r.read<uint32_t>();
        c.lambda = r.read<uint32_t>();
        return c;
    }
};
