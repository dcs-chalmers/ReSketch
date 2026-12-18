#include "frequency_summary/frequency_summary_config.hpp"

#include "frequency_summary/resketchv2.hpp"
#include "common.hpp"

#include "utils/ConfigParser.hpp"
#include "utils/ConfigPrinter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Fingerprint = KLL::fingerprint_type;
using Clock = std::chrono::steady_clock;

struct PerformanceBreakdownConfig
{
    uint32_t memory_budget_kb = 512;
    uint32_t repetitions = 3;
    std::string dataset_type = "caida_full";
    std::string caida_path = "data/CAIDA/caida_20180315-125910_5tuple.txt";
    std::string imc_path = "data/IMC/imc_data";
    uint64_t total_items = 20000000;
    uint64_t stream_size = 20000000;
    uint64_t stream_diversity = 10000;
    float zipf_param = 1.1;
    uint64_t seed = 20261022;
    uint64_t timed_batch_items = 65536;
    std::string output_file = "output/performance_breakdown_results.json";

    static void add_params_to_config_parser(PerformanceBreakdownConfig &config, ConfigParser &parser)
    {
        parser.AddParameter(new UnsignedInt32Parameter(
            "app.memory_budget_kb", std::to_string(config.memory_budget_kb), &config.memory_budget_kb, false, "Memory budget for the sketch (in KB)"));
        parser.AddParameter(new UnsignedInt32Parameter("app.repetitions", std::to_string(config.repetitions), &config.repetitions, false, "Number of experiment repetitions"));
        parser.AddParameter(new StringParameter("app.dataset_type", config.dataset_type, &config.dataset_type, false, "Dataset type: zipf, caida, caida_full, or imc"));
        parser.AddParameter(new StringParameter("app.caida_path", config.caida_path, &config.caida_path, false, "Path to CAIDA data file"));
        parser.AddParameter(new StringParameter("app.imc_path", config.imc_path, &config.imc_path, false, "Path to IMC data file"));
        parser.AddParameter(new UnsignedInt64Parameter(
            "app.total_items", std::to_string(config.total_items), &config.total_items, false, "Total items to process (repeat the loaded stream if shorter)"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_size", std::to_string(config.stream_size), &config.stream_size, false, "Number of items to load or generate"));
        parser.AddParameter(
            new UnsignedInt64Parameter("app.stream_diversity", std::to_string(config.stream_diversity), &config.stream_diversity, false, "Unique items in a synthetic stream"));
        parser.AddParameter(new FloatParameter("app.zipf", std::to_string(config.zipf_param), &config.zipf_param, false, "Zipf parameter; zero gives a uniform distribution"));
        parser.AddParameter(new UnsignedInt64Parameter("app.seed", std::to_string(config.seed), &config.seed, false, "Dataset, layout, and compaction seed"));
        parser.AddParameter(
            new UnsignedInt64Parameter("app.timed_batch_items", std::to_string(config.timed_batch_items), &config.timed_batch_items, false, "Maximum items per timed batch"));
        parser.AddParameter(new StringParameter("app.output_file", config.output_file, &config.output_file, false, "Output JSON base path (timestamp is appended)"));
    }

    auto to_tuple() const
    {
        return std::make_tuple(
            "memory_budget_kb", memory_budget_kb, "repetitions", repetitions, "dataset_type", dataset_type, "caida_path", caida_path, "imc_path", imc_path, "total_items",
            total_items, "stream_size", stream_size, "stream_diversity", stream_diversity, "zipf_param", zipf_param, "seed", seed, "timed_batch_items", timed_batch_items, "output_file",
            output_file);
    }

    friend std::ostream &operator<<(std::ostream &os, const PerformanceBreakdownConfig &config)
    {
        ConfigPrinter<PerformanceBreakdownConfig>::print(os, config);
        return os;
    }
};

void export_to_json(
    const std::string &filename, const PerformanceBreakdownConfig &config, const ReSketchConfig &rs_config, const json &all_results)
{
    create_directory(filename);

    json j;

    // Metadata section
    const auto now = std::chrono::round<std::chrono::seconds>(std::chrono::system_clock::now());
    j["metadata"] = {{"experiment_type", "performance_breakdown"}, {"timestamp", std::format("{:%FT%TZ}", now)}};

    // Config section
    j["config"]["experiment"] = {
        {"memory_budget_kb", config.memory_budget_kb},
        {"repetitions", config.repetitions},
        {"dataset_type", config.dataset_type},
        {"caida_path", config.caida_path},
        {"imc_path", config.imc_path},
        {"total_items", config.total_items},
        {"stream_size", config.stream_size},
        {"stream_diversity", config.stream_diversity},
        {"zipf_param", config.zipf_param},
        {"seed", config.seed},
        {"timed_batch_items", config.timed_batch_items},
        {"output_file", config.output_file}};
    j["config"]["base_sketch_config"]["resketch"] = {{"width", rs_config.width}, {"depth", rs_config.depth}, {"kll_k", rs_config.kll_k}};

    // Results section
    j["results"]["ReSketch"] = all_results;

    // Write to file
    std::ofstream out(filename);
    if (!out.is_open())
    {
        std::cerr << "Error: Cannot open output file: " << filename << std::endl;
        return;
    }

    out << j.dump(2);
    out.close();

    std::cout << "\nResults exported to: " << filename << std::endl;
}

template <typename F> double time_ns(F &&function)
{
    Timer timer;
    timer.start();
    function();
    return timer.stop_s() * 1e9;
}

// Use the same KLL random seeds for measurements.
void set_kll_random_seed(uint64_t seed)
{
    datasketches::random_utils::rand.seed(seed);
    datasketches::random_utils::random_bit.seed(static_cast<uint32_t>(seed));
}

class ReSketchBreakdown
{
public:
    static ReSketchV2 make_seeded_sketch(const ReSketchConfig &config, uint64_t seed)
    {
        std::mt19937_64 rng(seed);
        std::vector<uint32_t> seeds(config.depth);
        for (auto &value : seeds) value = static_cast<uint32_t>(rng());
        std::vector<ReSketchV2::Ring> rings(config.depth);
        std::mt19937_64 ring_rng(seed + 1);
        for (auto &ring : rings)
        {
            for (uint32_t id = 0; id < config.width; ++id) ring.emplace_back(static_cast<Fingerprint>(ring_rng()), id);
            std::sort(ring.begin(), ring.end());
        }
        return ReSketchV2(config.depth, config.width, seeds, config.kll_k, static_cast<uint32_t>(rng()), rings);
    }

    static json measure_update_phases(ReSketchV2 &sketch, const std::vector<uint64_t> &data, uint64_t timed_batch_items, double timer_overhead_ns)
    {
        // Timed batch buffers
        const size_t capacity = std::min<uint64_t>(timed_batch_items, data.size());
        const uint32_t depth = sketch.m_depth;
        std::vector<Fingerprint> partition(capacity), placement(capacity * depth);
        std::vector<uint32_t> buckets(capacity * depth);
        double hash_ns = 0, placement_ns = 0, lookup_ns = 0, counter_ns = 0, kll_ns = 0;
        resketch_profile::begin_compaction_measurement();
        for (size_t begin = 0; begin < data.size(); begin += capacity)
        {
            const size_t count = std::min(capacity, data.size() - begin);
            hash_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i) partition[i] = sketch._partition_hash(data[begin + i]);
                });
            placement_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) placement[i * depth + row] = sketch._placement_hash(partition[i], row);
                });
            lookup_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) buckets[i * depth + row] = ReSketchV2::_find_bucket_id(placement[i * depth + row], sketch.m_rings[row]);
                });
            counter_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) ++sketch.m_buckets[row][buckets[i * depth + row]].count;
                });
            kll_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) sketch.m_buckets[row][buckets[i * depth + row]].q_sketch.update(placement[i * depth + row]);
                });
        }
        const double items = static_cast<double>(data.size());
        json result = {{"partition_hash_ns", hash_ns / items}, {"placement_ns", placement_ns / items},
                       {"ring_lookup_ns", lookup_ns / items},  {"counter_ns", counter_ns / items},
                       {"kll_update_ns", kll_ns / items},      {"phase_total_ns", (hash_ns + placement_ns + lookup_ns + counter_ns + kll_ns) / items}};
        const auto stats = resketch_profile::end_compaction_measurement();
        if (stats.sampled_events > 0)
        {
            // Correct timer overhead and estimate total compaction time
            const double mean_compaction_ns = stats.sampled_ns / stats.sampled_events;
            const double compaction_ns = (mean_compaction_ns - timer_overhead_ns) * stats.events;
            result["compaction_ns"] = compaction_ns / items;
            result["kll_insertion_ns"] = (kll_ns - compaction_ns) / items;
        }
        else if (stats.events == 0)
        {
            result["compaction_ns"] = 0;
            result["kll_insertion_ns"] = kll_ns / items;
        }
        else
        {
            result["compaction_ns"] = nullptr;
            result["kll_insertion_ns"] = nullptr;
        }
        return result;
    }

    static json measure_query_phases(ReSketchV2 &sketch, const std::vector<uint64_t> &queries, const std::vector<double> &expected_estimates, uint64_t timed_batch_items)
    {
        // Timed batch buffers
        const size_t capacity = std::min<uint64_t>(timed_batch_items, queries.size());
        const uint32_t depth = sketch.m_depth;
        std::vector<Fingerprint> partition(capacity), placement(capacity * depth);
        std::vector<uint32_t> buckets(capacity * depth);
        std::vector<std::array<double, 8>> row_estimates(capacity);
        std::vector<double> estimates(capacity);
        double hash_ns = 0, placement_ns = 0, lookup_ns = 0, kll_ns = 0, median_ns = 0;
        for (size_t begin = 0; begin < queries.size(); begin += capacity)
        {
            const size_t count = std::min(capacity, queries.size() - begin);
            hash_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i) partition[i] = sketch._partition_hash(queries[begin + i]);
                });
            placement_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) placement[i * depth + row] = sketch._placement_hash(partition[i], row);
                });
            lookup_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row) buckets[i * depth + row] = ReSketchV2::_find_bucket_id(placement[i * depth + row], sketch.m_rings[row]);
                });
            kll_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                        for (uint32_t row = 0; row < depth; ++row)
                            row_estimates[i][row] = sketch.m_buckets[row][buckets[i * depth + row]].q_sketch.estimate(sketch._to_public_hash(placement[i * depth + row]));
                });
            median_ns += time_ns(
                [&]()
                {
                    for (size_t i = 0; i < count; ++i)
                    {
                        auto &values = row_estimates[i];
                        std::sort(values.begin(), values.begin() + depth);
                        estimates[i] = depth % 2 == 0 ? (values[depth / 2 - 1] + values[depth / 2]) / 2.0 : values[depth / 2];
                    }
                });
            // Verify query results outside timing
            for (size_t i = 0; i < count; ++i)
            {
                if (estimates[i] != expected_estimates[begin + i]) throw std::runtime_error("Phased query differs from actual estimate()");
            }
        }
        const double count = static_cast<double>(queries.size());
        return {{"partition_hash_ns", hash_ns / count}, {"placement_ns", placement_ns / count},
                {"ring_lookup_ns", lookup_ns / count},  {"kll_estimate_ns", kll_ns / count},
                {"median_ns", median_ns / count},       {"phase_total_ns", (hash_ns + placement_ns + lookup_ns + kll_ns + median_ns) / count}};
    }
};

void run_performance_breakdown_experiment(const PerformanceBreakdownConfig &config, ReSketchConfig rs_config)
{
    // Calculate sketch width
    rs_config.width = calculate_width_from_memory_resketch(config.memory_budget_kb * 1024ULL, rs_config.depth, rs_config.kll_k);
    if (!rs_config.width) throw std::invalid_argument("Memory budget yields zero buckets");
    std::cout << config << rs_config;

    // Load dataset
    const std::string data_path = config.dataset_type == "imc" ? config.imc_path : config.caida_path;
    auto data = load_dataset(config.dataset_type, data_path, config.stream_size, config.stream_diversity, config.zipf_param, config.seed);
    if (data.empty()) throw std::runtime_error("Failed to load dataset");
    if (data.size() > config.total_items)
        data.resize(config.total_items);
    else if (data.size() < config.total_items)
    {
        const size_t loaded_size = data.size();
        data.reserve(config.total_items);
        for (size_t i = loaded_size; i < config.total_items; ++i) data.push_back(data[i % loaded_size]);
    }

    // Prepare query set (all unique items)
    auto queries = data;
    std::sort(queries.begin(), queries.end());
    queries.erase(std::unique(queries.begin(), queries.end()), queries.end());
    std::mt19937_64 query_rng(config.seed);
    std::shuffle(queries.begin(), queries.end(), query_rng);

    // Measure timer overhead
    constexpr uint32_t TIMER_SAMPLES = 100000;
    double timer_overhead_ns = 0;
    for (uint32_t i = 0; i < TIMER_SAMPLES; ++i)
    {
        const auto start = Clock::now();
        timer_overhead_ns += std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }
    timer_overhead_ns /= TIMER_SAMPLES;

    json all_results = json::array();

    // Run experiment repetitions
    for (uint32_t repetition = 0; repetition < config.repetitions; ++repetition)
    {
        const uint64_t seed = config.seed + repetition;

        // Measure update and query time
        auto normal_sketch = ReSketchBreakdown::make_seeded_sketch(rs_config, seed);
        set_kll_random_seed(seed);
        const double update_ns = time_ns(
            [&]()
            {
                for (uint64_t item : data) normal_sketch.update(item);
            });
        const auto expected_update_state = normal_sketch.serialize();
        std::vector<double> expected_estimates(queries.size());
        const double query_ns = time_ns(
            [&]()
            {
                for (size_t i = 0; i < queries.size(); ++i) expected_estimates[i] = normal_sketch.estimate(queries[i]);
            });

        // Measure component times
        auto phase_sketch = ReSketchBreakdown::make_seeded_sketch(rs_config, seed);
        set_kll_random_seed(seed);
        auto update = ReSketchBreakdown::measure_update_phases(phase_sketch, data, config.timed_batch_items, timer_overhead_ns);
        if (phase_sketch.serialize() != expected_update_state) throw std::runtime_error("Phased state differs from actual update()");
        auto query = ReSketchBreakdown::measure_query_phases(phase_sketch, queries, expected_estimates, config.timed_batch_items);

        // Record results
        update["update_ns"] = update_ns / data.size();
        update["throughput_mops"] = 1000.0 / update["update_ns"].get<double>();
        query["query_ns"] = query_ns / queries.size();
        query["throughput_mops"] = 1000.0 / query["query_ns"].get<double>();
        json sample = {{"algorithm", "ReSketch"}, {"update", update}, {"query", query}};
        all_results.push_back({{"repetition_id", repetition}, {"results", json::array({sample})}});
        std::cout << "Completed repetition " << repetition + 1 << '/' << config.repetitions << '\n';
    }

    // Add timestamp to output filename
    const auto now = std::chrono::round<std::chrono::seconds>(std::chrono::system_clock::now());
    const std::string output_file = make_timestamp_filename(config.output_file, std::format("{:%Y%m%d_%H%M%S}", now));

    export_to_json(output_file, config, rs_config, all_results);
}

int main(int argc, char **argv)
{
    ConfigParser parser;
    PerformanceBreakdownConfig config;
    ReSketchConfig rs_config;
    PerformanceBreakdownConfig::add_params_to_config_parser(config, parser);
    ReSketchConfig::add_params_to_config_parser(rs_config, parser);
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))
    {
        parser.PrintUsage();
        return 0;
    }
    const Status status = parser.ParseCommandLine(argc, argv);
    if (!status.IsOK())
    {
        std::cerr << status.ToString() << '\n';
        return 1;
    }
    try
    {
        run_performance_breakdown_experiment(config, rs_config);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
