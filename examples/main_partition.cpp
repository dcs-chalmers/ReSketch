#define DOCTEST_CONFIG_IMPLEMENT
#include "frequency_summary/frequency_summary_config.hpp"

#include "frequency_summary/resketchv2.hpp"
#include "common.hpp"

#include "utils/ConfigParser.hpp"

#include <json/json.hpp>

#include "doctest.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace std;
using json = nlohmann::json;

static long double fingerprint_domain_size() { return static_cast<long double>(std::numeric_limits<KLL::fingerprint_type>::max()) + 1.0L; }

// Partition Experiment Config
struct PartitionConfig
{
    uint32_t memory_budget_kb = 512;
    uint32_t repetitions = 3;
    string dataset_type = "caida";
    string caida_path = "data/CAIDA/caida_20180315-125910_5tuple.txt";
    string imc_path = "data/IMC/imc_data";
    uint64_t stream_size = 10'000'000;
    uint64_t stream_diversity = 1'000'000;
    float zipf_param = 1.1;
    string split_ratios = "5:5";
    string output_file = "output/partition_results.json";

    static void add_params_to_config_parser(PartitionConfig &config, ConfigParser &parser)
    {
        parser.AddParameter(new UnsignedInt32Parameter("app.memory_budget_kb", to_string(config.memory_budget_kb), &config.memory_budget_kb, false, "Memory budget in KB total"));
        parser.AddParameter(new UnsignedInt32Parameter("app.repetitions", to_string(config.repetitions), &config.repetitions, false, "Number of experiment repetitions"));
        parser.AddParameter(new StringParameter("app.dataset_type", config.dataset_type, &config.dataset_type, false, "Dataset type: zipf, caida, caida_full, or imc"));
        parser.AddParameter(new StringParameter("app.caida_path", config.caida_path, &config.caida_path, false, "Path to CAIDA data file"));
        parser.AddParameter(new StringParameter("app.imc_path", config.imc_path, &config.imc_path, false, "Path to IMC data file"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_size", to_string(config.stream_size), &config.stream_size, false, "Stream size"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_diversity", to_string(config.stream_diversity), &config.stream_diversity, false, "Unique items in stream"));
        parser.AddParameter(new FloatParameter("app.zipf", to_string(config.zipf_param), &config.zipf_param, false, "Zipfian param 'a'"));
        parser.AddParameter(new StringParameter("app.split_ratios", config.split_ratios, &config.split_ratios, false, "Comma-separated split ratios (e.g. '1:9,3:7,5:5')"));
        parser.AddParameter(new StringParameter("app.output_file", config.output_file, &config.output_file, false, "Output JSON file path"));
    }

    friend ostream &operator<<(ostream &os, const PartitionConfig &config)
    {
        os << "\n=== Partition Experiment Configuration ===" << endl;
        os << format("Memory Budget (total): {} KiB\n", config.memory_budget_kb);
        os << format("Repetitions: {}\n", config.repetitions);
        os << format("Dataset: {}\n", config.dataset_type);
        if (config.dataset_type == "caida") { os << format("CAIDA Path: {}\n", config.caida_path); }
        else if (config.dataset_type == "caida_full") { os << format("CAIDA 5-tuple Path: {}\n", config.caida_path); }
        else if (config.dataset_type == "imc") { os << format("IMC Path: {}\n", config.imc_path); }
        os << format("Total Stream Size: {}\n", config.stream_size);
        os << format("Stream Diversity: {}\n", config.stream_diversity);
        if (config.dataset_type == "zipf") { os << format("Zipf Parameter: {}\n", config.zipf_param); }
        os << format("Split Ratios: {}\n", config.split_ratios);
        os << format("Output File: {}\n", config.output_file);
        return os;
    }
};

// Result structure

struct PartitionResult
{
    struct SketchMetrics
    {
        double process_time_s = 0.0;
        uint32_t memory_bytes = 0;
    };

    // Sketch metrics
    SketchMetrics sketch_c_full;
    SketchMetrics sketch_a_direct;
    SketchMetrics sketch_b_direct;
    double partition_time_s = 0.0;

    struct AccuracyMetrics
    {
        double are = 0.0;
        double aae = 0.0;
        double are_variance = 0.0;
        double aae_variance = 0.0;
        // Quantile-band metrics: top 1%, 1-10%, 10-100%
        double are_top1 = 0.0;
        double aae_top1 = 0.0;
        double are_mid = 0.0;
        double aae_mid = 0.0;
        double are_bot = 0.0;
        double aae_bot = 0.0;
    };

    // Accuracy comparisons
    AccuracyMetrics a_prime_vs_true_on_da;   // A' (from partition) vs true frequencies on DA
    AccuracyMetrics b_prime_vs_true_on_db;   // B' (from partition) vs true frequencies on DB
    AccuracyMetrics a_vs_true_on_da;         // A (direct) vs true frequencies on DA
    AccuracyMetrics b_vs_true_on_db;         // B (direct) vs true frequencies on DB
    AccuracyMetrics c_vs_true_on_all;        // C (full) vs true frequencies on All
    AccuracyMetrics c_vs_true_on_da;         // C (full) vs true frequencies on DA
    AccuracyMetrics c_vs_true_on_db;         // C (full) vs true frequencies on DB

    struct ItemFrequency
    {
        uint64_t key;
        uint64_t frequency;
        double estimated_frequency;
    };
    vector<ItemFrequency> a_item_frequencies;
    vector<ItemFrequency> b_item_frequencies;
    vector<ItemFrequency> a_prime_item_frequencies;
    vector<ItemFrequency> b_prime_item_frequencies;
    vector<ItemFrequency> c_item_frequencies;
    vector<ItemFrequency> c_da_item_frequencies;   // C (full) estimates on DA items
    vector<ItemFrequency> c_db_item_frequencies;   // C (full) estimates on DB items
};

void export_to_json(const string &filename, const PartitionConfig &app_config, const ReSketchConfig &rs_config, const map<string, vector<PartitionResult>> &all_results)
{
    create_directory(filename);

    // Build JSON object
    json j;

    // Metadata section
    auto now = chrono::system_clock::now();
    string timestamp = format("{:%FT%TZ}", chrono::round<chrono::seconds>(now));

    j["metadata"] = {{"experiment_type", "partition"}, {"timestamp", timestamp}};

    // Config section
    j["config"]["experiment"] = {{"memory_budget_kb", app_config.memory_budget_kb}, {"repetitions", app_config.repetitions},           {"dataset_type", app_config.dataset_type},
                                 {"stream_size", app_config.stream_size},           {"stream_diversity", app_config.stream_diversity}, {"zipf_param", app_config.zipf_param},
                                 {"split_ratios", app_config.split_ratios}};

    j["config"]["base_sketch_config"]["resketch"] = {{"depth", rs_config.depth}, {"kll_k", rs_config.kll_k}, {"width", rs_config.width}};

    // Results section: keyed by ratio label (e.g. "1:9", "3:7", "5:5")
    j["results"] = json::object();
    for (const auto &[ratio_label, results] : all_results)
    {
        j["results"][ratio_label] = json::array();
        for (uint32_t rep = 0; rep < results.size(); ++rep)
        {
            const auto &result = results[rep];
            json rep_json = {
                {"repetition_id", rep},
                {"sketch_c_full", {{"memory_bytes", result.sketch_c_full.memory_bytes}, {"process_time_s", result.sketch_c_full.process_time_s}}},
                {"sketch_a_direct", {{"memory_bytes", result.sketch_a_direct.memory_bytes}, {"process_time_s", result.sketch_a_direct.process_time_s}}},
                {"sketch_b_direct", {{"memory_bytes", result.sketch_b_direct.memory_bytes}, {"process_time_s", result.sketch_b_direct.process_time_s}}},
                {"partition_time_s", result.partition_time_s},
                {"a_prime_vs_true_on_da", checkpoint_accuracy_to_json(result.a_prime_vs_true_on_da)},
                {"b_prime_vs_true_on_db", checkpoint_accuracy_to_json(result.b_prime_vs_true_on_db)},
                {"a_vs_true_on_da", checkpoint_accuracy_to_json(result.a_vs_true_on_da)},
                {"b_vs_true_on_db", checkpoint_accuracy_to_json(result.b_vs_true_on_db)},
                {"c_vs_true_on_all", checkpoint_accuracy_to_json(result.c_vs_true_on_all)},
                {"c_vs_true_on_da", checkpoint_accuracy_to_json(result.c_vs_true_on_da)},
                {"c_vs_true_on_db", checkpoint_accuracy_to_json(result.c_vs_true_on_db)}};

            rep_json["a_frequencies"] = json::array();
            rep_json["a_prime_frequencies"] = json::array();
            rep_json["b_frequencies"] = json::array();
            rep_json["b_prime_frequencies"] = json::array();
            rep_json["c_frequencies"] = json::array();
            rep_json["c_da_frequencies"] = json::array();
            rep_json["c_db_frequencies"] = json::array();

            for (auto &&[frequencies, output_name] : {
                     pair{&result.a_item_frequencies, "a_frequencies"},
                     pair{&result.a_prime_item_frequencies, "a_prime_frequencies"},
                     pair{&result.b_item_frequencies, "b_frequencies"},
                     pair{&result.b_prime_item_frequencies, "b_prime_frequencies"},
                     pair{&result.c_item_frequencies, "c_frequencies"},
                     pair{&result.c_da_item_frequencies, "c_da_frequencies"},
                     pair{&result.c_db_item_frequencies, "c_db_frequencies"},
                 })
            {
                for (const auto &[key, frequency, estimated_frequency] : *frequencies)
                {
                    rep_json[output_name].push_back({
                        {"key", key},
                        {"freq", frequency},
                        {"est", estimated_frequency},
                    });
                }
            }

            j["results"][ratio_label].push_back(rep_json);
        }
    }

    // Write to file
    ofstream out(filename);
    if (!out.is_open())
    {
        cerr << format("Error: Cannot open output file: {}\n", filename);
        return;
    }

    out << j.dump(2);
    out.close();

    cout << format("\nResults exported to: {}\n", filename);
}

void run_partition_experiment(const PartitionConfig &config, const ReSketchConfig &rs_config)
{
    cout << config << endl;
    cout << rs_config << endl;

    // Parse split ratios (e.g. "1:9,3:7,5:5")
    auto ratios = parse_ratios(config.split_ratios);
    cout << format("\nSplit ratios: ");
    for (const auto &[a, b] : ratios) { cout << format("{}:{} ", a, b); }
    cout << endl;

    // Results keyed by ratio label
    map<string, vector<PartitionResult>> all_results;
    for (const auto &[ra, rb] : ratios) { all_results[format("{}:{}", ra, rb)].reserve(config.repetitions); }

    // Calculate memory budget
    uint64_t memory_bytes = static_cast<uint64_t>(config.memory_budget_kb) * 1024;
    uint32_t width = ReSketchV2::calculate_max_width(memory_bytes, rs_config.depth, rs_config.kll_k);

    cout << "\n=== Calculated Width ===\n";
    cout << format("Full width (C): {}\n", width);

    for (uint32_t rep = 0; rep < config.repetitions; ++rep)
    {
        cout << "\n========================================" << endl;
        cout << format("=== Repetition {}/{} ===\n", rep + 1, config.repetitions);
        cout << "========================================" << endl;

        // Generate shared seeds for all sketches to ensure consistent hashing
        std::mt19937_64 rng(std::random_device{}());
        std::uniform_int_distribution<uint32_t> dist;

        uint32_t shared_partition_seed = dist(rng);
        std::vector<uint32_t> shared_seeds;
        shared_seeds.reserve(rs_config.depth);
        for (uint32_t i = 0; i < rs_config.depth; ++i) { shared_seeds.push_back(dist(rng)); }

        // Generate full dataset once per repetition
        string data_path = (config.dataset_type == "imc") ? config.imc_path : config.caida_path;
        vector<uint64_t> full_data = load_dataset(config.dataset_type, data_path, config.stream_size, config.stream_diversity, config.zipf_param);
        if (full_data.empty())
        {
            cerr << "Error: Failed to load dataset. Skipping repetition." << endl;
            continue;
        }

        cout << format("  Full dataset: {} items\n", full_data.size());

        // Process Sketch C (full width, processes the full stream) once per repetition.
        // Copies of sketch_C are then split at each ratio's width split.
        cout << "\nProcessing Sketch C (full, A+B)..." << endl;
        ReSketchV2 sketch_C(rs_config.depth, width, shared_seeds, rs_config.kll_k, shared_partition_seed);
        Timer timer;
        timer.start();
        for (const auto &item : full_data) { sketch_C.update(item); }
        double c_process_time_s = timer.stop_s();
        uint32_t c_memory_bytes = sketch_C.get_max_memory_usage();
        cout << format("  Time: {} s, Memory: {} KiB\n", c_process_time_s, c_memory_bytes / 1024);

        for (const auto &[ra, rb] : ratios)
        {
            string ratio_label = format("{}:{}", ra, rb);
            uint32_t ratio_sum = ra + rb;
            cout << format("\n--- Ratio {} ---\n", ratio_label);

            uint32_t width_A = width * ra / ratio_sum;
            uint32_t width_B = width - width_A;

            // Partition point for this ratio drives both the data split (DA/DB)
            // and the split() call, so DA/DB sizes vary per ratio.
            auto partition_point = static_cast<uint64_t>(static_cast<long double>(width_A) / width * fingerprint_domain_size());

            // Partition data based on hash domain (same as partition operation)
            vector<uint64_t> data_A, data_B;
            data_A.reserve(full_data.size() * ra / ratio_sum);
            data_B.reserve(full_data.size() * rb / ratio_sum);

            for (const auto &item : full_data)
            {
                uint64_t partition_hash = ReSketchV2::compute_partition_hash(item, shared_partition_seed);
                if (partition_hash < partition_point) { data_A.push_back(item); }
                else
                {
                    data_B.push_back(item);
                }
            }

            cout << format("  DA (hash < partition_point): {} items\n", data_A.size());
            cout << format("  DB (hash >= partition_point): {} items\n", data_B.size());

            // Calculate true frequencies for each dataset
            map<uint64_t, uint64_t> true_freqs_A, true_freqs_B, true_freqs_all;
            for (const auto &item : data_A)
            {
                true_freqs_A[item]++;
                true_freqs_all[item]++;
            }
            for (const auto &item : data_B)
            {
                true_freqs_B[item]++;
                true_freqs_all[item]++;
            }

            cout << format("  Unique items: {} (A), {} (B), {} (All)\n", true_freqs_A.size(), true_freqs_B.size(), true_freqs_all.size());

            PartitionResult result;
            result.sketch_c_full.process_time_s = c_process_time_s;
            result.sketch_c_full.memory_bytes = c_memory_bytes;

            // Partition a copy of C into A' and B' at this ratio's width split.
            cout << "\nPartitioning Sketch C into A' and B'..." << endl;
            ReSketchV2 sketch_C_copy = sketch_C;   // cheap copy; split does not mutate source
            timer.start();
            auto [sketch_A_prime, sketch_B_prime] = ReSketchV2::split(sketch_C_copy, width_A, width_B);
            result.partition_time_s = timer.stop_s();
            cout << format("  Partition time: {} s\n", result.partition_time_s);

            // Print partition ranges to verify partition
            cout << "  A' partition ranges: ";
            for (const auto &[start, end] : sketch_A_prime.get_partition_ranges()) { cout << format("[{}, {}) ", start, end); }
            cout << endl;
            cout << "  B' partition ranges: ";
            for (const auto &[start, end] : sketch_B_prime.get_partition_ranges()) { cout << format("[{}, {}) ", start, end); }
            cout << endl;

            // Process Sketch A (direct, width_A) and Sketch B (direct, width_B)
            cout << "\nProcessing Sketch A (direct, only A)..." << endl;
            ReSketchV2 sketch_A(rs_config.depth, width_A, shared_seeds, rs_config.kll_k, shared_partition_seed);
            timer.start();
            for (const auto &item : data_A) { sketch_A.update(item); }
            result.sketch_a_direct.process_time_s = timer.stop_s();
            result.sketch_a_direct.memory_bytes = sketch_A.get_max_memory_usage();
            cout << format("  Time: {} s, Memory: {} KiB\n", result.sketch_a_direct.process_time_s, result.sketch_a_direct.memory_bytes / 1024);

            cout << "\nProcessing Sketch B (direct, only B)..." << endl;
            ReSketchV2 sketch_B(rs_config.depth, width_B, shared_seeds, rs_config.kll_k, shared_partition_seed);
            timer.start();
            for (const auto &item : data_B) { sketch_B.update(item); }
            result.sketch_b_direct.process_time_s = timer.stop_s();
            result.sketch_b_direct.memory_bytes = sketch_B.get_max_memory_usage();
            cout << format("  Time: {} s, Memory: {} KiB\n", result.sketch_b_direct.process_time_s, result.sketch_b_direct.memory_bytes / 1024);

            // Calculate accuracy comparisons (overall + quantile bands) in a single sorted pass.
            cout << "\nCalculating accuracy metrics..." << endl;
            compute_accuracy(sketch_A_prime, true_freqs_A, result.a_prime_vs_true_on_da);
            compute_accuracy(sketch_B_prime, true_freqs_B, result.b_prime_vs_true_on_db);
            compute_accuracy(sketch_A, true_freqs_A, result.a_vs_true_on_da);
            compute_accuracy(sketch_B, true_freqs_B, result.b_vs_true_on_db);
            compute_accuracy(sketch_C, true_freqs_all, result.c_vs_true_on_all);
            compute_accuracy(sketch_C, true_freqs_A, result.c_vs_true_on_da);
            compute_accuracy(sketch_C, true_freqs_B, result.c_vs_true_on_db);
            cout << format("  A' (partition) on DA: ARE={}, AAE={}\n", result.a_prime_vs_true_on_da.are, result.a_prime_vs_true_on_da.aae);
            cout << format("  B' (partition) on DB: ARE={}, AAE={}\n", result.b_prime_vs_true_on_db.are, result.b_prime_vs_true_on_db.aae);
            cout << format("  A (direct) vs True on DA: ARE={}, AAE={}\n", result.a_vs_true_on_da.are, result.a_vs_true_on_da.aae);
            cout << format("  B (direct) vs True on DB: ARE={}, AAE={}\n", result.b_vs_true_on_db.are, result.b_vs_true_on_db.aae);
            cout << format("  C (full) vs True on All: ARE={}, AAE={}\n", result.c_vs_true_on_all.are, result.c_vs_true_on_all.aae);
            cout << format("  C (full) vs True on DA: ARE={}, AAE={}\n", result.c_vs_true_on_da.are, result.c_vs_true_on_da.aae);
            cout << format("  C (full) vs True on DB: ARE={}, AAE={}\n", result.c_vs_true_on_db.are, result.c_vs_true_on_db.aae);

            // Collect per-item frequencies for visualization
            result.a_item_frequencies.reserve(true_freqs_A.size());
            result.a_prime_item_frequencies.reserve(true_freqs_A.size());
            result.b_item_frequencies.reserve(true_freqs_B.size());
            result.b_prime_item_frequencies.reserve(true_freqs_B.size());
            result.c_da_item_frequencies.reserve(true_freqs_A.size());
            result.c_db_item_frequencies.reserve(true_freqs_B.size());

            for (auto &[key, true_freq] : true_freqs_A)
            {
                result.a_item_frequencies.push_back({key, true_freq, sketch_A.estimate(key)});
                result.a_prime_item_frequencies.push_back({key, true_freq, sketch_A_prime.estimate(key)});
                result.c_da_item_frequencies.push_back({key, true_freq, sketch_C.estimate(key)});
            }
            for (auto &[key, true_freq] : true_freqs_B)
            {
                result.b_item_frequencies.push_back({key, true_freq, sketch_B.estimate(key)});
                result.b_prime_item_frequencies.push_back({key, true_freq, sketch_B_prime.estimate(key)});
                result.c_db_item_frequencies.push_back({key, true_freq, sketch_C.estimate(key)});
            }
            for (auto &[key, true_freq] : true_freqs_all) { result.c_item_frequencies.push_back({key, true_freq, sketch_C.estimate(key)}); }

            all_results[ratio_label].push_back(result);
        }
    }

    // Add timestamp to output filename
    auto now = chrono::system_clock::now();
    string timestamp = format("{:%FT%TZ}", chrono::round<chrono::seconds>(now));

    // Insert timestamp before file extension
    string output_file = config.output_file;
    uint32_t ext_pos = output_file.find_last_of('.');
    if (ext_pos != string::npos) { output_file = output_file.substr(0, ext_pos) + "_" + timestamp + output_file.substr(ext_pos); }
    else
    {
        output_file += "_" + timestamp;
    }

    export_to_json(output_file, config, rs_config, all_results);
}

int main(int argc, char **argv)
{
    ConfigParser parser;
    PartitionConfig app_config;
    ReSketchConfig rs_config;

    PartitionConfig::add_params_to_config_parser(app_config, parser);
    ReSketchConfig::add_params_to_config_parser(rs_config, parser);

    if (argc > 1 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))
    {
        parser.PrintUsage();
        return 0;
    }

    Status s = parser.ParseCommandLine(argc, argv);
    if (!s.IsOK())
    {
        cerr << s.ToString();
        return -1;
    }

    run_partition_experiment(app_config, rs_config);

    return 0;
}
