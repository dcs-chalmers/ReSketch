#define DOCTEST_CONFIG_IMPLEMENT
#include "frequency_summary/frequency_summary_config.hpp"

#include "frequency_summary/elastic_sketch_wrapper.hpp"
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
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace std;
using json = nlohmann::json;

// Merge Experiment Config
struct MergeConfig
{
    uint32_t memory_budget_kb = 512;
    uint32_t repetitions = 3;
    string dataset_type = "caida";
    string caida_path = "data/CAIDA/caida_20180315-125910_5tuple.txt";
    string imc_path = "data/IMC/imc_data";
    uint64_t stream_size = 10'000'000;
    uint64_t stream_diversity = 1'000'000;
    float zipf_param = 1.1;
    string memory_ratios = "5:5";
    string output_file = "output/merge_results.json";

    static void add_params_to_config_parser(MergeConfig &config, ConfigParser &parser)
    {
        parser.AddParameter(
            new UnsignedInt32Parameter("app.memory_budget_kb", to_string(config.memory_budget_kb), &config.memory_budget_kb, false, "Total memory budget in KB after merging"));
        parser.AddParameter(new UnsignedInt32Parameter("app.repetitions", to_string(config.repetitions), &config.repetitions, false, "Number of experiment repetitions"));
        parser.AddParameter(new StringParameter("app.dataset_type", config.dataset_type, &config.dataset_type, false, "Dataset type: zipf, caida, caida_full, or imc"));
        parser.AddParameter(new StringParameter("app.caida_path", config.caida_path, &config.caida_path, false, "Path to CAIDA data file"));
        parser.AddParameter(new StringParameter("app.imc_path", config.imc_path, &config.imc_path, false, "Path to IMC data file"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_size", to_string(config.stream_size), &config.stream_size, false, "Total stream size (will be split 50-50)"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_diversity", to_string(config.stream_diversity), &config.stream_diversity, false, "Unique items in stream"));
        parser.AddParameter(new FloatParameter("app.zipf", to_string(config.zipf_param), &config.zipf_param, false, "Zipfian param 'a'"));
        parser.AddParameter(new StringParameter(
            "app.memory_ratios", config.memory_ratios, &config.memory_ratios, false, "Comma-separated ReSketch and ElasticSketch memory ratios (e.g. '1:9,3:7,5:5')."));
        parser.AddParameter(new StringParameter("app.output_file", config.output_file, &config.output_file, false, "Output JSON file path"));
    }

    friend std::ostream &operator<<(std::ostream &os, const MergeConfig &config)
    {
        os << "\n=== Merge Experiment Configuration ===\n";
        os << format("Memory Budget (total after merge): {} KiB\n", config.memory_budget_kb);
        os << format("Repetitions: {}\n", config.repetitions);
        os << format("Dataset: {}\n", config.dataset_type);
        if (config.dataset_type == "caida") { os << format("CAIDA Path: {}\n", config.caida_path); }
        else if (config.dataset_type == "caida_full") { os << format("CAIDA 5-tuple Path: {}\n", config.caida_path); }
        else if (config.dataset_type == "imc") { os << format("IMC Path: {}\n", config.imc_path); }
        os << format("Total Stream Size: {}\n", config.stream_size);
        os << format("Stream Diversity: {}\n", config.stream_diversity);
        if (config.dataset_type == "zipf") { os << format("Zipf Parameter: {}\n", config.zipf_param); }
        os << format("Memory Ratios: {}\n", config.memory_ratios);
        os << format("Output File: {}\n", config.output_file);
        return os;
    }
};

// Result for a single repetition
struct MergeResult
{
    // Sketch metadata
    struct SketchInfo
    {
        uint64_t memory_bytes;
        double process_time_s;
    };

    SketchInfo sketch_a;
    SketchInfo sketch_b;
    SketchInfo sketch_c_merged;
    SketchInfo sketch_d_ground_truth;
    double merge_time_s;

    // ElasticSketch metadata
    SketchInfo elastic_a;
    SketchInfo elastic_b;
    SketchInfo elastic_c_merged;
    SketchInfo elastic_d_ground_truth;
    double elastic_merge_time_s;

    // Accuracy comparisons
    struct AccuracyComparison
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

    AccuracyComparison a_vs_true_on_da;    // Sketch A's accuracy on DA items
    AccuracyComparison b_vs_true_on_db;    // Sketch B's accuracy on DB items
    AccuracyComparison c_vs_true_on_all;   // Merged sketch C's accuracy on all items
    AccuracyComparison d_vs_true_on_all;   // Ground truth sketch D's accuracy on all items

    // ElasticSketch accuracy comparisons
    AccuracyComparison elastic_a_vs_true_on_da;
    AccuracyComparison elastic_b_vs_true_on_db;
    AccuracyComparison elastic_c_vs_true_on_all;
    AccuracyComparison elastic_d_vs_true_on_all;

    struct ItemFrequency
    {
        uint64_t key;
        uint64_t frequency;
        double estimated_frequency;
    };

    vector<ItemFrequency> c_item_frequencies;
    vector<ItemFrequency> d_item_frequencies;

    vector<ItemFrequency> elastic_c_item_frequencies;
    vector<ItemFrequency> elastic_d_item_frequencies;

    bool has_elastic = false;
};

void export_to_json(
    const string &filename, const MergeConfig &config, const ReSketchConfig &rs_config, const ElasticSketchConfig &es_config, const map<string, vector<MergeResult>> &all_results)
{
    create_directory(filename);

    json j;

    // Metadata section
    auto now = chrono::system_clock::now();
    string timestamp = format("{:%FT%TZ}", chrono::round<chrono::seconds>(now));

    j["metadata"] = {{"experiment_type", "merge"}, {"timestamp", timestamp}};

    // Config section
    j["config"]["experiment"] = {{"memory_budget_kb", config.memory_budget_kb}, {"repetitions", config.repetitions},           {"dataset_type", config.dataset_type},
                                 {"stream_size", config.stream_size},           {"stream_diversity", config.stream_diversity}, {"zipf_param", config.zipf_param},
                                 {"memory_ratios", config.memory_ratios}};

    j["config"]["base_sketch_config"]["resketch"] = {{"depth", rs_config.depth}, {"kll_k", rs_config.kll_k}};
    j["config"]["base_sketch_config"]["elastic"] = {
        {"heavy_ratio", es_config.heavy_ratio}, {"light_depth", es_config.light_depth}, {"entries_per_bucket", es_config.entries_per_bucket}, {"lambda", es_config.lambda}};

    // Results section: keyed by ratio label (e.g. "1:9", "3:7", "5:5")
    j["results"] = json::object();
    for (const auto &[ratio_label, results] : all_results)
    {
        j["results"][ratio_label] = json::array();
        for (uint32_t rep = 0; rep < results.size(); ++rep)
        {
            const auto &r = results[rep];
            json rep_json = {
                {"repetition_id", rep},
                {"sketch_a", {{"memory_bytes", r.sketch_a.memory_bytes}, {"process_time_s", r.sketch_a.process_time_s}}},
                {"sketch_b", {{"memory_bytes", r.sketch_b.memory_bytes}, {"process_time_s", r.sketch_b.process_time_s}}},
                {"sketch_c_merged", {{"memory_bytes", r.sketch_c_merged.memory_bytes}, {"merge_time_s", r.merge_time_s}}},
                {"sketch_d_ground_truth", {{"memory_bytes", r.sketch_d_ground_truth.memory_bytes}, {"process_time_s", r.sketch_d_ground_truth.process_time_s}}},
                {"accuracy",
                 {{"a_vs_true_on_da", checkpoint_accuracy_to_json(r.a_vs_true_on_da)},
                  {"b_vs_true_on_db", checkpoint_accuracy_to_json(r.b_vs_true_on_db)},
                  {"c_vs_true_on_all", checkpoint_accuracy_to_json(r.c_vs_true_on_all)},
                  {"d_vs_true_on_all", checkpoint_accuracy_to_json(r.d_vs_true_on_all)}}}};

            rep_json["c_frequencies"] = json::array();
            for (const auto &[key, frequency, estimated_frequency] : r.c_item_frequencies)
            {
                rep_json["c_frequencies"].push_back({
                    {"key", key},
                    {"freq", frequency},
                    {"est", estimated_frequency},
                });
            }
            rep_json["d_frequencies"] = json::array();
            for (const auto &[key, frequency, estimated_frequency] : r.d_item_frequencies)
            {
                rep_json["d_frequencies"].push_back({
                    {"key", key},
                    {"freq", frequency},
                    {"est", estimated_frequency},
                });
            }

            // ElasticSketch enhanced-merge results
            if (r.has_elastic)
            {
                rep_json["elastic_sketch_a"] = {{"memory_bytes", r.elastic_a.memory_bytes}, {"process_time_s", r.elastic_a.process_time_s}};
                rep_json["elastic_sketch_b"] = {{"memory_bytes", r.elastic_b.memory_bytes}, {"process_time_s", r.elastic_b.process_time_s}};
                rep_json["elastic_sketch_c_merged"] = {{"memory_bytes", r.elastic_c_merged.memory_bytes}, {"merge_time_s", r.elastic_merge_time_s}};
                rep_json["elastic_sketch_d_ground_truth"] = {{"memory_bytes", r.elastic_d_ground_truth.memory_bytes}, {"process_time_s", r.elastic_d_ground_truth.process_time_s}};
                rep_json["elastic_accuracy"] = {
                    {"a_vs_true_on_da", checkpoint_accuracy_to_json(r.elastic_a_vs_true_on_da)},
                    {"b_vs_true_on_db", checkpoint_accuracy_to_json(r.elastic_b_vs_true_on_db)},
                    {"c_vs_true_on_all", checkpoint_accuracy_to_json(r.elastic_c_vs_true_on_all)},
                    {"d_vs_true_on_all", checkpoint_accuracy_to_json(r.elastic_d_vs_true_on_all)}};

                rep_json["elastic_c_frequencies"] = json::array();
                for (const auto &[key, frequency, estimated_frequency] : r.elastic_c_item_frequencies)
                {
                    rep_json["elastic_c_frequencies"].push_back({
                        {"key", key},
                        {"freq", frequency},
                        {"est", estimated_frequency},
                    });
                }
                rep_json["elastic_d_frequencies"] = json::array();
                for (const auto &[key, frequency, estimated_frequency] : r.elastic_d_item_frequencies)
                {
                    rep_json["elastic_d_frequencies"].push_back({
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

void run_merge_experiment(const MergeConfig &config, const ReSketchConfig &rs_config)
{
    cout << config << endl;
    cout << rs_config << endl;

    // Parse memory ratios (e.g. "1:9,3:7,5:5")
    auto ratios = parse_ratios(config.memory_ratios);
    cout << format("\nMemory ratios: ");
    for (const auto &[a, b] : ratios) { cout << format("{}:{} ", a, b); }
    cout << endl;

    // Results keyed by ratio label
    map<string, vector<MergeResult>> all_results;
    for (const auto &[ra, rb] : ratios) { all_results[format("{}:{}", ra, rb)].reserve(config.repetitions); }

    uint64_t memory_budget_bytes = static_cast<uint64_t>(config.memory_budget_kb) * 1024;
    // memory_budget_bytes is the total merged budget; D (ground truth) uses the full width.
    uint32_t width_total = calculate_width_from_memory_resketch(memory_budget_bytes, rs_config.depth, rs_config.kll_k);
    cout << format("\nReSketch Configuration: depth={}, k={}, merged width={}\n", rs_config.depth, rs_config.kll_k, width_total);

    for (uint32_t rep = 0; rep < config.repetitions; ++rep)
    {
        cout << format("\n=== Repetition {}/{} ===\n", rep + 1, config.repetitions);

        // Generate the full dataset once, then split per-ratio by workload ratio.
        vector<uint64_t> full_data;
        if (config.dataset_type == "zipf")
        {
            cout << "Generating Zipf dataset..." << endl;
            full_data = generate_zipf_data(config.stream_size, config.stream_diversity, config.zipf_param);
        }
        else   // caida, caida_full, or imc
        {
            string data_path = (config.dataset_type == "imc") ? config.imc_path : config.caida_path;
            full_data = load_dataset(config.dataset_type, data_path, config.stream_size, config.stream_diversity, config.zipf_param);
        }
        if (full_data.empty())
        {
            cerr << "Error: Failed to load dataset. Skipping repetition." << endl;
            continue;
        }

        // Generate shared seeds for all sketches to ensure consistent hashing
        std::mt19937_64 rng(std::random_device{}());
        std::uniform_int_distribution<uint32_t> dist;

        uint32_t shared_partition_seed = dist(rng);
        std::vector<uint32_t> shared_seeds;
        shared_seeds.reserve(rs_config.depth);
        for (uint32_t i = 0; i < rs_config.depth; ++i) { shared_seeds.push_back(dist(rng)); }

        uint32_t shared_elastic_seed = dist(rng);
        if (shared_elastic_seed == 0) shared_elastic_seed = 1;   // merge requires a non-zero seed

        for (const auto &[ra, rb] : ratios)
        {
            string ratio_label = format("{}:{}", ra, rb);
            uint32_t ratio_sum = ra + rb;
            cout << format("\n--- Ratio {} ---\n", ratio_label);

            // Split workload by ratio
            uint64_t split_idx = static_cast<uint64_t>(static_cast<double>(ra) / ratio_sum * full_data.size());
            vector<uint64_t> data_A(full_data.begin(), full_data.begin() + split_idx);
            vector<uint64_t> data_B(full_data.begin() + split_idx, full_data.end());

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

            cout << format("  DA: {} items, DB: {} items\n", data_A.size(), data_B.size());
            cout << format("  Unique items: {} (A), {} (B), {} (All)\n", true_freqs_A.size(), true_freqs_B.size(), true_freqs_all.size());

            // Memory per sketch proportional to ratio; total merged budget is memory_budget_bytes.
            uint64_t mem_A = memory_budget_bytes * ra / ratio_sum;
            uint64_t mem_B = memory_budget_bytes * rb / ratio_sum;
            uint32_t width_A = calculate_width_from_memory_resketch(mem_A, rs_config.depth, rs_config.kll_k);
            uint32_t width_B = calculate_width_from_memory_resketch(mem_B, rs_config.depth, rs_config.kll_k);
            cout << format("  Width A={}, Width B={}, Merged width={}\n", width_A, width_B, width_total);

            MergeResult result;

            // Process Sketch A
            cout << "\nProcessing Sketch A..." << endl;
            ReSketchV2 sketch_A(rs_config.depth, width_A, shared_seeds, rs_config.kll_k, shared_partition_seed);
            Timer timer;
            timer.start();
            for (const auto &item : data_A) { sketch_A.update(item); }
            result.sketch_a.process_time_s = timer.stop_s();
            result.sketch_a.memory_bytes = sketch_A.get_max_memory_usage();
            cout << format("  Time: {} s, Memory: {} KiB\n", result.sketch_a.process_time_s, result.sketch_a.memory_bytes / 1024);

            // Process Sketch B
            cout << "\nProcessing Sketch B..." << endl;
            ReSketchV2 sketch_B(rs_config.depth, width_B, shared_seeds, rs_config.kll_k, shared_partition_seed);
            timer.start();
            for (const auto &item : data_B) { sketch_B.update(item); }
            result.sketch_b.process_time_s = timer.stop_s();
            result.sketch_b.memory_bytes = sketch_B.get_max_memory_usage();
            cout << format("  Time: {} s, Memory: {} KiB\n", result.sketch_b.process_time_s, result.sketch_b.memory_bytes / 1024);

            // Merge A and B into C
            cout << "\nMerging Sketch A and B into C..." << endl;
            timer.start();
            ReSketchV2 sketch_C = ReSketchV2::merge(sketch_A, sketch_B);
            result.merge_time_s = timer.stop_s();
            result.sketch_c_merged.memory_bytes = sketch_C.get_max_memory_usage();
            cout << format("  Merge time: {} s, Memory: {} KiB\n", result.merge_time_s, result.sketch_c_merged.memory_bytes / 1024);

            // Process Ground Truth Sketch D (full 2x budget on all data)
            cout << "\nProcessing Ground Truth Sketch D..." << endl;
            ReSketchV2 sketch_D(rs_config.depth, width_total, shared_seeds, rs_config.kll_k, shared_partition_seed);
            timer.start();
            for (const auto &item : data_A) { sketch_D.update(item); }
            for (const auto &item : data_B) { sketch_D.update(item); }
            result.sketch_d_ground_truth.process_time_s = timer.stop_s();
            result.sketch_d_ground_truth.memory_bytes = sketch_D.get_max_memory_usage();
            cout << format("  Time: {} s, Memory: {} KiB\n", result.sketch_d_ground_truth.process_time_s, result.sketch_d_ground_truth.memory_bytes / 1024);

            // Calculate accuracy comparisons (overall + quantile bands)
            cout << "\nCalculating accuracy metrics..." << endl;
            compute_accuracy(sketch_A, true_freqs_A, result.a_vs_true_on_da);
            compute_accuracy(sketch_B, true_freqs_B, result.b_vs_true_on_db);
            compute_accuracy(sketch_C, true_freqs_all, result.c_vs_true_on_all);
            compute_accuracy(sketch_D, true_freqs_all, result.d_vs_true_on_all);
            cout << format("  A vs True on DA: ARE={}, AAE={}\n", result.a_vs_true_on_da.are, result.a_vs_true_on_da.aae);
            cout << format("  B vs True on DB: ARE={}, AAE={}\n", result.b_vs_true_on_db.are, result.b_vs_true_on_db.aae);
            cout << format("  C (merged) vs True on All: ARE={}, AAE={}\n", result.c_vs_true_on_all.are, result.c_vs_true_on_all.aae);
            cout << format("  D (ground truth) vs True on All: ARE={}, AAE={}\n", result.d_vs_true_on_all.are, result.d_vs_true_on_all.aae);

            result.c_item_frequencies.reserve(true_freqs_all.size());
            result.d_item_frequencies.reserve(true_freqs_all.size());
            for (auto &[key, true_freq] : true_freqs_all)
            {
                MergeResult::ItemFrequency c_item_freq{key, true_freq, sketch_C.estimate(key)};
                result.c_item_frequencies.push_back(c_item_freq);
                MergeResult::ItemFrequency d_item_freq{key, true_freq, sketch_D.estimate(key)};
                result.d_item_frequencies.push_back(d_item_freq);
            }

            // ElasticSketch: size A and B independently using the same ratio.
            {
                cout << "\n--- ElasticSketch (ratio " << ratio_label << ") ---" << endl;
                result.has_elastic = true;

                auto es_config_a = ElasticSketchWrapper::config_from_memory(static_cast<uint32_t>(mem_A));
                auto es_config_b = ElasticSketchWrapper::config_from_memory(static_cast<uint32_t>(mem_B));
                auto es_config_full = ElasticSketchWrapper::config_from_memory(static_cast<uint32_t>(memory_budget_bytes));

                cout << "\nProcessing Elastic Sketch A..." << endl;
                ElasticSketchWrapper elastic_A(es_config_a, shared_elastic_seed);
                timer.start();
                for (const auto &item : data_A) { elastic_A.update(item); }
                result.elastic_a.process_time_s = timer.stop_s();
                result.elastic_a.memory_bytes = elastic_A.get_max_memory_usage();
                cout << format("  Time: {} s, Memory: {} KiB\n", result.elastic_a.process_time_s, result.elastic_a.memory_bytes / 1024);

                cout << "\nProcessing Elastic Sketch B..." << endl;
                ElasticSketchWrapper elastic_B(es_config_b, shared_elastic_seed);
                timer.start();
                for (const auto &item : data_B) { elastic_B.update(item); }
                result.elastic_b.process_time_s = timer.stop_s();
                result.elastic_b.memory_bytes = elastic_B.get_max_memory_usage();
                cout << format("  Time: {} s, Memory: {} KiB\n", result.elastic_b.process_time_s, result.elastic_b.memory_bytes / 1024);

                cout << "\nMerging Elastic Sketch A and B into C..." << endl;
                timer.start();
                ElasticSketchWrapper elastic_C = ElasticSketchWrapper::merge(elastic_A, elastic_B);
                result.elastic_merge_time_s = timer.stop_s();
                result.elastic_c_merged.memory_bytes = elastic_C.get_max_memory_usage();
                if (result.elastic_c_merged.memory_bytes > memory_budget_bytes)
                {
                    throw runtime_error(format(
                        "Merged ElasticSketch exceeds the total memory budget: {} > {} bytes",
                        result.elastic_c_merged.memory_bytes, memory_budget_bytes));
                }
                cout << format("  Merge time: {} s, Memory: {} KiB\n", result.elastic_merge_time_s, result.elastic_c_merged.memory_bytes / 1024);

                cout << "\nProcessing Elastic Ground Truth Sketch D..." << endl;
                ElasticSketchWrapper elastic_D(es_config_full, shared_elastic_seed);
                timer.start();
                for (const auto &item : data_A) { elastic_D.update(item); }
                for (const auto &item : data_B) { elastic_D.update(item); }
                result.elastic_d_ground_truth.process_time_s = timer.stop_s();
                result.elastic_d_ground_truth.memory_bytes = elastic_D.get_max_memory_usage();
                cout << format("  Time: {} s, Memory: {} KiB\n", result.elastic_d_ground_truth.process_time_s, result.elastic_d_ground_truth.memory_bytes / 1024);

                cout << "\nCalculating ElasticSketch accuracy metrics..." << endl;
                compute_accuracy(elastic_A, true_freqs_A, result.elastic_a_vs_true_on_da);
                compute_accuracy(elastic_B, true_freqs_B, result.elastic_b_vs_true_on_db);
                compute_accuracy(elastic_C, true_freqs_all, result.elastic_c_vs_true_on_all);
                compute_accuracy(elastic_D, true_freqs_all, result.elastic_d_vs_true_on_all);
                cout << format("  Elastic A vs True on DA: ARE={}, AAE={}\n", result.elastic_a_vs_true_on_da.are, result.elastic_a_vs_true_on_da.aae);
                cout << format("  Elastic B vs True on DB: ARE={}, AAE={}\n", result.elastic_b_vs_true_on_db.are, result.elastic_b_vs_true_on_db.aae);
                cout << format("  Elastic C (merged) vs True on All: ARE={}, AAE={}\n", result.elastic_c_vs_true_on_all.are, result.elastic_c_vs_true_on_all.aae);
                cout << format("  Elastic D (ground truth) vs True on All: ARE={}, AAE={}\n", result.elastic_d_vs_true_on_all.are, result.elastic_d_vs_true_on_all.aae);

                result.elastic_c_item_frequencies.reserve(true_freqs_all.size());
                result.elastic_d_item_frequencies.reserve(true_freqs_all.size());
                for (auto &[key, true_freq] : true_freqs_all)
                {
                    MergeResult::ItemFrequency es_c_item_freq{key, true_freq, elastic_C.estimate(key)};
                    result.elastic_c_item_frequencies.push_back(es_c_item_freq);
                    MergeResult::ItemFrequency es_d_item_freq{key, true_freq, elastic_D.estimate(key)};
                    result.elastic_d_item_frequencies.push_back(es_d_item_freq);
                }
            }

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

    export_to_json(output_file, config, rs_config, ElasticSketchWrapper::config_from_memory(static_cast<uint32_t>(memory_budget_bytes)), all_results);
}

int main(int argc, char **argv)
{
    ConfigParser parser;
    MergeConfig merge_config;
    ReSketchConfig rs_config;

    MergeConfig::add_params_to_config_parser(merge_config, parser);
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

    run_merge_experiment(merge_config, rs_config);

    return 0;
}
