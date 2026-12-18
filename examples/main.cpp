#define DOCTEST_CONFIG_IMPLEMENT
#include "frequency_summary/frequency_summary_config.hpp"
#include "quantile_summary/quantile_summary_config.hpp"

#include "frequency_summary/cms_compressible.hpp"
#include "frequency_summary/count_min_sketch.hpp"
#include "frequency_summary/dynamic_sketch_wrapper.hpp"
#include "frequency_summary/elastic_sketch_wrapper.hpp"
#include "frequency_summary/geometric_sketch_wrapper.hpp"
#include "frequency_summary/resketch.hpp"
#include "frequency_summary/resketchv2.hpp"
#include "common.hpp"

#include "utils/ConfigParser.hpp"

#include "doctest.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace std;

// App Config
struct AppConfig
{
    uint64_t stream_size = 1000000;
    uint64_t stream_diversity = 10000;
    float zipf_param = 1.1;
    std::string dataset_type = "zipf";
    std::string caida_path = "data/CAIDA/caida_20180315-125910_5tuple.txt";
    std::string imc_path = "data/IMC/imc_data";
    uint64_t total_items = 1000000;

    static void add_params_to_config_parser(AppConfig &config, ConfigParser &parser)
    {
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_size", "1000000", &config.stream_size, false, "Total items in stream"));
        parser.AddParameter(new UnsignedInt64Parameter("app.stream_diversity", "10000", &config.stream_diversity, false, "Unique items in stream"));
        parser.AddParameter(new FloatParameter("app.zipf", "1.1", &config.zipf_param, false, "Zipfian param 'a'"));
        parser.AddParameter(new StringParameter("app.dataset_type", "zipf", &config.dataset_type, false, "Dataset type: zipf, caida, caida_full, or imc"));
        parser.AddParameter(new StringParameter("app.caida_path", "data/CAIDA/caida_20180315-125910_5tuple.txt", &config.caida_path, false, "Path to CAIDA data file"));
        parser.AddParameter(new StringParameter("app.imc_path", config.imc_path, &config.imc_path, false, "Path to IMC data file"));
        parser.AddParameter(new UnsignedInt64Parameter("app.total_items", "1000000", &config.total_items, false, "Total items to process (will repeat dataset if needed)"));
    }
    friend std::ostream &operator<<(std::ostream &os, const AppConfig &config)
    {
        ConfigPrinter<AppConfig>::print(os, config);
        return os;
    }
    auto to_tuple() const
    {
        return std::make_tuple(
            "stream_size", stream_size, "stream_diversity", stream_diversity, "zipf_param", zipf_param, "dataset_type", dataset_type, "caida_path", caida_path, "imc_path",
            imc_path, "total_items", total_items);
    }
};

// Evaluation result structure
struct EvaluationResult
{
    string name;
    double aae_top1pct = 0.0, are_top1pct = 0.0;
    double aae_top10pct = 0.0, are_top10pct = 0.0;
    double aae_all = 0.0, are_all = 0.0;
    double throughput = 0.0;
    uint32_t memory_kb = 0;
};

void print_results(const string &title, const vector<EvaluationResult> &results)
{
    cout << "\n--- " << title << " ---\n\n";
    cout << "+-------------------------+----------+------------+------------+------------+------------+------------+------------+------------+" << endl;
    cout << "| Sketch Name             | Mem (KB) | Tput(Mops) | AAE Top1%  | ARE Top1%  | AAE Top10% | ARE Top10% |   AAE All  |   ARE All  |" << endl;
    cout << "+-------------------------+----------+------------+------------+------------+------------+------------+------------+------------+" << endl;
    for (const auto &res : results)
    {
        cout << "| " << left << setw(24) << res.name << "| " << right << setw(8) << res.memory_kb << " | " << setw(10) << fixed << setprecision(2) << res.throughput << " | "
             << setw(10) << fixed << setprecision(2) << res.aae_top1pct << " | " << setw(9) << fixed << setprecision(2) << res.are_top1pct * 100.0 << "%"
             << " | " << setw(10) << fixed << setprecision(2) << res.aae_top10pct << " | " << setw(9) << fixed << setprecision(2) << res.are_top10pct * 100.0 << "%"
             << " | " << setw(10) << fixed << setprecision(2) << res.aae_all << " | " << setw(9) << fixed << setprecision(2) << res.are_all * 100.0 << "% |" << endl;
    }
    cout << "+--------------------------+----------+------------+------------+------------+------------+------------+------------+------------+" << endl;
}

template <typename SketchType>
EvaluationResult evaluate(const string &name, const SketchType &sketch, const map<uint64_t, uint64_t> &true_freqs, double duration_s, uint32_t stream_size)
{
    EvaluationResult res;
    res.name = name;
    res.memory_kb = sketch.get_max_memory_usage() / 1024;
    res.throughput = (duration_s > 0) ? ((static_cast<double>(stream_size) / duration_s) / 1000000.0) : 0;

    res.aae_top1pct = calculate_aae_top_percent(sketch, true_freqs, 1.0);
    res.are_top1pct = calculate_are_top_percent(sketch, true_freqs, 1.0);
    res.aae_top10pct = calculate_aae_top_percent(sketch, true_freqs, 10.0);
    res.are_top10pct = calculate_are_top_percent(sketch, true_freqs, 10.0);
    res.aae_all = calculate_aae_all_items(sketch, true_freqs);
    res.are_all = calculate_are_all_items(sketch, true_freqs);
    return res;
}

uint32_t estimate_resketch_memory_bytes(const ReSketchConfig &config)
{
    KLL sample_kll({config.kll_k});
    return static_cast<uint32_t>(static_cast<uint64_t>(config.width) * config.depth * sample_kll.get_max_memory_usage());
}

void scenario_2_resize(const AppConfig &conf, CountMinConfig cm_conf, KLLConfig kll_conf, ReSketchConfig rs_conf, GeometricSketchConfig gs_conf, DynamicSketchConfig ds_conf)
{
    vector<EvaluationResult> results;
    Timer timer;

    cout << "Loading data for resize scenario..." << endl;
    std::string resize_data_path = (conf.dataset_type == "imc") ? conf.imc_path : conf.caida_path;
    auto data = ::load_dataset(conf.dataset_type, resize_data_path, conf.stream_size, conf.stream_diversity, conf.zipf_param);
    auto true_freqs = get_true_freqs(data);
    cout << "Number of distinct items in stream: " << true_freqs.size() << " out of " << data.size() << " total items" << endl;

    // --- Create 2x size configs for static comparisons ---
    CountMinConfig cm_conf_x2 = cm_conf;
    cm_conf_x2.width *= 2;
    KLLConfig kll_conf_x2 = kll_conf;
    kll_conf_x2.k *= 2;
    ReSketchConfig rs_conf_x2 = rs_conf;
    rs_conf_x2.width *= 2;
    GeometricSketchConfig gs_conf_x2 = gs_conf;
    gs_conf_x2.width *= 2;
    DynamicSketchConfig ds_conf_x2 = ds_conf;
    ds_conf_x2.width *= 2;

    // --- Static Baselines ---
    {
        CountMinSketch s(cm_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("CM (1x)", s, true_freqs, duration, data.size()));
    }
    {
        CountMinSketch s(cm_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("CM (2x)", s, true_freqs, duration, data.size()));
    }
    {
        KLL s(kll_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("KLL (1x)", s, true_freqs, duration, data.size()));
    }
    {
        KLL s(kll_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("KLL (2x)", s, true_freqs, duration, data.size()));
    }
    {
        ReSketch s(rs_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ReSketch (1x)", s, true_freqs, duration, data.size()));
    }
    {
        ReSketch s(rs_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ReSketch (2x)", s, true_freqs, duration, data.size()));
    }
    // --- ReSketchV2 static baselines ---
    {
        ReSketchV2 s(rs_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ReSketchV2 (1x)", s, true_freqs, duration, data.size()));
    }
    {
        ReSketchV2 s(rs_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ReSketchV2 (2x)", s, true_freqs, duration, data.size()));
    }
    {
        GeometricSketchWrapper s(gs_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("GS (1x)", s, true_freqs, duration, data.size()));
    }
    {
        GeometricSketchWrapper s(gs_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("GS (2x)", s, true_freqs, duration, data.size()));
    }
    {
        DynamicSketchWrapper s(ds_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("DS (1x)", s, true_freqs, duration, data.size()));
    }
    {
        DynamicSketchWrapper s(ds_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("DS (2x)", s, true_freqs, duration, data.size()));
    }

    // --- Dynamic ReSketch: Expand mid-stream ---
    {
        ReSketch sketch(rs_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.expand(rs_conf.width * 2);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ReSketch (Expand)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic ReSketch: Shrink mid-stream ---
    {
        ReSketch sketch(rs_conf_x2);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.shrink(rs_conf.width);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ReSketch (Shrink)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic ReSketchV2: Expand mid-stream ---
    {
        ReSketchV2 sketch(rs_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.expand(rs_conf.width * 2);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ReSketchV2 (Expand)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic ReSketchV2: Shrink mid-stream ---
    {
        ReSketchV2 sketch(rs_conf_x2);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.shrink(rs_conf.width);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ReSketchV2 (Shrink)", sketch, true_freqs, total_duration, data.size()));
    }

    // --- Dynamic GeometricSketch: Expand mid-stream ---
    {
        GeometricSketchWrapper sketch(gs_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.expand(gs_conf.width * 2);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("GS (Expand)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic DynamicSketch: Expand mid-stream ---
    {
        DynamicSketchWrapper sketch(ds_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.expand(ds_conf.width * 2);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("DS (Expand)", sketch, true_freqs, total_duration, data.size()));
    }

    // --- ElasticSketch: Static baselines ---
    {
        uint32_t total_mem = estimate_resketch_memory_bytes(rs_conf);
        auto es_conf = ElasticSketchWrapper::config_from_memory(total_mem, 0.25f);
        ElasticSketchWrapper s(es_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ES (1x)", s, true_freqs, duration, data.size()));
    }
    {
        uint32_t total_mem = estimate_resketch_memory_bytes(rs_conf_x2);
        auto es_conf = ElasticSketchWrapper::config_from_memory(total_mem, 0.25f);
        ElasticSketchWrapper s(es_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("ES (2x)", s, true_freqs, duration, data.size()));
    }
    // --- Dynamic ElasticSketch: Expand heavy mid-stream ---
    {
        uint32_t total_mem = estimate_resketch_memory_bytes(rs_conf);
        auto es_conf = ElasticSketchWrapper::config_from_memory(total_mem, 0.25f);
        ElasticSketchWrapper sketch(es_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        // Expand heavy part
        uint64_t initial_mem = sketch.get_max_memory_usage();
        while (sketch.get_heavy_memory() * 2 + sketch.get_light_memory() <= initial_mem * 2) { sketch.expand_heavy(); }

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ES (Expand Heavy)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic ElasticSketch: Shrink light mid-stream ---
    {
        uint32_t total_mem = estimate_resketch_memory_bytes(rs_conf_x2);
        auto es_conf = ElasticSketchWrapper::config_from_memory(total_mem, 0.25f);
        ElasticSketchWrapper sketch(es_conf);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        // Shrink: compress heavy part repeatedly until memory is at or below 1× budget,
        // or until compress_heavy() returns false
        uint64_t target_mem = total_mem / 2;
        while (sketch.get_max_memory_usage() > target_mem)
        {
            if (!sketch.compress_heavy()) break;
        }

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("ES (Shrink Heavy)", sketch, true_freqs, total_duration, data.size()));
    }

    // --- CMSCompressible: Static baselines ---
    {
        CMSCompressible s(cm_conf);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("CMS_C (1x)", s, true_freqs, duration, data.size()));
    }
    {
        CMSCompressible s(cm_conf_x2);
        timer.start();
        for (const auto &i : data) s.update(i);
        double duration = timer.stop_s();
        results.push_back(evaluate("CMS_C (2x)", s, true_freqs, duration, data.size()));
    }
    // --- Dynamic CMSCompressible: Shrink (SUM) mid-stream ---
    {
        CMSCompressible sketch(cm_conf_x2);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.compress_in_place(cm_conf.width, CompressionMode::SUM);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("CMS_C (Shrink SUM)", sketch, true_freqs, total_duration, data.size()));
    }
    // --- Dynamic CMSCompressible: Shrink (MAX) mid-stream ---
    {
        CMSCompressible sketch(cm_conf_x2);
        double total_duration = 0;
        uint32_t halfway = data.size() / 2;

        timer.start();
        for (uint32_t i = 0; i < halfway; ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        sketch.compress_in_place(cm_conf.width, CompressionMode::MAX);

        timer.start();
        for (uint32_t i = halfway; i < data.size(); ++i) sketch.update(data[i]);
        total_duration += timer.stop_s();

        results.push_back(evaluate("CMS_C (Shrink MAX)", sketch, true_freqs, total_duration, data.size()));
    }

    print_results("SCENARIO 2: DYNAMIC RESIZING", results);
}

void scenario_frequency_comparison(
    const AppConfig &conf, CountMinConfig cm_conf, KLLConfig kll_conf, ReSketchConfig rs_conf, GeometricSketchConfig gs_conf, DynamicSketchConfig ds_conf)
{
    Timer timer;

    cout << "\nLoading data for frequency comparison..." << endl;
    std::string freq_data_path = (conf.dataset_type == "imc") ? conf.imc_path : conf.caida_path;
    auto data = ::load_dataset(conf.dataset_type, freq_data_path, conf.stream_size, conf.stream_diversity, conf.zipf_param);
    auto true_freqs = get_true_freqs(data);
    cout << "Number of distinct items in stream: " << true_freqs.size() << " out of " << data.size() << " total items" << endl;
    auto top50 = get_top_k_items(true_freqs, 50);
    auto random100 = get_random_items(true_freqs, 100);

    // Create sketches with the same configuration
    uint32_t total_mem = estimate_resketch_memory_bytes(rs_conf);

    CountMinSketch cm(cm_conf);
    KLL kll(kll_conf);
    ReSketch rs(rs_conf);
    ReSketchV2 rs_v2(rs_conf);
    GeometricSketchWrapper gs(gs_conf);
    DynamicSketchWrapper ds(ds_conf);
    auto es_conf = ElasticSketchWrapper::config_from_memory(total_mem, 0.25f);
    ElasticSketchWrapper es(es_conf);
    CMSCompressible cms_c(cm_conf);

    // Update all sketches with the data
    cout << "Updating sketches..." << endl;
    for (const auto &item : data)
    {
        cm.update(item);
        kll.update(item);
        rs.update(item);
        rs_v2.update(item);
        gs.update(item);
        ds.update(item);
        es.update(item);
        cms_c.update(item);
    }

    // Print frequency comparisons
    vector<string> sketch_names = {"CM", "KLL", "RS", "RSv2", "GS", "DS", "ES", "CMS_C"};

    cout << "\n=== FREQUENCY COMPARISON ===" << endl;
    print_frequency_comparison("Top-50 Items", top50, true_freqs, sketch_names, cm, kll, rs, rs_v2, gs, ds, es, cms_c);
    print_frequency_comparison("Random 100 Items", random100, true_freqs, sketch_names, cm, kll, rs, rs_v2, gs, ds, es, cms_c);
}

int main(int argc, char **argv)
{
    ConfigParser parser;
    AppConfig app_configs;
    CountMinConfig count_min_configs;
    KLLConfig kll_configs;
    ReSketchConfig resketch_configs;
    GeometricSketchConfig geometric_sketch_configs;
    DynamicSketchConfig dynamic_sketch_configs;
    ElasticSketchConfig elastic_sketch_configs;
    CountMinConfig cms_compress_configs;

    AppConfig::add_params_to_config_parser(app_configs, parser);
    CountMinConfig::add_params_to_config_parser(count_min_configs, parser);
    KLLConfig::add_params_to_config_parser(kll_configs, parser);
    ReSketchConfig::add_params_to_config_parser(resketch_configs, parser);
    GeometricSketchConfig::add_params_to_config_parser(geometric_sketch_configs, parser);
    DynamicSketchConfig::add_params_to_config_parser(dynamic_sketch_configs, parser);
    ElasticSketchConfig::add_params_to_config_parser(elastic_sketch_configs, parser);
    CountMinConfig::add_params_to_config_parser(cms_compress_configs, parser);

    if (argc > 1 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))
    {
        parser.PrintUsage();
        return 0;
    }
    if (argc > 1 && (string(argv[1]) == "--generate-doc"))
    {
        parser.PrintMarkdown();
        return 0;
    }

    Status s = parser.ParseCommandLine(argc, argv);
    if (!s.IsOK())
    {
        fprintf(stderr, "%s\n", s.ToString().c_str());
        return -1;
    }

    cout << app_configs;
    cout << count_min_configs;
    cout << kll_configs;
    cout << resketch_configs;
    cout << geometric_sketch_configs;
    cout << dynamic_sketch_configs;
    cout << elastic_sketch_configs;
    cout << cms_compress_configs;

    scenario_2_resize(app_configs, count_min_configs, kll_configs, resketch_configs, geometric_sketch_configs, dynamic_sketch_configs);

    scenario_frequency_comparison(app_configs, count_min_configs, kll_configs, resketch_configs, geometric_sketch_configs, dynamic_sketch_configs);

    return 0;
}
