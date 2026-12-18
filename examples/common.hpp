#pragma once

#include "frequency_summary/resketchv2.hpp"

#include <json/json.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;

// Timer class to measure execution time
class Timer
{
public:
    void start() { m_start = std::chrono::high_resolution_clock::now(); }
    double stop_s() const
    {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(end - m_start).count();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
};

// Data generation functions
std::vector<uint64_t> generate_zipf_data(uint64_t size, uint64_t diversity, double a, std::optional<uint64_t> seed = std::nullopt);
std::vector<uint64_t> read_caida_data(const std::string &path, uint64_t max_items);
std::vector<uint64_t> read_caida_full_data(const std::string &path, uint64_t max_items);
std::vector<uint64_t> read_imc_data(const std::string &path, uint64_t max_items);
std::vector<uint64_t> load_dataset(const std::string &dataset_type, const std::string &dataset_path, uint64_t stream_size, uint64_t stream_diversity, double zipf_param, std::optional<uint64_t> seed = std::nullopt);

// Frequency analysis functions
std::map<uint64_t, uint64_t> get_true_freqs(const std::vector<uint64_t> &data);
std::vector<uint64_t> get_top_k_items(const std::map<uint64_t, uint64_t> &freqs, int k);
std::vector<uint64_t> get_random_items(const std::map<uint64_t, uint64_t> &freqs, int count);
// Returns the items that are in the top p% by frequency (p in (0, 100]).
std::vector<uint64_t> get_top_percent_items(const std::map<uint64_t, uint64_t> &freqs, double p);
// Returns items in the percentile range (lo_pct, hi_pct] (lo exclusive, hi inclusive).
std::vector<uint64_t> get_percentile_range_items(const std::map<uint64_t, uint64_t> &freqs, double lo_pct, double hi_pct);

struct SketchMetrics
{
    double are = 0.0;
    double aae = 0.0;
    double are_variance = 0.0;
    double aae_variance = 0.0;
};

template <typename SketchType> SketchMetrics calculate_sketch_metrics(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs)
{
    SketchMetrics metrics;
    if (true_freqs.empty()) return metrics;

    double are_sum = 0.0;
    double are_sq_sum = 0.0;
    double aae_sum = 0.0;
    double aae_sq_sum = 0.0;
    size_t n = true_freqs.size();

    for (const auto &[item, true_freq] : true_freqs)
    {
        double est_freq = sketch.estimate(item);
        double abs_error = std::abs(est_freq - static_cast<double>(true_freq));
        double rel_error = (true_freq > 0) ? (abs_error / true_freq) : 0.0;

        are_sum += rel_error;
        are_sq_sum += rel_error * rel_error;
        aae_sum += abs_error;
        aae_sq_sum += abs_error * abs_error;
    }

    metrics.are = are_sum / n;
    metrics.aae = aae_sum / n;
    metrics.are_variance = (are_sq_sum / n) - (metrics.are * metrics.are);
    metrics.aae_variance = (aae_sq_sum / n) - (metrics.aae * metrics.aae);

    return metrics;
}

// Accuracy calculation functions
template <typename SketchType> double calculate_are_all_items(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs)
{
    if (true_freqs.empty()) return 0.0;
    double total_rel_error = 0.0;
    for (const auto &[item, true_freq] : true_freqs)
    {
        double est_freq = sketch.estimate(item);
        if (true_freq > 0) { total_rel_error += std::abs(est_freq - true_freq) / true_freq; }
    }
    return total_rel_error / true_freqs.size();
}

template <typename SketchType> double calculate_aae_all_items(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs)
{
    if (true_freqs.empty()) return 0.0;
    double total_abs_error = 0.0;
    for (const auto &[item, true_freq] : true_freqs)
    {
        double est_freq = sketch.estimate(item);
        total_abs_error += std::abs(est_freq - true_freq);
    }
    return total_abs_error / true_freqs.size();
}

// Variance calculation functions
template <typename SketchType> double calculate_are_variance(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double mean_are)
{
    if (true_freqs.empty()) return 0.0;
    double sum_sq = 0.0;
    for (const auto &[item, true_freq] : true_freqs)
    {
        double est_freq = sketch.estimate(item);
        double rel_error = (true_freq > 0) ? (std::abs(est_freq - true_freq) / true_freq) : 0.0;
        sum_sq += (rel_error - mean_are) * (rel_error - mean_are);
    }
    return sum_sq / true_freqs.size();
}

template <typename SketchType> double calculate_aae_variance(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double mean_aae)
{
    if (true_freqs.empty()) return 0.0;
    double sum_sq = 0.0;
    for (const auto &[item, true_freq] : true_freqs)
    {
        double est_freq = sketch.estimate(item);
        double abs_error = std::abs(est_freq - true_freq);
        sum_sq += (abs_error - mean_aae) * (abs_error - mean_aae);
    }
    return sum_sq / true_freqs.size();
}

// Pre-sorted frequency data for efficient metric calculation.
struct SortedFreqData
{
    std::vector<std::pair<uint64_t, uint64_t>> sorted_items;
    size_t top1_end;
    size_t mid_end;
};

namespace experiments
{
struct Checkpoint
{
    // Common fields
    uint64_t items_processed = 0;
    double throughput_mops = 0.0;
    double query_throughput_mops = 0.0;
    uint64_t memory_kb = 0;
    double are = 0.0;
    double aae = 0.0;
    double are_variance = 0.0;
    double aae_variance = 0.0;

    // Phase & tracking
    std::string phase;
    uint64_t items_in_phase = 0;

    // Percentiles
    double are_top1 = 0.0;
    double aae_top1 = 0.0;
    double are_mid = 0.0;
    double aae_mid = 0.0;
    double are_bot = 0.0;
    double aae_bot = 0.0;

    // Warmup & status flags
    bool is_warmup = false;
    bool geometric_cannot_shrink = false;
};
}   // namespace experiments

SortedFreqData precompute_freq_data(const std::map<uint64_t, uint64_t> &true_freqs);

// Compute all accuracy metrics for a sketch in a single pass over pre-sorted data.
// Fills in are, aae, are_variance, aae_variance, are_top1, aae_top1, are_mid, aae_mid, are_bot, aae_bot.
template <typename SketchType> void compute_checkpoint_metrics(const SketchType &sketch, const SortedFreqData &data, experiments::Checkpoint &cp)
{
    size_t n = data.sorted_items.size();
    if (n == 0) return;

    double are_sum = 0.0, are_sq = 0.0, aae_sum = 0.0, aae_sq = 0.0;
    double are_top1_sum = 0.0, aae_top1_sum = 0.0;
    double are_mid_sum = 0.0, aae_mid_sum = 0.0;
    double are_bot_sum = 0.0, aae_bot_sum = 0.0;
    size_t top1_cnt = 0, mid_cnt = 0, bot_cnt = 0;

    for (size_t i = 0; i < n; ++i)
    {
        auto [item, true_freq] = data.sorted_items[i];
        double est = sketch.estimate(item);
        double abs_err = std::abs(est - static_cast<double>(true_freq));
        double rel_err = (true_freq > 0) ? abs_err / true_freq : 0.0;

        are_sum += rel_err;
        are_sq += rel_err * rel_err;
        aae_sum += abs_err;
        aae_sq += abs_err * abs_err;

        if (i < data.top1_end)
        {
            are_top1_sum += rel_err;
            aae_top1_sum += abs_err;
            ++top1_cnt;
        }
        else if (i < data.mid_end)
        {
            are_mid_sum += rel_err;
            aae_mid_sum += abs_err;
            ++mid_cnt;
        }
        else
        {
            are_bot_sum += rel_err;
            aae_bot_sum += abs_err;
            ++bot_cnt;
        }
    }

    cp.are = are_sum / n;
    cp.aae = aae_sum / n;
    cp.are_variance = (are_sq / n) - (cp.are * cp.are);
    cp.aae_variance = (aae_sq / n) - (cp.aae * cp.aae);

    cp.are_top1 = (top1_cnt > 0) ? (are_top1_sum / top1_cnt) : 0.0;
    cp.aae_top1 = (top1_cnt > 0) ? (aae_top1_sum / top1_cnt) : 0.0;
    cp.are_mid = (mid_cnt > 0) ? (are_mid_sum / mid_cnt) : 0.0;
    cp.aae_mid = (mid_cnt > 0) ? (aae_mid_sum / mid_cnt) : 0.0;
    cp.are_bot = (bot_cnt > 0) ? (are_bot_sum / bot_cnt) : 0.0;
    cp.aae_bot = (bot_cnt > 0) ? (aae_bot_sum / bot_cnt) : 0.0;
}

// Top-K% accuracy on specific percentiles:  top 1%, top 1%–10%, top 10%–100%
// Keep both top_percent and percentile_range versions for flexibility in case we want to do different percentile splits in the future (e.g., top 0.1%, 0.1%–1%, etc.)
template <typename SketchType> double calculate_are_top_percent(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double p)
{
    auto top_items = get_top_percent_items(true_freqs, p);
    if (top_items.empty()) return 0.0;
    double total_rel_error = 0.0;
    for (const auto &item : top_items)
    {
        double est_freq = sketch.estimate(item);
        uint64_t true_freq = true_freqs.at(item);
        if (true_freq > 0) { total_rel_error += std::abs(est_freq - static_cast<double>(true_freq)) / true_freq; }
    }
    return total_rel_error / top_items.size();
}

template <typename SketchType> double calculate_aae_top_percent(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double p)
{
    auto top_items = get_top_percent_items(true_freqs, p);
    if (top_items.empty()) return 0.0;
    double total_abs_error = 0.0;
    for (const auto &item : top_items)
    {
        double est_freq = sketch.estimate(item);
        uint64_t true_freq = true_freqs.at(item);
        total_abs_error += std::abs(est_freq - static_cast<double>(true_freq));
    }
    return total_abs_error / top_items.size();
}

template <typename SketchType> double calculate_are_percentile_range(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double lo_pct, double hi_pct)
{
    auto items = get_percentile_range_items(true_freqs, lo_pct, hi_pct);
    if (items.empty()) return 0.0;
    double total_rel_error = 0.0;
    for (const auto &item : items)
    {
        double est_freq = sketch.estimate(item);
        uint64_t true_freq = true_freqs.at(item);
        if (true_freq > 0) { total_rel_error += std::abs(est_freq - static_cast<double>(true_freq)) / true_freq; }
    }
    return total_rel_error / items.size();
}

template <typename SketchType> double calculate_aae_percentile_range(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, double lo_pct, double hi_pct)
{
    auto items = get_percentile_range_items(true_freqs, lo_pct, hi_pct);
    if (items.empty()) return 0.0;
    double total_abs_error = 0.0;
    for (const auto &item : items)
    {
        double est_freq = sketch.estimate(item);
        uint64_t true_freq = true_freqs.at(item);
        total_abs_error += std::abs(est_freq - static_cast<double>(true_freq));
    }
    return total_abs_error / items.size();
}

// Frequency comparison printing
// Each sketch is passed with a name, and the function will print a comparison table with true frequency and estimated frequency from each sketch for the given items
template <typename... SketchTypes>
void print_frequency_comparison(
    const std::string &title, const std::vector<uint64_t> &items, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names,
    const SketchTypes &...sketches);

// Helper for the print_frequency_comparison variadic template
template <typename SketchType, typename... RestSketchTypes>
void print_frequency_comparison_impl(
    uint64_t item, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names, size_t idx, const SketchType &sketch,
    const RestSketchTypes &...rest);

void print_frequency_comparison_impl(uint64_t item, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names, size_t idx);

// Memory calculation functions
uint32_t calculate_width_from_memory_cm(uint64_t memory_bytes, uint32_t depth);
uint32_t calculate_width_from_memory_resketch(uint64_t memory_bytes, uint32_t depth, uint32_t kll_k);
uint32_t calculate_width_from_memory_geometric(uint64_t memory_bytes, uint32_t depth);
uint32_t calculate_width_from_memory_dynamic(uint64_t memory_bytes, uint32_t depth);
uint32_t calculate_width_from_memory_cms_compressible(uint64_t memory_bytes, uint32_t depth);

// File utilities
void create_directory(const std::string &path);

// Insert a timestamp string into a filename before its extension (e.g. "out.json" → "out_20260705_120000.json").
std::string make_timestamp_filename(const std::string &base_path, const std::string &timestamp);

// Serialize a full experiments::Checkpoint into a JSON object.
inline json checkpoint_to_json(const experiments::Checkpoint &cp)
{
    json cp_json;
    cp_json["phase"] = cp.phase;
    cp_json["items_processed"] = cp.items_processed;
    cp_json["items_in_phase"] = cp.items_in_phase;
    cp_json["throughput_mops"] = cp.throughput_mops;
    cp_json["query_throughput_mops"] = cp.query_throughput_mops;
    cp_json["memory_kb"] = cp.memory_kb;
    cp_json["are"] = cp.are;
    cp_json["aae"] = cp.aae;
    cp_json["are_top1"] = cp.are_top1;
    cp_json["aae_top1"] = cp.aae_top1;
    cp_json["are_mid"] = cp.are_mid;
    cp_json["aae_mid"] = cp.aae_mid;
    cp_json["are_bot"] = cp.are_bot;
    cp_json["aae_bot"] = cp.aae_bot;
    cp_json["are_variance"] = cp.are_variance;
    cp_json["aae_variance"] = cp.aae_variance;
    cp_json["geometric_cannot_shrink"] = cp.geometric_cannot_shrink;
    return cp_json;
}

// Ratio parsing: parses comma-separated ratio pairs (e.g. "1:9,3:7,5:5") into a vector of (a, b) pairs.
std::vector<std::pair<uint32_t, uint32_t>> parse_ratios(const std::string &ratios_str);

// Shared per-item frequency record used by merge and partition experiments.
struct ItemFrequency
{
    uint64_t key;
    uint64_t frequency;
    double estimated_frequency;
};

// Serialize accuracy fields from any struct with standard accuracy fields into a JSON object.
template <typename AccuracyType> json checkpoint_accuracy_to_json(const AccuracyType &acc)
{
    return {
        {"are", acc.are},           {"aae", acc.aae},         {"are_variance", acc.are_variance}, {"aae_variance", acc.aae_variance}, {"are_top1", acc.are_top1},
        {"aae_top1", acc.aae_top1}, {"are_mid", acc.are_mid}, {"aae_mid", acc.aae_mid},           {"are_bot", acc.are_bot},           {"aae_bot", acc.aae_bot},
    };
}

// Generic compute_accuracy: fills any struct with the standard accuracy fields
// (are, aae, are_variance, aae_variance, are_top1, aae_top1, are_mid, aae_mid, are_bot, aae_bot).
template <typename SketchType, typename AccuracyType> void compute_accuracy(const SketchType &sketch, const std::map<uint64_t, uint64_t> &true_freqs, AccuracyType &acc)
{
    auto sorted_data = precompute_freq_data(true_freqs);
    experiments::Checkpoint cp;
    compute_checkpoint_metrics(sketch, sorted_data, cp);
    acc.are = cp.are;
    acc.aae = cp.aae;
    acc.are_variance = cp.are_variance;
    acc.aae_variance = cp.aae_variance;
    acc.are_top1 = cp.are_top1;
    acc.aae_top1 = cp.aae_top1;
    acc.are_mid = cp.are_mid;
    acc.aae_mid = cp.aae_mid;
    acc.are_bot = cp.are_bot;
    acc.aae_bot = cp.aae_bot;
}

// Template implementations
template <typename SketchType, typename... RestSketchTypes>
void print_frequency_comparison_impl(
    uint64_t item, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names, size_t idx, const SketchType &sketch,
    const RestSketchTypes &...rest)
{
    // Print estimate for current sketch and current item
    double est_freq = sketch.estimate(item);
    std::cout << " | " << std::fixed << std::setprecision(0) << std::setw(10) << est_freq;

    // Recurse for remaining sketches
    print_frequency_comparison_impl(item, true_freqs, sketch_names, idx + 1, rest...);
}

template <typename... SketchTypes>
void print_frequency_comparison(
    const std::string &title, const std::vector<uint64_t> &items, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names,
    const SketchTypes &...sketches)
{
    std::cout << "\n--- " << title << " ---\n\n";

    // Print header
    std::cout << "+------+--------------";
    for (size_t i = 0; i < sketch_names.size(); ++i) { std::cout << "+------------"; }
    std::cout << "+" << std::endl;

    std::cout << "| Rank | True Freq    ";
    for (const auto &name : sketch_names) { std::cout << "| " << std::left << std::setw(10) << name << " "; }
    std::cout << "|" << std::endl;

    std::cout << "+------+--------------";
    for (size_t i = 0; i < sketch_names.size(); ++i) { std::cout << "+------------"; }
    std::cout << "+" << std::endl;

    // Print data rows
    for (size_t i = 0; i < items.size(); ++i)
    {
        uint64_t item = items[i];
        auto it = true_freqs.find(item);
        uint64_t true_freq = (it != true_freqs.end()) ? it->second : 0;

        std::cout << "| " << std::right << std::setw(4) << (i + 1) << " | " << std::setw(12) << true_freq;
        print_frequency_comparison_impl(item, true_freqs, sketch_names, 0, sketches...);
        std::cout << " |" << std::endl;
    }

    std::cout << "+------+--------------";
    for (size_t i = 0; i < sketch_names.size(); ++i) { std::cout << "+------------"; }
    std::cout << "+" << std::endl;
}
