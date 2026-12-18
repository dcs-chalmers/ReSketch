#include "common.hpp"

#include "frequency_summary/cms_compressible.hpp"
#include "frequency_summary/count_min_sketch.hpp"
#include "frequency_summary/dynamic_sketch_wrapper.hpp"
#include "frequency_summary/geometric_sketch_wrapper.hpp"
#include "hash/xxhash64.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <sys/stat.h>

std::vector<uint64_t> generate_zipf_data(uint64_t size, uint64_t diversity, double a, std::optional<uint64_t> seed)
{
    std::vector<double> pdf(diversity);
    double sum = 0.0;
    for (uint64_t i = 1; i <= diversity; ++i)
    {
        pdf[i - 1] = 1.0 / std::pow(static_cast<double>(i), a);
        sum += pdf[i - 1];
    }
    for (uint64_t i = 0; i < diversity; ++i) { pdf[i] /= sum; }
    std::discrete_distribution<uint64_t> dist(pdf.begin(), pdf.end());
    std::mt19937_64 rng(seed ? *seed : std::random_device{}());
    std::vector<uint64_t> data;
    data.reserve(size);
    for (uint64_t i = 0; i < size; ++i) { data.push_back(dist(rng)); }
    return data;
}

std::vector<uint64_t> read_caida_data(const std::string &path, uint64_t max_items)
{
    std::vector<uint64_t> data;
    std::ifstream file(path);
    if (!file.is_open())
    {
        std::cerr << "Error: Cannot open CAIDA file: " << path << std::endl;
        return data;
    }

    std::string line;
    uint64_t count = 0;
    while (std::getline(file, line) && count < max_items)
    {
        uint64_t ip_as_int = 0;

        unsigned int a, b, c, d;
        if (sscanf(line.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d) == 4)
        {
            ip_as_int = ((uint64_t) a << 24) | ((uint64_t) b << 16) | ((uint64_t) c << 8) | (uint64_t) d;
            data.push_back(ip_as_int);
            count++;
        }
        else
        {
            std::stringstream ss(line);
            if (ss >> ip_as_int)
            {
                data.push_back(ip_as_int);
                count++;
            }
        }
    }
    file.close();
    std::cout << "Read " << data.size() << " items from CAIDA file." << std::endl;
    return data;
}

std::vector<uint64_t> read_caida_full_data(const std::string &path, uint64_t max_items)
{
    std::vector<uint64_t> data;
    std::ifstream file(path);
    if (!file.is_open())
    {
        std::cerr << "Error: Cannot open CAIDA 5-tuple file: " << path << std::endl;
        return data;
    }

    std::string line;
    uint64_t count = 0;
    while (std::getline(file, line) && count < max_items)
    {
        // Format: srcIP srcPort dstIP dstPort protocol
        // e.g.: 237.241.130.105 443 138.152.126.178 33195 6
        unsigned int sip_a, sip_b, sip_c, sip_d, src_port;
        unsigned int dip_a, dip_b, dip_c, dip_d, dst_port;
        unsigned int protocol;

        int matched = sscanf(line.c_str(), "%u.%u.%u.%u %u %u.%u.%u.%u %u %u", &sip_a, &sip_b, &sip_c, &sip_d, &src_port, &dip_a, &dip_b, &dip_c, &dip_d, &dst_port, &protocol);
        if (matched != 11) continue;

        // srcIP (4B) | dstIP (4B) | srcPort (2B) | dstPort (2B) | protocol (1B)
        uint32_t src_ip = (sip_a << 24) | (sip_b << 16) | (sip_c << 8) | sip_d;
        uint32_t dst_ip = (dip_a << 24) | (dip_b << 16) | (dip_c << 8) | dip_d;
        uint16_t sp = static_cast<uint16_t>(src_port);
        uint16_t dp = static_cast<uint16_t>(dst_port);
        uint8_t proto = static_cast<uint8_t>(protocol);

        // Pack into FIVE_TUPLE layout (13 bytes) and hash with XXH64
        struct __attribute__((packed))
        {
            uint32_t src_ip;
            uint32_t dst_ip;
            uint16_t src_port;
            uint16_t dst_port;
            uint8_t protocol;
        } tuple{src_ip, dst_ip, sp, dp, proto};

        data.push_back(XXHash64::hash(&tuple, sizeof(tuple), 0));
        count++;
    }
    file.close();
    std::cout << "Read " << data.size() << " 5-tuple flows from CAIDA full file (hashed to uint64_t)." << std::endl;
    return data;
}

std::vector<uint64_t> read_imc_data(const std::string &path, uint64_t max_items)
{
    std::vector<uint64_t> data;
    std::ifstream file(path);
    if (!file.is_open())
    {
        std::cerr << "Error: Cannot open IMC 5-tuple file: " << path << std::endl;
        return data;
    }

    std::string line;
    uint64_t count = 0;
    while (std::getline(file, line) && count < max_items)
    {
        // Format: srcIP srcPort dstIP dstPort protocol
        // e.g.: 41.177.117.184 1618 41.177.3.224 51332 6
        unsigned int sip_a, sip_b, sip_c, sip_d, src_port;
        unsigned int dip_a, dip_b, dip_c, dip_d, dst_port;
        unsigned int protocol;

        int matched = sscanf(line.c_str(), "%u.%u.%u.%u %u %u.%u.%u.%u %u %u", &sip_a, &sip_b, &sip_c, &sip_d, &src_port, &dip_a, &dip_b, &dip_c, &dip_d, &dst_port, &protocol);
        if (matched != 11) continue;

        // srcIP (4B) | dstIP (4B) | srcPort (2B) | dstPort (2B) | protocol (1B)
        uint32_t src_ip = (sip_a << 24) | (sip_b << 16) | (sip_c << 8) | sip_d;
        uint32_t dst_ip = (dip_a << 24) | (dip_b << 16) | (dip_c << 8) | dip_d;
        uint16_t sp = static_cast<uint16_t>(src_port);
        uint16_t dp = static_cast<uint16_t>(dst_port);
        uint8_t proto = static_cast<uint8_t>(protocol);

        // Pack into FIVE_TUPLE layout (13 bytes) and hash with XXH64
        struct __attribute__((packed))
        {
            uint32_t src_ip;
            uint32_t dst_ip;
            uint16_t src_port;
            uint16_t dst_port;
            uint8_t protocol;
        } tuple{src_ip, dst_ip, sp, dp, proto};

        data.push_back(XXHash64::hash(&tuple, sizeof(tuple), 0));
        count++;
    }
    file.close();
    std::cout << "Read " << data.size() << " 5-tuple flows from IMC file (hashed to uint64_t)." << std::endl;
    return data;
}

// Cache for deterministic datasets (caida, caida_full, imc) to avoid re-reading
static std::map<std::string, std::vector<uint64_t>> g_dataset_cache;

std::vector<uint64_t> load_dataset(const std::string &dataset_type, const std::string &dataset_path, uint64_t stream_size, uint64_t stream_diversity, double zipf_param, std::optional<uint64_t> seed)
{
    bool is_deterministic = (dataset_type == "caida" || dataset_type == "caida_full" || dataset_type == "imc");

    // Return cached copy if available
    if (is_deterministic)
    {
        std::string key = dataset_type + "|" + dataset_path + "|" + std::to_string(stream_size);
        auto it = g_dataset_cache.find(key);
        if (it != g_dataset_cache.end())
        {
            std::cout << "Reusing cached " << dataset_type << " dataset (" << it->second.size() << " items)" << std::endl;
            return it->second;
        }
    }

    std::vector<uint64_t> data;
    if (dataset_type == "caida")
    {
        std::cout << "Reading CAIDA data from " << dataset_path << std::endl;
        data = read_caida_data(dataset_path, stream_size);
        if (data.empty()) std::cerr << "Error: Failed to read CAIDA data from " << dataset_path << std::endl;
    }
    else if (dataset_type == "caida_full")
    {
        std::cout << "Reading CAIDA 5-tuple data from " << dataset_path << std::endl;
        data = read_caida_full_data(dataset_path, stream_size);
        if (data.empty()) std::cerr << "Error: Failed to read CAIDA 5-tuple data from " << dataset_path << std::endl;
    }
    else if (dataset_type == "imc")
    {
        std::cout << "Reading IMC 5-tuple data from " << dataset_path << std::endl;
        data = read_imc_data(dataset_path, stream_size);
        if (data.empty()) std::cerr << "Error: Failed to read IMC 5-tuple data from " << dataset_path << std::endl;
    }
    else if (dataset_type == "zipf")
    {
        std::cout << "Generating Zipf data (size=" << stream_size << ", diversity=" << stream_diversity << ", zipf=" << zipf_param << ")..." << std::endl;
        data = generate_zipf_data(stream_size, stream_diversity, zipf_param, seed);
    }
    else
    {
        std::cerr << "Error: Unknown dataset type: " << dataset_type << std::endl;
        std::exit(1);
    }

    if (!data.empty())
    {
        uint64_t distinct = get_true_freqs(data).size();
        std::cout << "Loaded " << data.size() << " items, " << distinct << " distinct" << std::endl;
    }

    if (is_deterministic && !data.empty())
    {
        std::string key = dataset_type + "|" + dataset_path + "|" + std::to_string(stream_size);
        g_dataset_cache[key] = data;
    }

    return data;
}

uint32_t calculate_width_from_memory_cm(uint64_t memory_bytes, uint32_t depth)
{
    if (depth == 0) return 0;
    return CountMinSketch::calculate_max_width(memory_bytes, depth);
}

uint32_t calculate_width_from_memory_resketch(uint64_t memory_bytes, uint32_t depth, uint32_t kll_k)
{
    if (depth == 0) return 0;
    return ReSketchV2::calculate_max_width(memory_bytes, depth, kll_k);
}

uint32_t calculate_width_from_memory_geometric(uint64_t memory_bytes, uint32_t depth)
{
    if (depth == 0) return 0;
    return GeometricSketchWrapper::calculate_max_width(memory_bytes, depth);
}

uint32_t calculate_width_from_memory_dynamic(uint64_t memory_bytes, uint32_t depth)
{
    if (depth == 0) return 0;
    return DynamicSketchWrapper::calculate_max_width(memory_bytes, depth);
}

uint32_t calculate_width_from_memory_cms_compressible(uint64_t memory_bytes, uint32_t depth)
{
    if (depth == 0) return 0;
    return CMSCompressible::calculate_max_width(memory_bytes, depth);
}

void create_directory(const std::string &path)
{
    uint32_t pos = path.find_last_of('/');
    if (pos != std::string::npos)
    {
        std::string dir = path.substr(0, pos);
        mkdir(dir.c_str(), 0755);
    }
}

std::vector<std::pair<uint32_t, uint32_t>> parse_ratios(const std::string &ratios_str)
{
    std::vector<std::pair<uint32_t, uint32_t>> ratios;
    std::stringstream ss(ratios_str);
    std::string token;
    while (std::getline(ss, token, ','))
    {
        size_t colon = token.find(':');
        if (colon == std::string::npos) continue;
        uint32_t a = std::stoul(token.substr(0, colon));
        uint32_t b = std::stoul(token.substr(colon + 1));
        if (a == 0 || b == 0) continue;
        ratios.push_back({a, b});
    }
    if (ratios.empty()) { ratios.push_back({5, 5}); }
    return ratios;
}

std::map<uint64_t, uint64_t> get_true_freqs(const std::vector<uint64_t> &data)
{
    std::map<uint64_t, uint64_t> freqs;
    for (const auto &item : data) { freqs[item]++; }
    return freqs;
}

std::vector<uint64_t> get_top_k_items(const std::map<uint64_t, uint64_t> &freqs, int k)
{
    std::vector<std::pair<uint64_t, uint64_t>> sorted_freqs(freqs.begin(), freqs.end());
    std::sort(
        sorted_freqs.begin(), sorted_freqs.end(),
        [](const auto &a, const auto &b)
        {
            return a.second > b.second;
        });
    std::vector<uint64_t> top_items;
    top_items.reserve(std::min(static_cast<size_t>(k), sorted_freqs.size()));
    for (int i = 0; i < k && i < static_cast<int>(sorted_freqs.size()); ++i) { top_items.push_back(sorted_freqs[i].first); }
    return top_items;
}

std::vector<uint64_t> get_random_items(const std::map<uint64_t, uint64_t> &freqs, int count)
{
    std::vector<uint64_t> all_items;
    all_items.reserve(freqs.size());
    for (const auto &[item, freq] : freqs) { all_items.push_back(item); }

    // Shuffle and take first 'count' items
    std::random_device rd;
    std::mt19937_64 rng(rd());
    std::shuffle(all_items.begin(), all_items.end(), rng);

    int actual_count = std::min(count, static_cast<int>(all_items.size()));
    return std::vector<uint64_t>(all_items.begin(), all_items.begin() + actual_count);
}

std::vector<uint64_t> get_top_percent_items(const std::map<uint64_t, uint64_t> &freqs, double p)
{
    size_t k = static_cast<size_t>(std::ceil(freqs.size() * p / 100.0));
    return get_top_k_items(freqs, static_cast<int>(std::max(k, size_t{1})));
}

std::vector<uint64_t> get_percentile_range_items(const std::map<uint64_t, uint64_t> &freqs, double lo_pct, double hi_pct)
{
    // Sort all items by frequency descending
    std::vector<std::pair<uint64_t, uint64_t>> sorted(freqs.begin(), freqs.end());
    std::sort(
        sorted.begin(), sorted.end(),
        [](const auto &a, const auto &b)
        {
            return a.second > b.second;
        });

    size_t n = sorted.size();
    size_t lo_idx = (lo_pct <= 0.0) ? 0 : static_cast<size_t>(std::ceil(n * lo_pct / 100.0));
    size_t hi_idx = static_cast<size_t>(std::ceil(n * hi_pct / 100.0));
    if (lo_idx >= n) return {};
    if (hi_idx > n) hi_idx = n;
    if (lo_idx >= hi_idx) return {};

    std::vector<uint64_t> result;
    result.reserve(hi_idx - lo_idx);
    for (size_t i = lo_idx; i < hi_idx; ++i) { result.push_back(sorted[i].first); }
    return result;
}

void print_frequency_comparison_impl(uint64_t item, const std::map<uint64_t, uint64_t> &true_freqs, const std::vector<std::string> &sketch_names, size_t idx)
{
    // Base case: do nothing
}

SortedFreqData precompute_freq_data(const std::map<uint64_t, uint64_t> &true_freqs)
{
    SortedFreqData data;
    data.sorted_items.assign(true_freqs.begin(), true_freqs.end());
    std::sort(
        data.sorted_items.begin(), data.sorted_items.end(),
        [](const auto &a, const auto &b)
        {
            return a.second > b.second;
        });

    size_t n = data.sorted_items.size();
    data.top1_end = std::max(size_t{1}, static_cast<size_t>(std::ceil(n * 1.0 / 100.0)));
    data.mid_end = std::max(data.top1_end, static_cast<size_t>(std::ceil(n * 10.0 / 100.0)));
    if (data.top1_end > n) data.top1_end = n;
    if (data.mid_end > n) data.mid_end = n;
    return data;
}

std::string make_timestamp_filename(const std::string &base_path, const std::string &timestamp)
{
    std::string output = base_path;
    size_t ext_pos = output.find_last_of('.');
    if (ext_pos != std::string::npos) { output = output.substr(0, ext_pos) + "_" + timestamp + output.substr(ext_pos); }
    else
    {
        output += "_" + timestamp;
    }
    return output;
}
