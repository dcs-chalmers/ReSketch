#pragma once

#include "quantile_summary_config.hpp"

#include "frequency_summary/frequency_summary.hpp"
#include "quantile_summary.hpp"

#include <kll/kll_sketch.hpp>

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using fingerprint_t = uint32_t;

// Adapter class that inherits from both QuantileSummary and FrequencySummary and uses Apache DataSketches KLL internally
template <typename fingerprint_t> class KLLImpl : public QuantileSummary, public FrequencySummary
{
    static_assert(std::is_same_v<fingerprint_t, uint32_t> || std::is_same_v<fingerprint_t, uint64_t>, "KLL fingerprint_t must be uint32_t or uint64_t");
    static_assert(std::is_unsigned_v<fingerprint_t>, "KLL fingerprint_t must be unsigned");

public:
    using fingerprint_type = fingerprint_t;

    explicit KLLImpl(const KLLConfig &config) : m_config(config), m_sketch(static_cast<uint16_t>(config.k)) {}

    KLLImpl() : m_config({30}), m_sketch(30) {}

    // Copy constructor
    KLLImpl(const KLLImpl &other) : m_config(other.m_config), m_sketch(other.m_sketch) {}

    KLLImpl &operator=(const KLLImpl &other)
    {
        if (this == &other) return *this;
        m_config = other.m_config;
        m_sketch = other.m_sketch;
        return *this;
    }

    // Move constructor and assignment
    KLLImpl(KLLImpl &&other) noexcept = default;
    KLLImpl &operator=(KLLImpl &&other) noexcept = default;

    // QuantileSummary interface
    void update(uint64_t item) override { m_sketch.update(to_fingerprint(item)); }

    void merge(const QuantileSummary &other) override
    {
        const auto *other_kll = dynamic_cast<const KLLImpl *>(&other);
        if (!other_kll) { throw std::invalid_argument("Can only merge KLL with another KLL."); }
        merge(*other_kll);
    }

    void merge(const KLLImpl &other_kll)
    {
        if (m_config.k != other_kll.m_config.k) { throw std::invalid_argument("KLL sketches must have the same k parameter to be merged."); }
        m_sketch.merge(other_kll.m_sketch);
    }

    double get_rank(uint64_t value) const override
    {
        if (m_sketch.is_empty()) return 0.0;
        return m_sketch.get_rank(to_fingerprint(value));
    }

    // FrequencySummary interface
    double estimate(uint64_t item) const override { return m_sketch.estimate(to_fingerprint(item)); }

    // Additional methods
    const KLLConfig &get_config() const { return m_config; }

    double get_count_in_range(uint64_t start_h, uint64_t end_h) const { return m_sketch.get_count_in_range(to_fingerprint(start_h), to_fingerprint(end_h)); }

    KLLImpl rebuild(uint64_t start_h, uint64_t end_h) const
    {
        KLLImpl new_kll(m_config);
        new_kll.m_sketch = m_sketch.rebuild(to_fingerprint(start_h), to_fingerprint(end_h));
        return new_kll;
    }

    void for_each_summarized_item(const std::function<void(uint64_t item, uint64_t weight)> &func) const
    {
        m_sketch.for_each_summarized_item(
            [&func](fingerprint_t item, uint64_t weight)
            {
                func(static_cast<uint64_t>(item), weight);
            });
    }

    // Construct KLL from weighted items without intermediate compaction
    static KLLImpl construct_from_weighted_items(const std::vector<std::pair<uint64_t, uint64_t>> &weighted_items, const KLLConfig &config)
    {
        std::vector<std::pair<fingerprint_t, uint64_t>> fingerprint_items;
        fingerprint_items.reserve(weighted_items.size());
        for (const auto &[item, weight] : weighted_items) { fingerprint_items.emplace_back(to_fingerprint(item), weight); }

        KLLImpl result(config);
        result.m_sketch = datasketches::kll_sketch<fingerprint_t>::construct_from_weighted_items(fingerprint_items, static_cast<uint16_t>(config.k));
        return result;
    }

    // NOTE: actually apache datasketches KLL does not provide a way to set c explicitly
    uint64_t get_max_memory_usage() const override
    {
        // The total number of items stored across all compactors is bounded by ~3*k.
        // This comes from the sum of the geometric series of capacities: k / (1 - c).
        // For c = 2/3, this is k / (1/3) = 3k.
        uint32_t max_stored_items = static_cast<uint32_t>(std::ceil(m_config.k / (1.0 - 2.0 / 3.0)));
        return static_cast<uint64_t>(max_stored_items) * sizeof(fingerprint_t);
    }

    static uint32_t calculate_max_k(uint32_t total_memory_bytes, double c = 2.0 / 3.0)
    {
        const uint32_t item_size = sizeof(fingerprint_t);
        if (total_memory_bytes < item_size || (1.0 - c) <= 0) { return 0; }

        uint32_t max_storable_items = total_memory_bytes / item_size;
        double k = static_cast<double>(max_storable_items) * (1.0 - c);

        return static_cast<uint32_t>(std::floor(k));
    }

    // Access to underlying sketch
    const datasketches::kll_sketch<fingerprint_t> &get_sketch() const { return m_sketch; }
    datasketches::kll_sketch<fingerprint_t> &get_sketch() { return m_sketch; }

    bool is_empty() const { return m_sketch.is_empty(); }
    uint64_t get_n() const { return m_sketch.get_n(); }
    uint32_t get_k() const { return m_sketch.get_k(); }
    uint32_t get_num_retained() const { return m_sketch.get_num_retained(); }
    uint8_t get_num_levels() const { return m_sketch.get_num_levels(); }

    // Serialization methods
    std::vector<uint8_t> serialize() const override
    {
        datasketches::serde<fingerprint_t> sd;
        return m_sketch.serialize(0, sd);
    }

    static KLLImpl deserialize(const std::vector<uint8_t> &bytes, const KLLConfig &config)
    {
        datasketches::serde<fingerprint_t> sd;
        KLLImpl kll(config);
        kll.m_sketch = datasketches::kll_sketch<fingerprint_t>::deserialize(bytes.data(), bytes.size(), sd);
        return kll;
    }

    friend std::ostream &operator<<(std::ostream &os, const KLLImpl &kll)
    {
        os << "KLL Sketch (Apache DataSketches):" << std::endl;
        os << "  k: " << kll.m_config.k << std::endl;
        os << "  count: " << kll.m_sketch.get_n() << std::endl;
        os << "  num_levels: " << static_cast<int>(kll.m_sketch.get_num_levels()) << std::endl;
        return os;
    }

    // For debugging
    int count_compress = 0;
    double total_compress_time = 0.0;

private:
    static fingerprint_t to_fingerprint(uint64_t value) { return static_cast<fingerprint_t>(value); }

    KLLConfig m_config;
    datasketches::kll_sketch<fingerprint_t> m_sketch;
};

using KLL = KLLImpl<fingerprint_t>;
