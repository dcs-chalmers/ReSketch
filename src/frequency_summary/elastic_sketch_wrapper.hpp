#pragma once

#include "frequency_summary_config.hpp"

#include "frequency_summary.hpp"

#include "BOBHash32.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

/// ElasticSketch, Yang et al., SIGCOMM 2018.
///
/// Heavy part: hash table with Ostracism eviction (lambda=8).
/// Light part: Count-Min Sketch (8-bit counters, d=4 by default).
/// 8 entries per bucket (7 valid + 1 guard at vals[-1]).
///
/// Extensions beyond the original code:
/// - expand_heavy(): double the heavy part (paper §3.4) and expand_heavy_to(): expand to an arbitrary multiple of current size (for merge) (also §3.4)
/// - compress_heavy(): halve the heavy part (paper §3.4): merge bucket pairs, keep the larger key, evict the smaller to light part
/// - merge(): merge two ElasticSketches with compatible hash functions
class ElasticSketchWrapper : public FrequencySummary
{
public:
    enum class CompressionMode
    {
        SUM,
        MAX
    };

    using Config = ElasticSketchConfig;

private:
    struct HeavyBucket
    {
        std::vector<uint32_t> keys;
        std::vector<uint32_t> vals;

        HeavyBucket() = default;
        explicit HeavyBucket(uint32_t entries) : keys(entries, 0), vals(entries, 0) {}
    };

    ElasticSketchConfig m_config;

    // Heavy part
    std::vector<HeavyBucket> m_heavy_buckets;
    uint32_t m_heavy_bucket_num;

    // Light part: d rows of 8-bit counters
    std::vector<std::vector<uint8_t>> m_light_counters;
    uint32_t m_light_width;
    uint32_t m_light_depth;
    mutable std::vector<BOBHash32> m_light_hashers;
    uint32_t m_light_seed;

    // Memory tracking
    uint32_t m_heavy_memory;
    uint32_t m_light_memory;
    uint32_t m_guard_idx;   // entries_per_bucket - 1, last vals is guard

    static constexpr uint32_t FLAG_BIT = 0x80000000;   // eviction-flag bit on heavy-part counters

    // Extract the actual counter value (lower 31 bits), stripping the flag bit.
    static uint32_t get_counter_val(uint32_t val) { return val & 0x7FFFFFFF; }
    // Check whether the eviction flag (MSB) is set on a heavy-part counter.
    static bool highest_bit_is_1(uint32_t val) { return (val & FLAG_BIT) != 0; }

public:
    explicit ElasticSketchWrapper(const ElasticSketchConfig &config) : m_config(config)
    {
        _init_from_config(std::random_device{}());
        m_light_seed = 0;   // random
    }

    /// Seed-based constructor for deterministic hash initialization (enables merge).
    explicit ElasticSketchWrapper(const ElasticSketchConfig &config, uint32_t seed) : m_config(config)
    {
        _init_from_config(seed);
        m_light_seed = seed;
    }

    /// Constructor with explicit sizes (used during deserialization and merge).
    ElasticSketchWrapper(uint32_t heavy_bucket_num, uint32_t entries_per_bucket, uint32_t lambda, uint32_t light_depth, uint32_t light_width, uint32_t light_seed)
        : m_heavy_bucket_num(heavy_bucket_num), m_light_width(light_width), m_light_depth(light_depth), m_light_seed(light_seed)
    {
        m_config.entries_per_bucket = entries_per_bucket;
        m_config.lambda = lambda;
        m_config.light_depth = light_depth;

        m_guard_idx = entries_per_bucket - 1;

        uint32_t bucket_size_bytes = entries_per_bucket * 2 * sizeof(uint32_t);
        m_heavy_memory = m_heavy_bucket_num * bucket_size_bytes;
        m_light_memory = m_light_width * m_light_depth;
        m_config.total_memory_bytes = m_heavy_memory + m_light_memory;
        m_config.heavy_ratio = static_cast<float>(m_heavy_memory) / m_config.total_memory_bytes;

        m_heavy_buckets.resize(m_heavy_bucket_num, HeavyBucket(entries_per_bucket));
        m_light_counters.resize(m_light_depth);
        for (auto &row : m_light_counters) row.resize(m_light_width, 0);

        std::mt19937_64 rng(light_seed);
        m_light_hashers.reserve(m_light_depth);
        for (uint32_t d = 0; d < m_light_depth; ++d) m_light_hashers.emplace_back(rng() % MAX_PRIME32);
    }

    // ==================== Data Operations ====================

    void update(uint64_t item) override
    {
        uint32_t key = static_cast<uint32_t>(item);
        uint32_t fp = key;
        uint32_t pos = _heavy_bucket_pos(fp);

        // Try to insert into heavy part
        uint32_t swap_key = 0;
        uint32_t swap_val = 0;
        int result = _heavy_insert(pos, fp, swap_key, swap_val, 1);

        switch (result)
        {
        case 0:   // Inserted or incremented in heavy part
            return;
        case 1:   // Evicted a flow, insert evicted into light part
            if (highest_bit_is_1(swap_val))
            {
                // Evicted flow had flag=true, insert its count into light part
                _light_insert(swap_key, get_counter_val(swap_val));
            }
            else
            {
                // Evicted flow had flag=false, swap_insert (set to max of current and swap_val)
                _light_swap_insert(swap_key, swap_val);
            }
            return;
        case 2:   // Not inserted into heavy, insert into light part with count 1
            _light_insert(static_cast<uint32_t>(item));
            return;
        }
    }

    double estimate(uint64_t item) const override
    {
        uint32_t key = static_cast<uint32_t>(item);
        uint32_t fp = key;
        uint32_t pos = _heavy_bucket_pos(fp);

        uint32_t heavy_result = _heavy_query(pos, fp);

        // Not in heavy part, or flag=true (some counts in light part)
        if (heavy_result == 0 || highest_bit_is_1(heavy_result))
        {
            int light_result = _light_query(item);
            return static_cast<double>(get_counter_val(heavy_result) + light_result);
        }
        // In heavy part with flag=false: exact count
        return static_cast<double>(heavy_result);
    }

    // ==================== Expand (Heavy Part Doubling) ====================
    // Paper §3.4: "Copy operation": doubles the heavy part.
    // Relies on Lemma 3.2: (i%w)%w' = i%w' when w' divides w.
    // After doubling, flows in wrong bucket are cleaned incrementally.

    void expand_heavy()
    {
        uint32_t old_bucket_num = m_heavy_bucket_num;
        uint32_t new_bucket_num = old_bucket_num * 2;

        // Create new heavy part with doubled size
        std::vector<HeavyBucket> new_buckets(new_bucket_num, HeavyBucket(m_config.entries_per_bucket));

        // Copy all entries from old buckets to new buckets (same position initially)
        // Per Lemma 3.2: old bucket i maps to new bucket i (the copy)
        for (uint32_t i = 0; i < old_bucket_num; ++i)
        {
            new_buckets[i] = m_heavy_buckets[i];
            new_buckets[i + old_bucket_num] = m_heavy_buckets[i];
        }

        m_heavy_buckets = std::move(new_buckets);
        m_heavy_bucket_num = new_bucket_num;

        uint32_t bucket_size_bytes = m_config.entries_per_bucket * 2 * sizeof(uint32_t);
        m_heavy_memory = m_heavy_bucket_num * bucket_size_bytes;
        m_config.total_memory_bytes = m_heavy_memory + m_light_memory;
        m_config.heavy_ratio = static_cast<float>(m_heavy_memory) / m_config.total_memory_bytes;

        // Incremental cleanup: remove flows hashed to the wrong copy
        for (uint32_t b = 0; b < new_bucket_num; ++b)
        {
            for (uint32_t j = 0; j < m_guard_idx; ++j)
            {
                uint32_t fp = m_heavy_buckets[b].keys[j];
                if (fp == 0) continue;
                if (_heavy_bucket_pos(fp) != b)
                {
                    m_heavy_buckets[b].keys[j] = 0;
                    m_heavy_buckets[b].vals[j] = 0;
                }
            }
        }
    }

    // ==================== Expand V2 ====================
    // Expands the heavy part by a arbitrary multiple factor
    // Uses the same Lemma 3.2  as expand_heavy()

    void expand_heavy_to(uint32_t target_bucket_num)
    {
        if (target_bucket_num <= m_heavy_bucket_num) return;
        if (target_bucket_num % m_heavy_bucket_num != 0)
        {
            throw std::invalid_argument(
                "expand_heavy_to: target (" + std::to_string(target_bucket_num) + ") must be a multiple of current bucket count (" + std::to_string(m_heavy_bucket_num) + ")");
        }

        uint32_t factor = target_bucket_num / m_heavy_bucket_num;
        uint32_t old_bucket_num = m_heavy_bucket_num;

        std::vector<HeavyBucket> new_buckets(target_bucket_num, HeavyBucket(m_config.entries_per_bucket));

        // Copy each old bucket to all replicated positions
        for (uint32_t i = 0; i < old_bucket_num; ++i)
        {
            for (uint32_t f = 0; f < factor; ++f) { new_buckets[i + f * old_bucket_num] = m_heavy_buckets[i]; }
        }

        m_heavy_buckets = std::move(new_buckets);
        m_heavy_bucket_num = target_bucket_num;

        uint32_t bucket_size_bytes = m_config.entries_per_bucket * 2 * sizeof(uint32_t);
        m_heavy_memory = m_heavy_bucket_num * bucket_size_bytes;
        m_config.total_memory_bytes = m_heavy_memory + m_light_memory;
        m_config.heavy_ratio = static_cast<float>(m_heavy_memory) / m_config.total_memory_bytes;

        // Cleanup: remove entries hashed to the wrong bucket
        for (uint32_t b = 0; b < target_bucket_num; ++b)
        {
            for (uint32_t j = 0; j < m_guard_idx; ++j)
            {
                uint32_t fp = m_heavy_buckets[b].keys[j];
                if (fp == 0) continue;
                if (_heavy_bucket_pos(fp) != b)
                {
                    m_heavy_buckets[b].keys[j] = 0;
                    m_heavy_buckets[b].vals[j] = 0;
                }
            }
        }
    }

    // ==================== Compress (Heavy Part Shrinking) ====================
    // Paper §3.4:  Halves the number of heavy buckets. Buckets i and i + old_num/2 are merged into new bucket i.
    // For each entry slot j, the key with the larger estimate is kept; the other is evicted to the light part. The guard counter (vote-) is reset to 0 after merging.
    // Returns false if the heavy part is too small to halve (single bucket).

    bool compress_heavy()
    {
        uint32_t old_bucket_num = m_heavy_bucket_num;
        if (old_bucket_num <= 1) return false;

        uint32_t new_bucket_num = old_bucket_num / 2;

        for (uint32_t i = 0; i < new_bucket_num; ++i)
        {
            auto &bucket_a = m_heavy_buckets[i];
            auto &bucket_b = m_heavy_buckets[i + new_bucket_num];

            for (uint32_t j = 0; j < m_guard_idx; ++j)
            {
                uint32_t key_a = bucket_a.keys[j];
                uint32_t key_b = bucket_b.keys[j];

                if (key_a == 0 && key_b == 0) continue;

                if (key_a == 0)
                {
                    // Only key_b exists: move it to the merged bucket
                    bucket_a.keys[j] = key_b;
                    bucket_a.vals[j] = bucket_b.vals[j];
                    continue;
                }
                if (key_b == 0)
                {
                    // Only key_a exists: it stays in place
                    continue;
                }

                // Both keys exist: query estimate, keep the larger
                double est_a = estimate(key_a);
                double est_b = estimate(key_b);

                if (est_a >= est_b)
                {
                    // Keep key_a in place; evict key_b to the light part
                    uint32_t val_b = bucket_b.vals[j];
                    if (highest_bit_is_1(val_b)) { _light_insert(key_b, get_counter_val(val_b)); }
                    else
                    {
                        _light_swap_insert(key_b, get_counter_val(val_b));
                    }
                }
                else
                {
                    // Keep key_b; evict key_a to the light part
                    uint32_t val_a = bucket_a.vals[j];
                    if (highest_bit_is_1(val_a)) { _light_insert(key_a, get_counter_val(val_a)); }
                    else
                    {
                        _light_swap_insert(key_a, get_counter_val(val_a));
                    }

                    bucket_a.keys[j] = key_b;
                    bucket_a.vals[j] = bucket_b.vals[j];
                }
            }

            // Reset the guard counter (vote-) after merging
            bucket_a.vals[m_guard_idx] = 0;
        }

        // Discard the upper half of buckets
        m_heavy_buckets.resize(new_bucket_num);
        m_heavy_bucket_num = new_bucket_num;

        uint32_t bucket_size_bytes = m_config.entries_per_bucket * 2 * sizeof(uint32_t);
        m_heavy_memory = m_heavy_bucket_num * bucket_size_bytes;
        m_config.total_memory_bytes = m_heavy_memory + m_light_memory;
        m_config.heavy_ratio = static_cast<float>(m_heavy_memory) / m_config.total_memory_bytes;

        return true;
    }

    // ==================== Compress (Light Part Shrinking) ====================
    // Paper §3.2.1: Compress light part by integer factor.
    // Sum Compression: new[j] = sum of counters mapping to j (same as fresh CMS at target size)
    // Max Compression: new[j] = max of counters mapping to j (better accuracy, no under-estimation)
    //
    // After compression, the sketch continues to operate at the new (smaller) light part size.
    // Query uses h(x) % new_width (per Lemma 3.2, since new_width divides old_width).

    void compress_light(uint32_t ratio, CompressionMode mode = CompressionMode::MAX)
    {
        if (ratio <= 1) return;
        uint32_t new_width = m_light_width / ratio;
        if (new_width == 0) new_width = 1;
        if (m_light_width % new_width != 0)
        {
            // Find nearest valid width (largest divisor of current width that is <= target)
            uint32_t target = m_light_width / ratio;
            new_width = 1;
            for (uint32_t candidate = target; candidate >= 1; --candidate)
            {
                if (m_light_width % candidate == 0)
                {
                    new_width = candidate;
                    break;
                }
            }
        }

        for (uint32_t d = 0; d < m_light_depth; ++d)
        {
            std::vector<uint8_t> new_row(new_width, 0);
            for (uint32_t j = 0; j < m_light_width; ++j)
            {
                uint32_t target_pos = j % new_width;
                if (mode == CompressionMode::SUM)
                {
                    // Sum compression: saturate at 255 (8-bit)
                    uint16_t sum = static_cast<uint16_t>(new_row[target_pos]) + static_cast<uint16_t>(m_light_counters[d][j]);
                    new_row[target_pos] = static_cast<uint8_t>(std::min<uint16_t>(sum, 255));
                }
                else
                {   // MAX
                    new_row[target_pos] = std::max(new_row[target_pos], m_light_counters[d][j]);
                }
            }
            m_light_counters[d] = std::move(new_row);
        }
        m_light_width = new_width;
        m_light_memory = m_light_width * m_light_depth;
        m_config.total_memory_bytes = m_heavy_memory + m_light_memory;
        m_config.heavy_ratio = static_cast<float>(m_heavy_memory) / m_config.total_memory_bytes;
    }

    // Merge two ElasticSketches with compatible hash functions.
    static ElasticSketchWrapper merge(const ElasticSketchWrapper &s1, const ElasticSketchWrapper &s2)
    {
        if (s1.m_light_depth != s2.m_light_depth || s1.m_config.entries_per_bucket != s2.m_config.entries_per_bucket || s1.m_config.lambda != s2.m_config.lambda)
        {
            throw std::invalid_argument("Cannot merge ElasticSketches with different config (light_depth, entries_per_bucket, lambda must match).");
        }
        if (s1.m_light_seed != s2.m_light_seed || s1.m_light_seed == 0)
        {
            throw std::invalid_argument("Cannot merge ElasticSketches: must be constructed with the same non-zero seed for deterministic hash functions.");
        }

        // Make copies to perform resize operations
        ElasticSketchWrapper a = s1;
        ElasticSketchWrapper b = s2;

        // 1. For the heavy part, expand to a common multiple
        uint32_t target_heavy = std::lcm(a.m_heavy_bucket_num, b.m_heavy_bucket_num);
        a.expand_heavy_to(target_heavy);
        b.expand_heavy_to(target_heavy);

        // 2. For the light part, shrink to the common denominator
        uint32_t target_light = std::gcd(a.m_light_width, b.m_light_width);
        if (a.m_light_width > target_light) { a.compress_light(a.m_light_width / target_light, CompressionMode::MAX); }
        if (b.m_light_width > target_light) { b.compress_light(b.m_light_width / target_light, CompressionMode::MAX); }

        // Construct the merged sketch directly with the target dimensions
        ElasticSketchWrapper merged(target_heavy, s1.m_config.entries_per_bucket, s1.m_config.lambda, s1.m_light_depth, target_light, s1.m_light_seed);

        // Merge heavy parts:
        // For each bucket, collect all entries from both sketches, find matching
        // keys (sum their counts), sort by count, keep top entries, evict the rest.
        for (uint32_t i = 0; i < target_heavy; ++i)
        {
            const auto &bucket_a = a.m_heavy_buckets[i];
            const auto &bucket_b = b.m_heavy_buckets[i];

            std::map<uint32_t, std::pair<uint32_t, bool>> combined;

            for (uint32_t j = 0; j < a.m_guard_idx; ++j)
            {
                if (bucket_a.keys[j] == 0) continue;
                uint32_t k = bucket_a.keys[j];
                uint32_t c = get_counter_val(bucket_a.vals[j]);
                bool f = highest_bit_is_1(bucket_a.vals[j]);
                combined[k] = {c, f};
            }

            for (uint32_t j = 0; j < b.m_guard_idx; ++j)
            {
                if (bucket_b.keys[j] == 0) continue;
                uint32_t k = bucket_b.keys[j];
                uint32_t c = get_counter_val(bucket_b.vals[j]);
                bool f = highest_bit_is_1(bucket_b.vals[j]);
                auto it = combined.find(k);
                if (it != combined.end())
                {
                    // Same key found in both: sum counts, OR flags
                    it->second.first += c;
                    it->second.second = it->second.second || f;
                }
                else
                {
                    combined[k] = {c, f};
                }
            }

            // Sort entries by count descending
            std::vector<std::tuple<uint32_t, uint32_t, bool>> sorted_entries;
            sorted_entries.reserve(combined.size());
            for (const auto &[key, val] : combined) { sorted_entries.emplace_back(key, val.first, val.second); }
            std::sort(
                sorted_entries.begin(), sorted_entries.end(),
                [](const auto &x, const auto &y)
                {
                    return std::get<1>(x) > std::get<1>(y);
                });

            // Keep top guard_idx entries in the merged bucket; evict the rest to light part
            uint32_t kept = 0;
            for (const auto &[key, count, flag] : sorted_entries)
            {
                if (kept < a.m_guard_idx)
                {
                    merged.m_heavy_buckets[i].keys[kept] = key;
                    merged.m_heavy_buckets[i].vals[kept] = flag ? (FLAG_BIT | count) : count;
                    ++kept;
                }
                else
                {
                    // Evict to light part
                    if (flag) { merged._light_insert(key, count); }
                    else
                    {
                        merged._light_swap_insert(key, count);
                    }
                }
            }

            // Reset guard counter
            merged.m_heavy_buckets[i].vals[a.m_guard_idx] = 0;
        }

        // Merge light parts
        for (uint32_t d = 0; d < a.m_light_depth; ++d)
        {
            for (uint32_t j = 0; j < target_light; ++j)
            {
                uint16_t sum = static_cast<uint16_t>(a.m_light_counters[d][j]) + static_cast<uint16_t>(b.m_light_counters[d][j]);
                merged.m_light_counters[d][j] = static_cast<uint8_t>(std::min<uint16_t>(sum, 255));
            }
        }

        // 3. After merging, shrink/expand the heavy part until it gets as close to the allowed memory sum budget as possible
        uint64_t allowed_memory = s1.m_config.total_memory_bytes + s2.m_config.total_memory_bytes;
        while (merged.get_max_memory_usage() > allowed_memory)
        {
            if (!merged.compress_heavy())
            {
                break;   // Cannot compress heavy part further
            }
        }

        while (true)
        {
            uint32_t next_heavy_bucket_num = merged.m_heavy_bucket_num * 2;
            uint32_t bucket_size_bytes = merged.m_config.entries_per_bucket * 2 * sizeof(uint32_t);
            uint64_t next_memory = static_cast<uint64_t>(next_heavy_bucket_num) * bucket_size_bytes + merged.m_light_memory;
            if (next_memory <= allowed_memory) { merged.expand_heavy(); }
            else
            {
                break;
            }
        }

        return merged;
    }

    uint32_t get_entries_per_bucket() const { return m_config.entries_per_bucket; }

    uint64_t get_max_memory_usage() const override { return m_heavy_memory + m_light_memory; }

    uint32_t get_heavy_memory() const { return m_heavy_memory; }
    uint32_t get_light_memory() const { return m_light_memory; }
    uint32_t get_heavy_bucket_num() const { return m_heavy_bucket_num; }
    uint32_t get_light_width() const { return m_light_width; }
    uint32_t get_light_depth() const { return m_light_depth; }
    uint32_t get_light_seed() const { return m_light_seed; }

    /// Calculate initial configuration from a total memory budget.
    static ElasticSketchConfig
    config_from_memory(uint32_t total_memory_bytes, float heavy_ratio = 0.25f, uint32_t light_depth = 4, uint32_t entries_per_bucket = 8, uint32_t lambda = 8)
    {
        ElasticSketchConfig c;
        c.total_memory_bytes = total_memory_bytes;
        c.heavy_ratio = heavy_ratio;
        c.light_depth = light_depth;
        c.entries_per_bucket = entries_per_bucket;
        c.lambda = lambda;
        return c;
    }

    // ==================== Serialization ====================
    std::vector<uint8_t> serialize() const override
    {
        distributed::ByteWriter w;

        // Write config
        w.write(m_heavy_bucket_num);
        w.write(m_config.entries_per_bucket);
        w.write(m_config.lambda);
        w.write(m_light_depth);
        w.write(m_light_width);
        w.write(m_light_seed);

        // Write heavy buckets
        for (const auto &bucket : m_heavy_buckets)
        {
            w.write_span(bucket.keys.data(), bucket.keys.size());
            w.write_span(bucket.vals.data(), bucket.vals.size());
        }

        // Write light counters
        for (const auto &row : m_light_counters) { w.write_span(row.data(), row.size()); }

        return w.finish();
    }

    static std::unique_ptr<ElasticSketchWrapper> deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);

        // Read config
        uint32_t heavy_bucket_num = r.read<uint32_t>();
        uint32_t entries_per_bucket = r.read<uint32_t>();
        uint32_t lambda = r.read<uint32_t>();
        uint32_t light_depth = r.read<uint32_t>();
        uint32_t light_width = r.read<uint32_t>();
        uint32_t light_seed = r.read<uint32_t>();

        // Create sketch
        auto sketch = std::make_unique<ElasticSketchWrapper>(heavy_bucket_num, entries_per_bucket, lambda, light_depth, light_width, light_seed);

        // Read heavy buckets
        for (auto &bucket : sketch->m_heavy_buckets)
        {
            r.read_span(bucket.keys.data(), bucket.keys.size());
            r.read_span(bucket.vals.data(), bucket.vals.size());
        }

        // Read light counters
        for (auto &row : sketch->m_light_counters) { r.read_span(row.data(), row.size()); }

        return sketch;
    }

    std::string get_sketch_type() const override { return "elastic"; }

private:
    uint32_t _heavy_bucket_pos(uint32_t fp) const
    {
        // CalculateBucketPos(fp) = (fp * 2654435761u) >> 15
        return ((fp * 2654435761u) >> 15) % m_heavy_bucket_num;
    }

    /// 0 = inserted, 1 = evicted (swap_key/swap_val set), 2 = go to light part
    int _heavy_insert(uint32_t pos, uint32_t fp, uint32_t &swap_key, uint32_t &swap_val, uint32_t f = 1)
    {
        auto &bucket = m_heavy_buckets[pos];

        // Check if key already exists
        int matched = -1, empty = -1;
        uint32_t min_counter = 0;
        uint32_t min_counter_val = get_counter_val(bucket.vals[0]);

        for (uint32_t i = 0; i < m_guard_idx; ++i)
        {
            if (bucket.keys[i] == fp)
            {
                matched = i;
                break;
            }
            if (bucket.keys[i] == 0 && empty == -1) { empty = i; }
            if (get_counter_val(bucket.vals[i]) < min_counter_val)
            {
                min_counter = i;
                min_counter_val = get_counter_val(bucket.vals[i]);
            }
        }

        if (matched != -1)
        {
            bucket.vals[matched] += f;
            return 0;
        }

        if (empty != -1)
        {
            bucket.keys[empty] = fp;
            bucket.vals[empty] = f;
            return 0;
        }

        // Ostracism: increment guard; if guard > min × lambda, evict min
        bucket.vals[m_guard_idx] += 1;

        if (bucket.vals[m_guard_idx] <= min_counter_val * m_config.lambda) return 2;

        swap_key = bucket.keys[min_counter];
        swap_val = bucket.vals[min_counter];

        bucket.vals[m_guard_idx] = 0;
        bucket.keys[min_counter] = fp;
        bucket.vals[min_counter] = FLAG_BIT | f;

        return 1;
    }

    uint32_t _heavy_query(uint32_t pos, uint32_t fp) const
    {
        const auto &bucket = m_heavy_buckets[pos];
        for (uint32_t i = 0; i < m_guard_idx; ++i)
        {
            if (bucket.keys[i] == fp) return bucket.vals[i];
        }
        return 0;
    }

    /// Add to light-part counters (count defaults to 1 for new flows).
    void _light_insert(uint32_t key, uint32_t count = 1)
    {
        for (uint32_t d = 0; d < m_light_depth; ++d)
        {
            uint32_t h = m_light_hashers[d].run(reinterpret_cast<const char *>(&key), 4);
            uint32_t pos = h % m_light_width;
            uint16_t new_val = static_cast<uint16_t>(m_light_counters[d][pos]) + static_cast<uint16_t>(std::min(count, 255u));
            m_light_counters[d][pos] = static_cast<uint8_t>(std::min<uint16_t>(new_val, 255));
        }
    }

    void _light_swap_insert(uint32_t key, uint32_t val)
    {
        uint8_t clamped_val = static_cast<uint8_t>(std::min(val, 255u));
        for (uint32_t d = 0; d < m_light_depth; ++d)
        {
            uint32_t h = m_light_hashers[d].run(reinterpret_cast<const char *>(&key), 4);
            uint32_t pos = h % m_light_width;
            if (m_light_counters[d][pos] < clamped_val) { m_light_counters[d][pos] = clamped_val; }
        }
    }

    int _light_query(uint64_t item) const
    {
        uint32_t key = static_cast<uint32_t>(item);
        uint8_t min_val = 255;
        for (uint32_t d = 0; d < m_light_depth; ++d)
        {
            uint32_t h = m_light_hashers[d].run(reinterpret_cast<const char *>(&key), 4);
            uint32_t pos = h % m_light_width;
            min_val = std::min(min_val, m_light_counters[d][pos]);
        }
        return static_cast<int>(min_val);
    }

    void _init_from_config(uint32_t seed)
    {
        // Split memory between heavy and light parts
        m_heavy_memory = static_cast<uint32_t>(m_config.total_memory_bytes * m_config.heavy_ratio);
        m_light_memory = m_config.total_memory_bytes - m_heavy_memory;

        // sizeof(original Bucket)
        uint32_t bucket_size_bytes = m_config.entries_per_bucket * 2 * sizeof(uint32_t);
        m_heavy_bucket_num = m_heavy_memory / bucket_size_bytes;
        if (m_heavy_bucket_num == 0) m_heavy_bucket_num = 1;

        m_guard_idx = m_config.entries_per_bucket - 1;

        m_heavy_buckets.resize(m_heavy_bucket_num, HeavyBucket(m_config.entries_per_bucket));

        // Light part: d rows of 8-bit counters
        m_light_depth = m_config.light_depth;
        m_light_width = m_light_memory / m_light_depth;
        m_light_counters.resize(m_light_depth);
        for (auto &row : m_light_counters) row.resize(m_light_width, 0);

        // Generate light part's BOBHash32 hashers (one per row) with the given seed
        std::mt19937_64 rng(seed);
        m_light_hashers.reserve(m_light_depth);
        for (uint32_t d = 0; d < m_light_depth; ++d) m_light_hashers.emplace_back(rng() % MAX_PRIME32);
    }
};
