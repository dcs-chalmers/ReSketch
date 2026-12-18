#pragma once

#include "frequency_summary_config.hpp"

#include "frequency_summary.hpp"
#include "hash/xxhash64.hpp"
#include "quantile_summary/kll_datasketches.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

// using KLL = KLLXX;
class ReSketchV2 : public FrequencySummary
{
    friend class ReSketchBreakdown;
private:
    static constexpr uint32_t MAX_DEPTH = 8;
    using fingerprint_type = KLL::fingerprint_type;

    struct Bucket
    {
        uint64_t count = 0;
        KLL q_sketch;

        Bucket() = default;

        explicit Bucket(const KLLConfig &kll_config) : q_sketch(kll_config) {}
    };

    // A ring is a sorted list of pairs: {hash_point, bucket_id}
    using Ring = std::vector<std::pair<fingerprint_type, uint32_t>>;

    struct CompactRing
    {
        std::vector<fingerprint_type> m_points;
        std::vector<uint32_t> m_bucket_ids;

        CompactRing() = default;
        CompactRing(const Ring &ring)
        {
            m_points.reserve(ring.size());
            m_bucket_ids.reserve(ring.size());
            for (const auto &[point, id] : ring)
            {
                m_points.push_back(point);
                m_bucket_ids.push_back(id);
            }
        }

        std::size_t size() const { return m_points.size(); }
        bool empty() const { return m_points.empty(); }

        operator Ring() const
        {
            Ring ring;
            ring.reserve(size());
            for (std::size_t i = 0; i < size(); ++i) ring.emplace_back(m_points[i], m_bucket_ids[i]);
            return ring;
        }
    };

public:
    explicit ReSketchV2(const ReSketchConfig &config) : m_config(config), m_width(config.width), m_depth(config.depth), m_kll_config({config.kll_k})
    {
        _validate_depth(m_depth);
        _initialize_seeds();
        _initialize_pairwise_hash_family();
        _initialize_buckets();
        _initialize_rings();
        m_partition_ranges = {{0, _partition_range_end_public()}};
    }

    ReSketchV2(uint32_t depth, uint32_t width, const std::vector<uint32_t> &seeds, uint32_t kll_k, uint32_t partition_seed)
        : m_width(width), m_depth(depth), m_seeds(seeds), m_partition_seed(partition_seed), m_kll_config({kll_k})
    {
        _validate_depth(m_depth);
        m_config = {m_width, m_depth, kll_k};
        _initialize_pairwise_hash_family();
        _initialize_buckets();
        _initialize_rings();
        m_partition_ranges = {{0, _partition_range_end_public()}};
    }

    ReSketchV2(uint32_t depth, uint32_t width, const std::vector<uint32_t> &seeds, uint32_t kll_k, uint32_t partition_seed, const std::vector<Ring> &rings)
        : m_width(width), m_depth(depth), m_seeds(seeds), m_partition_seed(partition_seed), m_kll_config({kll_k})
    {
        _validate_depth(m_depth);
        m_config = {m_width, m_depth, kll_k};
        _initialize_pairwise_hash_family();
        _initialize_buckets();
        m_rings.reserve(rings.size());
        for (const auto &ring : rings) m_rings.emplace_back(ring);
        m_partition_ranges = {{0, _partition_range_end_public()}};
    }

    void update(uint64_t item) override
    {
        fingerprint_type partition_h = _partition_hash(item);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            fingerprint_type h = _placement_hash(partition_h, i);
            uint32_t id = _find_bucket_id(h, m_rings[i]);
            m_buckets[i][id].count++;
            m_buckets[i][id].q_sketch.update(_to_public_hash(h));
        }
    }

    double estimate(uint64_t item) const override
    {
        std::array<double, MAX_DEPTH> estimates;
        fingerprint_type partition_h = _partition_hash(item);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            fingerprint_type h = _placement_hash(partition_h, i);
            uint32_t id = _find_bucket_id(h, m_rings[i]);
            estimates[i] = m_buckets[i][id].q_sketch.estimate(_to_public_hash(h));
        }
        std::sort(estimates.begin(), estimates.begin() + m_depth);
        if (m_depth % 2 == 0) { return (estimates[m_depth / 2 - 1] + estimates[m_depth / 2]) / 2.0; }
        else
        {
            return estimates[m_depth / 2];
        }
    }

    // --- Structure-defining Operations ---

    void expand(uint32_t new_width)
    {
        if (new_width <= m_width) throw std::invalid_argument("New width must be larger than current width.");

        std::mt19937_64 rng(std::random_device{}());
        std::uniform_int_distribution<fingerprint_type> dist;

        for (uint32_t i = 0; i < m_depth; ++i)
        {
            Ring new_ring = m_rings[i];
            for (uint32_t j = 0; j < new_width - m_width; ++j) { new_ring.push_back({dist(rng), m_width + j}); }
            std::sort(new_ring.begin(), new_ring.end());

            CompactRing compact_ring(new_ring);
            std::vector<Bucket> new_buckets = _remap_row(m_rings[i], m_buckets[i], compact_ring);
            m_rings[i] = std::move(compact_ring);
            m_buckets[i] = std::move(new_buckets);
        }
        m_width = new_width;
        _refresh_exported_rings();
    }

    void shrink(uint32_t new_width)
    {
        if (new_width >= m_width) throw std::invalid_argument("New width must be smaller than current width.");

        std::mt19937_64 rng(std::random_device{}());

        for (uint32_t i = 0; i < m_depth; ++i)
        {
            Ring new_ring = m_rings[i];
            std::shuffle(new_ring.begin(), new_ring.end(), rng);
            new_ring.resize(new_width);

            //  reindex the bucket_id of the new ring
            std::sort(
                new_ring.begin(), new_ring.end(),
                [](const auto &a, const auto &b)
                {
                    return a.second < b.second;
                });

            for (uint32_t j = 0; j < new_ring.size(); ++j)
            {
                new_ring[j].second = j;   // Reassign bucket IDs
            }

            std::sort(new_ring.begin(), new_ring.end());

            CompactRing compact_ring(new_ring);
            std::vector<Bucket> new_buckets = _remap_row(m_rings[i], m_buckets[i], compact_ring);
            m_rings[i] = std::move(compact_ring);
            m_buckets[i] = std::move(new_buckets);
        }
        m_width = new_width;
        _refresh_exported_rings();
    }

    uint64_t get_max_memory_usage() const override
    {
        // uint32_t buckets_grid_memory = m_depth * sizeof(std::vector<Bucket>);

        // uint32_t rings_memory = m_depth * sizeof(Ring);

        KLL sample_kll(m_kll_config);
        uint64_t single_kll_max_memory = sample_kll.get_max_memory_usage();

        return single_kll_max_memory * m_depth * m_width;
    }

    uint32_t get_width() const { return m_width; }
    uint32_t get_depth() const { return m_depth; }
    const KLLConfig &get_kll_config() const { return m_kll_config; }

    static uint32_t calculate_max_width(uint32_t total_memory_bytes, uint32_t depth, uint32_t kll_k)
    {
        if (depth == 0) return 0;

        KLL sample_kll({kll_k});
        uint64_t single_kll_max_memory = sample_kll.get_max_memory_usage();
        if (single_kll_max_memory == 0) return 0;

        uint32_t max_buckets = total_memory_bytes / single_kll_max_memory;
        return static_cast<uint32_t>(max_buckets / depth);
    }

    static ReSketchV2 merge(const ReSketchV2 &s1, const ReSketchV2 &s2)
    {
        if (s1.m_depth != s2.m_depth || s1.m_kll_config.k != s2.m_kll_config.k) { throw std::invalid_argument("Sketches must have same depth and kll_k to merge."); }

        if (s1.m_seeds != s2.m_seeds) { throw std::invalid_argument("Sketches must have the same seeds to merge."); }

        uint32_t new_width = s1.m_width + s2.m_width;

        // Merge the sorted rings, reassigning bucket IDs.
        std::vector<Ring> merged_rings(s1.m_depth);
        for (uint32_t i = 0; i < s1.m_depth; ++i) { merged_rings[i] = _merge_rings(s1.m_rings[i], s2.m_rings[i]); }

        ReSketchV2 merged_sketch(s1.m_depth, new_width, s1.m_seeds, s1.m_kll_config.k, s1.m_partition_seed, merged_rings);

        for (uint32_t i = 0; i < s1.m_depth; ++i)
        {
            auto temp_buckets_1 = _remap_row(s1.m_rings[i], s1.m_buckets[i], merged_sketch.m_rings[i]);
            auto temp_buckets_2 = _remap_row(s2.m_rings[i], s2.m_buckets[i], merged_sketch.m_rings[i]);

            for (uint32_t j = 0; j < new_width; ++j)
            {
                merged_sketch.m_buckets[i][j].count = temp_buckets_1[j].count + temp_buckets_2[j].count;
                merged_sketch.m_buckets[i][j].q_sketch = std::move(temp_buckets_1[j].q_sketch);
                merged_sketch.m_buckets[i][j].q_sketch.merge(temp_buckets_2[j].q_sketch);
            }
        }

        // Merge partition ranges
        merged_sketch.m_partition_ranges = s1.m_partition_ranges;
        merged_sketch.m_partition_ranges.insert(merged_sketch.m_partition_ranges.end(), s2.m_partition_ranges.begin(), s2.m_partition_ranges.end());
        _merge_and_sort_ranges(merged_sketch.m_partition_ranges);

        return merged_sketch;
    }

    // Original merge function that creates new random rings
    static ReSketchV2 merge_with_new_rings(const ReSketchV2 &s1, const ReSketchV2 &s2)
    {
        if (s1.m_depth != s2.m_depth || s1.m_kll_config.k != s2.m_kll_config.k) { throw std::invalid_argument("Sketches must have same depth and kll_k to merge."); }

        if (s1.m_seeds != s2.m_seeds) { throw std::invalid_argument("Sketches must have the same seeds to merge."); }

        uint32_t new_width = s1.m_width + s2.m_width;
        ReSketchV2 merged_sketch(s1.m_depth, new_width, s1.m_seeds, s1.m_kll_config.k, s1.m_partition_seed);

        for (uint32_t i = 0; i < s1.m_depth; ++i)
        {
            auto temp_buckets_1 = _remap_row(s1.m_rings[i], s1.m_buckets[i], merged_sketch.m_rings[i]);
            auto temp_buckets_2 = _remap_row(s2.m_rings[i], s2.m_buckets[i], merged_sketch.m_rings[i]);

            for (uint32_t j = 0; j < new_width; ++j)
            {
                merged_sketch.m_buckets[i][j].count = temp_buckets_1[j].count + temp_buckets_2[j].count;
                merged_sketch.m_buckets[i][j].q_sketch = std::move(temp_buckets_1[j].q_sketch);
                merged_sketch.m_buckets[i][j].q_sketch.merge(temp_buckets_2[j].q_sketch);
            }
        }

        // Merge partition ranges
        merged_sketch.m_partition_ranges = s1.m_partition_ranges;
        merged_sketch.m_partition_ranges.insert(merged_sketch.m_partition_ranges.end(), s2.m_partition_ranges.begin(), s2.m_partition_ranges.end());
        _merge_and_sort_ranges(merged_sketch.m_partition_ranges);

        return merged_sketch;
    }

    static std::pair<ReSketchV2, ReSketchV2> split(const ReSketchV2 &sketch, uint32_t width_1, uint32_t width_2)
    {
        if (width_1 + width_2 != sketch.m_width) { throw std::invalid_argument("Split widths must sum to original width."); }

        ReSketchV2 s1(sketch.m_depth, width_1, sketch.m_seeds, sketch.m_kll_config.k, sketch.m_partition_seed);
        ReSketchV2 s2(sketch.m_depth, width_2, sketch.m_seeds, sketch.m_kll_config.k, sketch.m_partition_seed);

        fingerprint_type split_point = _calculate_split_point(width_1, width_2);
        uint64_t split_point_public = _to_public_hash(split_point);

        // Process each row
        for (uint32_t row = 0; row < sketch.m_depth; ++row)
        {
            // std::cout << "\n=== Processing Row " << row << " ===" << std::endl;

            // Print original KLLs before split
            {
                // std::cout << "BEFORE SPLIT - Original KLLs:" << std::endl;
                // for (uint32_t old_bucket_id = 0; old_bucket_id < sketch.m_width; ++old_bucket_id) {
                //     _print_kll_details("  ", old_bucket_id, sketch.m_buckets[row][old_bucket_id].q_sketch);
                // }
            }

            // Step 1: Extract all items with weights from all KLLs in this row -> vector of (item, weight) pairs
            std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> s1_bucket_items;
            std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> s2_bucket_items;

            for (uint32_t old_bucket_id = 0; old_bucket_id < sketch.m_width; ++old_bucket_id)
            {
                const auto &kll = sketch.m_buckets[row][old_bucket_id].q_sketch;

                // Step 2: Extract and partition items based on partition hash
                kll.for_each_summarized_item(
                    [&](uint64_t item, uint64_t weight)
                    {
                        // Recover the partition hash from the placement hash
                        fingerprint_type item_hash = _to_fingerprint(item);
                        fingerprint_type partition_hash = sketch._recover_partition_hash(item_hash, row);

                        // Determine which sketch this item belongs to based on split point
                        if (partition_hash < split_point)
                        {
                            uint32_t new_bucket_id = _find_bucket_id(item_hash, s1.m_rings[row]);
                            s1_bucket_items[new_bucket_id].emplace_back(_to_public_hash(item_hash), weight);
                            s1.m_buckets[row][new_bucket_id].count += weight;
                        }
                        else
                        {
                            uint32_t new_bucket_id = _find_bucket_id(item_hash, s2.m_rings[row]);
                            s2_bucket_items[new_bucket_id].emplace_back(_to_public_hash(item_hash), weight);
                            s2.m_buckets[row][new_bucket_id].count += weight;
                        }
                    });
            }

            // Step 3: Construct new KLLs from the partitioned items
            for (auto &[bucket_id, weighted_items] : s1_bucket_items)
            {
                if (!weighted_items.empty()) { s1.m_buckets[row][bucket_id].q_sketch = KLL::construct_from_weighted_items(weighted_items, sketch.m_kll_config); }
            }
            for (auto &[bucket_id, weighted_items] : s2_bucket_items)
            {
                if (!weighted_items.empty()) { s2.m_buckets[row][bucket_id].q_sketch = KLL::construct_from_weighted_items(weighted_items, sketch.m_kll_config); }
            }

            // Print new KLLs after split
            {
                // std::cout << "\nAFTER SPLIT - S1 KLLs (width=" << width_1 << "):" << std::endl;
                // for (uint32_t bucket_id = 0; bucket_id < width_1; ++bucket_id) { _print_kll_details("  ", bucket_id, s1.m_buckets[row][bucket_id].q_sketch); }

                // std::cout << "\nAFTER SPLIT - S2 KLLs (width=" << width_2 << "):" << std::endl;
                // for (uint32_t bucket_id = 0; bucket_id < width_2; ++bucket_id) { _print_kll_details("  ", bucket_id, s2.m_buckets[row][bucket_id].q_sketch); }
            }
        }

        // Split partition ranges: intersect each range with the split point
        s1.m_partition_ranges.clear();
        s2.m_partition_ranges.clear();

        for (const auto &[start, end] : sketch.m_partition_ranges)
        {
            if (start < split_point_public) { s1.m_partition_ranges.push_back({start, std::min(end, split_point_public)}); }
            if (end > split_point_public) { s2.m_partition_ranges.push_back({std::max(start, split_point_public), end}); }
        }

        return {std::move(s1), std::move(s2)};
    }

    // Static method to compute partition hash without needing a sketch instance
    static uint64_t compute_partition_hash(uint64_t item, uint32_t partition_seed)
    {
        return _to_public_hash(static_cast<fingerprint_type>(XXHash64::hash(&item, sizeof(uint64_t), partition_seed)));
    }

    // Check if this sketch is responsible for a given item based on partition ranges
    bool is_responsible_for(uint64_t item) const
    {
        uint64_t h = _to_public_hash(_partition_hash(item));
        for (const auto &[start, end] : m_partition_ranges)
        {
            if (_is_hash_in_range(h, start, end)) return true;
        }
        return false;
    }

    // Get the partition seed (needed for distributed systems to compute partition hash)
    uint32_t get_partition_seed() const { return m_partition_seed; }

    // Get the partition ranges this sketch is responsible for
    const std::vector<std::pair<uint64_t, uint64_t>> &get_partition_ranges() const { return m_partition_ranges; }

    // Get the pairwise hash seeds
    const std::vector<uint32_t> &get_seeds() const { return m_seeds; }

    // Get the rings
    const std::vector<Ring> &get_rings() const
    {
        if (!m_rings_exported)
        {
            m_rings_exported = true;
            _refresh_exported_rings();
        }
        return m_exported_rings;
    }

    // ==================== Serialization ====================
    std::vector<uint8_t> serialize() const override
    {
        distributed::ByteWriter w;

        // Write config
        w.write(m_depth);
        w.write(m_width);
        w.write(m_kll_config.k);
        w.write(m_partition_seed);

        // Write seeds
        uint32_t num_seeds = m_seeds.size();
        w.write(num_seeds);
        w.write_span(m_seeds.data(), num_seeds);

        // Write hash params
        for (uint32_t i = 0; i < m_depth; ++i) { w.write(_to_public_hash(m_a[i])); }
        for (uint32_t i = 0; i < m_depth; ++i) { w.write(_to_public_hash(m_b[i])); }
        for (uint32_t i = 0; i < m_depth; ++i) { w.write(_to_public_hash(m_a_inv[i])); }

        // Write partition ranges
        uint32_t num_ranges = m_partition_ranges.size();
        w.write(num_ranges);
        for (const auto &range : m_partition_ranges)
        {
            w.write(range.first);
            w.write(range.second);
        }

        // Write rings
        uint32_t num_rings = m_rings.size();
        w.write(num_rings);
        for (const auto &ring : m_rings)
        {
            uint32_t ring_size = ring.size();
            w.write(ring_size);
            for (std::size_t i = 0; i < ring.size(); ++i)
            {
                w.write(_to_public_hash(ring.m_points[i]));
                w.write(ring.m_bucket_ids[i]);
            }
        }

        // Write buckets
        uint32_t num_rows = m_buckets.size();
        w.write(num_rows);
        for (const auto &row : m_buckets)
        {
            uint32_t num_buckets = row.size();
            w.write(num_buckets);
            for (const auto &bucket : row)
            {
                w.write(bucket.count);

                // Serialize KLL
                auto kll_bytes = bucket.q_sketch.serialize();
                w.write_bytes(kll_bytes);
            }
        }

        return w.finish();
    }

    static std::unique_ptr<ReSketchV2> deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);

        // Read config
        uint32_t depth = r.read<uint32_t>();
        uint32_t width = r.read<uint32_t>();
        uint32_t kll_k = r.read<uint32_t>();
        uint32_t partition_seed = r.read<uint32_t>();

        // Read seeds
        uint32_t num_seeds = r.read<uint32_t>();
        std::vector<uint32_t> seeds(num_seeds);
        r.read_span(seeds.data(), num_seeds);

        // Create sketch with constructor that takes seeds
        auto sketch = std::make_unique<ReSketchV2>(depth, width, seeds, kll_k, partition_seed);

        // Read hash params
        for (uint32_t i = 0; i < depth; ++i) { sketch->m_a[i] = _to_fingerprint(r.read<uint64_t>()); }
        for (uint32_t i = 0; i < depth; ++i) { sketch->m_b[i] = _to_fingerprint(r.read<uint64_t>()); }
        for (uint32_t i = 0; i < depth; ++i) { sketch->m_a_inv[i] = _to_fingerprint(r.read<uint64_t>()); }

        // Read partition ranges
        uint32_t num_ranges = r.read<uint32_t>();
        sketch->m_partition_ranges.resize(num_ranges);
        for (auto &range : sketch->m_partition_ranges)
        {
            range.first = r.read<uint64_t>();
            range.second = r.read<uint64_t>();
        }

        // Read rings
        uint32_t num_rings = r.read<uint32_t>();
        sketch->m_rings.resize(num_rings);
        for (auto &ring : sketch->m_rings)
        {
            uint32_t ring_size = r.read<uint32_t>();
            ring.m_points.resize(ring_size);
            ring.m_bucket_ids.resize(ring_size);
            for (std::size_t i = 0; i < ring_size; ++i)
            {
                ring.m_points[i] = _to_fingerprint(r.read<uint64_t>());
                ring.m_bucket_ids[i] = r.read<uint32_t>();
            }
        }

        // Read buckets
        uint32_t num_rows = r.read<uint32_t>();
        sketch->m_buckets.resize(num_rows);
        for (auto &row : sketch->m_buckets)
        {
            uint32_t num_buckets = r.read<uint32_t>();
            row.resize(num_buckets);
            for (auto &bucket : row)
            {
                bucket.count = r.read<uint64_t>();

                // Deserialize KLL
                auto kll_bytes = r.read_bytes();
                bucket.q_sketch = KLL::deserialize(kll_bytes, sketch->m_kll_config);
            }
        }

        return sketch;
    }

    std::string get_sketch_type() const override { return "resketch"; }

private:
    static void _validate_depth(uint32_t depth)
    {
        if (depth == 0 || depth > MAX_DEPTH) throw std::invalid_argument("ReSketch depth must be between 1 and 8.");
    }

    // For odd 'a', Newton iteration finds a_inv such that a * a_inv == 1 modulo the fingerprint domain.
    static fingerprint_type _mod_inverse(fingerprint_type a)
    {
        fingerprint_type x = a;
        x = x * (2 - a * x);
        x = x * (2 - a * x);
        x = x * (2 - a * x);
        x = x * (2 - a * x);
        x = x * (2 - a * x);
        x = x * (2 - a * x);
        return x;
    }

    // Helper function to print KLL details by level
    static void _print_kll_details(const std::string &label, uint32_t bucket_id, const KLL &kll)
    {
        std::cout << label << " Bucket " << bucket_id << ": n=" << kll.get_n() << ", num_retained=" << kll.get_num_retained()
                  << ", num_levels=" << static_cast<int>(kll.get_num_levels()) << std::endl;

        std::map<uint8_t, std::vector<uint64_t>> items_by_level;
        kll.for_each_summarized_item(
            [&](uint64_t item, uint64_t weight)
            {
                uint8_t level = 0;
                uint64_t w = weight;
                while (w > 1)
                {
                    w >>= 1;
                    ++level;
                }
                items_by_level[level].push_back(item);
            });

        for (const auto &[level, items] : items_by_level)
        {
            std::cout << "    Level " << static_cast<int>(level) << " (weight=" << (1ULL << level) << "): ";
            for (size_t i = 0; i < items.size(); ++i)
            {
                std::cout << items[i];
                if (i < items.size() - 1) std::cout << ", ";
            }
            std::cout << std::endl;
        }
    }

    void _initialize_seeds()
    {
        std::mt19937_64 rng(std::random_device{}());
        std::uniform_int_distribution<uint32_t> seed_dist;
        std::uniform_int_distribution<fingerprint_type> param_dist;

        m_partition_seed = seed_dist(rng);
        m_seeds.clear();
        m_a.clear();
        m_b.clear();
        m_a_inv.clear();
        m_seeds.reserve(m_depth);
        m_a.reserve(m_depth);
        m_b.reserve(m_depth);
        m_a_inv.reserve(m_depth);

        for (uint32_t i = 0; i < m_depth; ++i) { m_seeds.push_back(seed_dist(rng)); }

        std::mt19937_64 param_rng(m_partition_seed);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            param_rng.seed(m_seeds[i]);
            fingerprint_type a = param_dist(param_rng) | static_cast<fingerprint_type>(1);
            m_a.push_back(a);
            m_a_inv.push_back(_mod_inverse(a));
            m_b.push_back(param_dist(param_rng));
        }
    }

    void _initialize_pairwise_hash_family()
    {
        std::mt19937_64 rng(m_partition_seed);
        std::uniform_int_distribution<fingerprint_type> param_dist;
        m_a.clear();
        m_b.clear();
        m_a_inv.clear();
        m_a.reserve(m_depth);
        m_b.reserve(m_depth);
        m_a_inv.reserve(m_depth);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            rng.seed(m_seeds[i]);
            fingerprint_type a = param_dist(rng) | static_cast<fingerprint_type>(1);
            m_a.push_back(a);
            m_a_inv.push_back(_mod_inverse(a));
            m_b.push_back(param_dist(rng));
        }
    }

    void _initialize_buckets()
    {
        m_buckets.resize(m_depth);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            m_buckets[i].reserve(m_width);
            for (uint32_t j = 0; j < m_width; ++j) { m_buckets[i].emplace_back(m_kll_config); }
        }
    }

    void _initialize_rings()
    {
        std::mt19937_64 rng(std::random_device{}());
        std::uniform_int_distribution<fingerprint_type> dist;
        m_rings.resize(m_depth);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            Ring ring;
            ring.reserve(m_width);
            for (uint32_t j = 0; j < m_width; ++j) { ring.push_back({dist(rng), j}); }
            std::sort(ring.begin(), ring.end());
            m_rings[i] = CompactRing(ring);
        }
    }

    // Step 1: Hash item to a partition space. This hash is consistent for a given item.
    fingerprint_type _partition_hash(uint64_t item) const { return static_cast<fingerprint_type>(XXHash64::hash(&item, sizeof(uint64_t), m_partition_seed)); }

    // Step 2: Create a reversible placement hash
    fingerprint_type _placement_hash(fingerprint_type partition_h, uint32_t row_index) const { return m_a[row_index] * partition_h + m_b[row_index]; }

    // Reverses Step 2 to recover the partition hash using modular multiplicative inverse.
    fingerprint_type _recover_partition_hash(fingerprint_type placement_hash, uint32_t row_index) const { return (placement_hash - m_b[row_index]) * m_a_inv[row_index]; }

    static uint32_t _find_bucket_id(fingerprint_type item_hash, const CompactRing &ring)
    {
        if (ring.empty()) return 0;
        // The loop length depends only on ring size, not on the comparison outcomes.
        const fingerprint_type *base = ring.m_points.data();
        std::size_t remaining = ring.size();
        while (remaining > 1)
        {
            const std::size_t half = remaining / 2;
            base = base[half] <= item_hash ? base + half : base;
            remaining -= half;
        }
        const std::size_t first = static_cast<std::size_t>(base - ring.m_points.data()) + (*base <= item_hash);
        // Match the original pair lower_bound even for its maximum bucket-ID sentinel.
        if (first > 0 && ring.m_points[first - 1] == item_hash && ring.m_bucket_ids[first - 1] == std::numeric_limits<uint32_t>::max())
            return std::numeric_limits<uint32_t>::max();
        return ring.m_bucket_ids[first == ring.size() ? 0 : first];
    }

    static std::vector<Bucket> _remap_row(const CompactRing &in_ring, const std::vector<Bucket> &in_buckets, const CompactRing &out_ring)
    {
        std::vector<Bucket> out_buckets;
        if (in_buckets.empty())
        {
            out_buckets.resize(out_ring.size());
            return out_buckets;
        }

        const auto &kll_config = in_buckets[0].q_sketch.get_config();
        out_buckets.reserve(out_ring.size());
        for (uint32_t i = 0; i < out_ring.size(); ++i) { out_buckets.emplace_back(kll_config); }

        std::vector<fingerprint_type> all_points(in_ring.size() + out_ring.size());
        std::merge(in_ring.m_points.begin(), in_ring.m_points.end(), out_ring.m_points.begin(), out_ring.m_points.end(), all_points.begin());
        all_points.erase(std::unique(all_points.begin(), all_points.end()), all_points.end());
        if (all_points.empty()) return out_buckets;

        fingerprint_type prev_p = all_points.back();
        for (const auto &current_p : all_points)
        {
            fingerprint_type start_p = prev_p;
            fingerprint_type end_p = current_p;

            uint32_t in_id = _find_bucket_id(start_p, in_ring);
            uint32_t out_id = _find_bucket_id(start_p, out_ring);

            const auto &in_bucket = in_buckets[in_id];

            // Ring intervals are [start_p, end_p), including the interval across zero.
            if (start_p == 0 || start_p >= end_p)
            {
                std::vector<std::pair<uint64_t, uint64_t>> weighted_items;
                in_bucket.q_sketch.for_each_summarized_item(
                    [&](uint64_t item, uint64_t weight)
                    {
                        bool in_range = start_p < end_p ? item >= start_p && item < end_p : item >= start_p || item < end_p;
                        if (in_range)
                        {
                            weighted_items.emplace_back(item, weight);
                            out_buckets[out_id].count += weight;
                        }
                    });
                if (!weighted_items.empty()) { out_buckets[out_id].q_sketch.merge(KLL::construct_from_weighted_items(weighted_items, kll_config)); }
            }
            else
            {
                double count = in_bucket.q_sketch.get_count_in_range(_to_public_hash(start_p - 1), _to_public_hash(end_p - 1));
                if (count > 0)
                {
                    out_buckets[out_id].count += static_cast<uint64_t>(std::round(count));
                    auto sub_sketch = in_bucket.q_sketch.rebuild(_to_public_hash(start_p - 1), _to_public_hash(end_p - 1));
                    out_buckets[out_id].q_sketch.merge(sub_sketch);
                }
            }
            prev_p = current_p;
        }
        return out_buckets;
    }

    // Helper to merge two rings
    static Ring _merge_rings(const CompactRing &ring1, const CompactRing &ring2)
    {
        Ring merged_ring;
        merged_ring.reserve(ring1.size() + ring2.size());

        std::size_t i = 0, j = 0;
        while (i < ring1.size() && j < ring2.size())
        {
            if (ring1.m_points[i] <= ring2.m_points[j]) { merged_ring.push_back({ring1.m_points[i++], 0}); }
            else { merged_ring.push_back({ring2.m_points[j++], 0}); }
        }
        for (; i < ring1.size(); ++i) { merged_ring.push_back({ring1.m_points[i], 0}); }
        for (; j < ring2.size(); ++j) { merged_ring.push_back({ring2.m_points[j], 0}); }

        for (uint32_t i = 0; i < merged_ring.size(); ++i) { merged_ring[i].second = i; }

        return merged_ring;
    }

    // Helper to merge and sort partition ranges, combining overlapping/adjacent ranges
    static void _merge_and_sort_ranges(std::vector<std::pair<uint64_t, uint64_t>> &ranges)
    {
        if (ranges.empty()) return;

        // Sort by start position
        std::sort(ranges.begin(), ranges.end());

        // Merge overlapping or adjacent ranges
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.push_back(ranges[0]);

        for (uint32_t i = 1; i < ranges.size(); ++i)
        {
            auto &last = merged.back();
            const auto &current = ranges[i];

            // If overlapping or adjacent, merge them
            if (current.first <= last.second) { last.second = std::max(last.second, current.second); }
            else
            {
                merged.push_back(current);
            }
        }

        ranges = std::move(merged);
    }

    ReSketchConfig m_config;
    uint32_t m_width;
    uint32_t m_depth;
    std::vector<uint32_t> m_seeds;
    uint32_t m_partition_seed;   // Seed for the first hashing step (partition hash)
    KLLConfig m_kll_config;
    std::vector<std::pair<uint64_t, uint64_t>> m_partition_ranges;
    // Ranges this sketch is responsible for [(start, end), ...]
    static constexpr uint64_t _to_public_hash(fingerprint_type value) { return static_cast<uint64_t>(value); }
    static constexpr fingerprint_type _to_fingerprint(uint64_t value) { return static_cast<fingerprint_type>(value); }
    static constexpr bool _partition_range_end_is_saturated() { return sizeof(fingerprint_type) == sizeof(uint64_t); }
    static constexpr uint64_t _partition_range_end_public()
    {
        if constexpr (sizeof(fingerprint_type) < sizeof(uint64_t)) { return static_cast<uint64_t>(std::numeric_limits<fingerprint_type>::max()) + 1; }
        else
        {
            return std::numeric_limits<uint64_t>::max();
        }
    }

    static bool _is_hash_in_range(uint64_t h, uint64_t start, uint64_t end)
    {
        if (h < start) return false;
        if (_partition_range_end_is_saturated() && end == _partition_range_end_public()) return h <= end;
        return h < end;
    }

    static long double _fingerprint_domain_size() { return static_cast<long double>(std::numeric_limits<fingerprint_type>::max()) + 1.0L; }

    static fingerprint_type _calculate_split_point(uint32_t width_1, uint32_t width_2)
    {
        long double ratio = static_cast<long double>(width_1) / static_cast<long double>(width_1 + width_2);
        return static_cast<fingerprint_type>(ratio * _fingerprint_domain_size());
    }

    std::vector<fingerprint_type> m_a;
    std::vector<fingerprint_type> m_b;
    std::vector<fingerprint_type> m_a_inv;
    // Pre-calculated modular inverses of 'a' for each row to speed-up the reversible placement hash

    // Keep the export API compatible without retaining pairs in the search path.
    void _refresh_exported_rings() const
    {
        if (!m_rings_exported) return;
        m_exported_rings.resize(m_rings.size());
        for (std::size_t i = 0; i < m_rings.size(); ++i) m_exported_rings[i] = static_cast<Ring>(m_rings[i]);
    }

    std::vector<CompactRing> m_rings;
    mutable std::vector<Ring> m_exported_rings;
    mutable bool m_rings_exported = false;
    std::vector<std::vector<Bucket>> m_buckets;
};
