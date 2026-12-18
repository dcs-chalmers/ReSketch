#pragma once

#include "frequency_summary_config.hpp"

#include "frequency_summary.hpp"
#include "hash/xxhash64.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#define LONG_PRIME 2147483647

// A Count-Min Sketch that supports in-place compression via CM-SKTC (Harris et al., TNSM 2023).
// Uses additional hash functions g_j to map old column indices to new ones, enabling arbitrary compression ratios.
// After compression, queries compose g_j with the original hash h_j: query/update uses g_j(h_j(f)) rather than h_j(f) % w'.

/// Compression mode for CMS compression operations.
enum class CompressionMode
{
    SUM,   // Sum Compression: new_counter[j] = sum of all counters mapping to j. Same accuracy as fresh CMS at target size.
    MAX    // Maximum Compression: new_counter[j] = max of all counters mapping to j. Better accuracy, no under-estimation.
};

class CMSCompressible : public FrequencySummary
{
public:
    explicit CMSCompressible(const CountMinConfig &config) : m_config(config) { _initialize_from_config(); }

    void update(uint64_t item) override
    {
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            uint32_t pos = _effective_hash(item, i);
            m_table[i][pos]++;
        }
    }

    double estimate(uint64_t item) const override
    {
        uint32_t min_count = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            uint32_t pos = _effective_hash(item, i);
            min_count = std::min(min_count, m_table[i][pos]);
        }
        return static_cast<double>(min_count);
    }

    void merge(const CMSCompressible &other)
    {
        if (m_width != other.m_width || m_depth != other.m_depth) { throw std::invalid_argument("Cannot merge CMS sketches with different dimensions."); }
        if (m_original_width != other.m_original_width || m_hash_a != other.m_hash_a || m_hash_b != other.m_hash_b || m_g_a != other.m_g_a || m_g_b != other.m_g_b ||
            m_layer_widths != other.m_layer_widths)
        {
            throw std::invalid_argument("Cannot merge CMS sketches with different hash functions.");
        }

        for (unsigned int i = 0; i < m_depth; ++i)
        {
            for (unsigned int j = 0; j < m_width; ++j) { m_table[i][j] += other.m_table[i][j]; }
        }
    }

    uint64_t get_max_memory_usage() const override
    {
        uint64_t table_memory = static_cast<uint64_t>(m_depth) * m_width * sizeof(uint32_t);

        return table_memory;
    }

    static uint32_t calculate_max_width(uint32_t total_memory_bytes, uint32_t depth)
    {
        if (depth == 0) return 0;

        uint32_t max_counters = total_memory_bytes / sizeof(uint32_t);
        return static_cast<uint32_t>(max_counters / depth);
    }

    // ==================== Compression (Shrink) Operations ====================

    // Create a new empty sketch with identical hash functions (original hashes + all compression layers).
    CMSCompressible clone_empty() const { return CMSCompressible(_clone_t{}, *this); }

    void shrink(uint32_t new_width)
    {
        if (new_width >= m_width) return;
        compress_in_place(new_width, CompressionMode::SUM);
    }

    void compress_in_place(uint32_t new_width, CompressionMode mode = CompressionMode::SUM)
    {
        if (new_width >= m_width) return;
        if (new_width == 0) throw std::invalid_argument("Cannot compress to width 0");

        uint64_t compression_round = static_cast<uint64_t>(m_g_a[0].size());
        uint64_t rng_seed = (m_config.seed != 0) ? m_config.seed + m_depth + compression_round : std::random_device{}();
        std::mt19937_64 rng(rng_seed);
        std::uniform_int_distribution<uint32_t> dist;

        for (uint32_t i = 0; i < m_depth; ++i)
        {
            uint64_t g_a = dist(rng) | 1;   // ensure odd, non-zero
            uint64_t g_b = dist(rng);

            std::vector<uint32_t> new_row(new_width, 0);
            for (uint32_t j = 0; j < m_width; ++j)
            {
                uint32_t target = static_cast<uint32_t>(((g_a * j + g_b) % LONG_PRIME) % new_width);
                if (mode == CompressionMode::SUM) { new_row[target] += m_table[i][j]; }
                else
                {
                    new_row[target] = std::max(new_row[target], m_table[i][j]);
                }
            }
            m_table[i] = std::move(new_row);

            m_g_a[i].push_back(g_a);
            m_g_b[i].push_back(g_b);
            m_layer_widths[i].push_back(new_width);
        }
        m_width = new_width;
    }

    uint32_t get_width() const { return m_width; }
    uint32_t get_depth() const { return m_depth; }
    const std::vector<uint64_t> &get_hash_a() const { return m_hash_a; }
    const std::vector<uint64_t> &get_hash_b() const { return m_hash_b; }

    // ==================== Serialization ====================
    std::vector<uint8_t> serialize() const override
    {
        distributed::ByteWriter w;

        // Write config
        w.write(m_depth);
        w.write(m_original_width);
        w.write(m_width);

        // Write hash params
        w.write_span(m_hash_a.data(), m_depth);
        w.write_span(m_hash_b.data(), m_depth);

        // Write compression layers
        uint32_t num_layers = m_g_a.empty() ? 0 : m_g_a[0].size();
        w.write(num_layers);

        for (uint32_t layer = 0; layer < num_layers; ++layer)
        {
            // Write layer width for this compression round
            uint32_t layer_width = m_layer_widths[0][layer];
            w.write(layer_width);

            // Write g_a and g_b for all rows
            for (uint32_t d = 0; d < m_depth; ++d)
            {
                w.write(m_g_a[d][layer]);
                w.write(m_g_b[d][layer]);
            }
        }

        // Write table
        for (uint32_t d = 0; d < m_depth; ++d) { w.write_span(m_table[d].data(), m_width); }

        return w.finish();
    }

    static std::unique_ptr<CMSCompressible> deserialize(const std::vector<uint8_t> &data)
    {
        distributed::ByteReader r(data);

        // Read config
        uint32_t depth = r.read<uint32_t>();
        uint32_t original_width = r.read<uint32_t>();
        uint32_t current_width = r.read<uint32_t>();

        // Create config
        CountMinConfig config;
        config.calculate_from = "WIDTH_DEPTH";
        config.width = current_width;
        config.depth = depth;
        config.seed = 0;   // Will be overridden

        auto sketch = std::make_unique<CMSCompressible>(config);

        // Override values
        sketch->m_original_width = original_width;
        sketch->m_width = current_width;

        // Read hash params
        r.read_span(sketch->m_hash_a.data(), depth);
        r.read_span(sketch->m_hash_b.data(), depth);

        // Read compression layers
        uint32_t num_layers = r.read<uint32_t>();

        if (num_layers > 0)
        {
            // Initialize compression layer vectors
            sketch->m_g_a.resize(depth);
            sketch->m_g_b.resize(depth);
            sketch->m_layer_widths.resize(depth);

            for (uint32_t d = 0; d < depth; ++d)
            {
                sketch->m_g_a[d].resize(num_layers);
                sketch->m_g_b[d].resize(num_layers);
                sketch->m_layer_widths[d].resize(num_layers);
            }

            for (uint32_t layer = 0; layer < num_layers; ++layer)
            {
                uint32_t layer_width = r.read<uint32_t>();

                for (uint32_t d = 0; d < depth; ++d)
                {
                    sketch->m_g_a[d][layer] = r.read<uint64_t>();
                    sketch->m_g_b[d][layer] = r.read<uint64_t>();
                    sketch->m_layer_widths[d][layer] = layer_width;
                }
            }
        }

        // Read table
        sketch->m_table.resize(depth);
        for (uint32_t d = 0; d < depth; ++d)
        {
            sketch->m_table[d].resize(current_width);
            r.read_span(sketch->m_table[d].data(), current_width);
        }

        return sketch;
    }

    std::string get_sketch_type() const override { return "cms"; }

private:
    /// Compute the effective column index for an item in a given row,
    /// composing the original hash h_j with all compression layers g¹_j, g²_j, ...
    /// h_j(f) = (m_hash_a[j] * f + m_hash_b[j]) % LONG_PRIME
    /// col = h_j(f) % m_original_width
    /// then for each compression layer k: col = g^k_j(col)
    uint32_t _effective_hash(uint64_t item, uint32_t row_index) const
    {
        uint64_t h = (m_hash_a[row_index] * item + m_hash_b[row_index]) % LONG_PRIME;
        uint32_t col = static_cast<uint32_t>(h % m_original_width);

        const auto &g_a_vec = m_g_a[row_index];
        const auto &g_b_vec = m_g_b[row_index];
        const auto &w_vec = m_layer_widths[row_index];
        for (size_t k = 0; k < g_a_vec.size(); ++k) { col = static_cast<uint32_t>(((g_a_vec[k] * col + g_b_vec[k]) % LONG_PRIME) % w_vec[k]); }
        return col;
    }

    // Tag type for clone_empty constructor.
    struct _clone_t
    {
    };

    // Private constructor: creates a zeroed sketch sharing the exact hash infrastructure of src sketch.
    CMSCompressible(_clone_t, const CMSCompressible &src)
        : m_config(src.m_config), m_width(src.m_width), m_depth(src.m_depth), m_original_width(src.m_original_width), m_hash_a(src.m_hash_a), m_hash_b(src.m_hash_b),
          m_g_a(src.m_g_a), m_g_b(src.m_g_b), m_layer_widths(src.m_layer_widths)
    { m_table.assign(m_depth, std::vector<uint32_t>(m_width, 0)); }

    void _initialize_from_config()
    {
        if (m_config.calculate_from == "EPSILON_DELTA")
        {
            m_width = static_cast<uint32_t>(std::ceil(M_E / m_config.epsilon));
            m_depth = static_cast<uint32_t>(std::ceil(std::log(1.0 / m_config.delta)));
        }
        else if (m_config.calculate_from == "WIDTH_DEPTH")
        {
            m_width = m_config.width;
            m_depth = m_config.depth;
        }
        else
        {
            throw std::invalid_argument("Invalid 'calculate_from' value in CountMinConfig.");
        }

        m_original_width = m_width;

        m_table.assign(m_depth, std::vector<uint32_t>(m_width, 0));

        // Seed == 0: random. Seed != 0: deterministic
        uint64_t rng_seed = (m_config.seed != 0) ? m_config.seed : std::random_device{}();
        std::mt19937_64 rng(rng_seed);
        std::uniform_int_distribution<uint32_t> dist;
        m_hash_a.resize(m_depth);
        m_hash_b.resize(m_depth);
        for (uint32_t i = 0; i < m_depth; ++i)
        {
            // For a*x + b, 'a' must be non-zero (and ideally odd).
            m_hash_a[i] = dist(rng) | 1;   // Ensure 'a' is odd and non-zero
            m_hash_b[i] = dist(rng);
        }

        // Initialize empty compression layer chains.
        m_g_a.resize(m_depth);
        m_g_b.resize(m_depth);
        m_layer_widths.resize(m_depth);
    }

    CountMinConfig m_config;
    uint32_t m_width;
    uint32_t m_depth;
    uint32_t m_original_width;   // width at construction time (h_j(f) % m_original_width)
    std::vector<std::vector<uint32_t>> m_table;

    // Original pairwise hash parameters for h_j(f) = (a*f + b) % LONG_PRIME (never change).
    std::vector<uint64_t> m_hash_a;
    std::vector<uint64_t> m_hash_b;

    // Compression-layer chains (one entry per compression, per row).
    // g^k_j(x) = ((g_a * x + g_b) % LONG_PRIME) % layer_width
    std::vector<std::vector<uint64_t>> m_g_a;
    std::vector<std::vector<uint64_t>> m_g_b;
    std::vector<std::vector<uint32_t>> m_layer_widths;
};
