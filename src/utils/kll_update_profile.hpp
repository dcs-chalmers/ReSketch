#pragma once

#include <chrono>
#include <cstdint>

namespace resketch_profile {

using Clock = std::chrono::steady_clock;

struct CompactionStats {
    uint64_t events = 0;
    uint64_t sampled_events = 0;
    double sampled_ns = 0;
};

inline thread_local CompactionStats compaction_stats;
inline thread_local bool enabled = false;

inline void begin_compaction_measurement() {
    compaction_stats = {};
    enabled = true;
}

inline CompactionStats end_compaction_measurement() {
    enabled = false;
    return compaction_stats;
}

// Sampling compaction events to reduce overhead.
class CompactionScope {
public:
    CompactionScope() {
        if (!enabled) return;
        ++compaction_stats.events;
        m_sampled = (compaction_stats.events % 16) == 0;
        if (m_sampled) {
            ++compaction_stats.sampled_events;
            m_start = Clock::now();
        }
    }

    ~CompactionScope() {
        if (m_sampled) compaction_stats.sampled_ns += std::chrono::duration<double, std::nano>(Clock::now() - m_start).count();
    }

private:
    bool m_sampled = false;
    Clock::time_point m_start;
};

} // namespace resketch_profile
