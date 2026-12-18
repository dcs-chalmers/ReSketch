#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

class FrequencySummary
{
public:
    virtual ~FrequencySummary() = default;

    virtual void update(uint64_t item) = 0;

    virtual double estimate(uint64_t item) const = 0;

    virtual std::vector<uint8_t> serialize() const { throw std::runtime_error("Serialization not implemented for this sketch type"); }

    virtual std::string get_sketch_type() const { return "unknown"; }

    virtual uint64_t get_max_memory_usage() const { return 0; }

protected:
    FrequencySummary() = default;
};
