#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace distributed
{

// ---------------------------------------------------------------------------
// ByteWriter: Helpers to serialize/deserialize data into byte buffers for network transmission.
//
// Usage:
//   ByteWriter w;
//   w.write(uint32_val);
//   w.write(some_string);
//   auto bytes = w.finish();
// ---------------------------------------------------------------------------
class ByteWriter
{
public:
    // Write a trivially-copyable scalar (uint8_t, uint32_t, uint64_t, float, double, enums, …).
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void write(const T &val)
    {
        const auto pos = m_buf.size();
        m_buf.resize(pos + sizeof(T));
        std::memcpy(m_buf.data() + pos, &val, sizeof(T));
    }

    void write_bool(bool val)
    {
        uint8_t v = val ? 1 : 0;
        write(v);
    }

    void write_string(const std::string &s)
    {
        write(static_cast<uint32_t>(s.size()));
        if (!s.empty())
        {
            const auto pos = m_buf.size();
            m_buf.resize(pos + s.size());
            std::memcpy(m_buf.data() + pos, s.data(), s.size());
        }
    }

    void write_bytes(const std::vector<uint8_t> &v)
    {
        write(static_cast<uint32_t>(v.size()));
        if (!v.empty())
        {
            const auto pos = m_buf.size();
            m_buf.resize(pos + v.size());
            std::memcpy(m_buf.data() + pos, v.data(), v.size());
        }
    }

    void write_u32_vec(const std::vector<uint32_t> &v)
    {
        write(static_cast<uint32_t>(v.size()));
        if (!v.empty())
        {
            const auto pos = m_buf.size();
            m_buf.resize(pos + v.size() * sizeof(uint32_t));
            std::memcpy(m_buf.data() + pos, v.data(), v.size() * sizeof(uint32_t));
        }
    }

    // Write a contiguous buffer/array of trivially-copyable elements without writing length.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void write_span(const T *ptr, size_t count)
    {
        if (count == 0) return;
        const auto pos = m_buf.size();
        m_buf.resize(pos + count * sizeof(T));
        std::memcpy(m_buf.data() + pos, ptr, count * sizeof(T));
    }

    // Consume and return the buffer.
    std::vector<uint8_t> finish() { return std::move(m_buf); }

private:
    std::vector<uint8_t> m_buf;
};

// ---------------------------------------------------------------------------
// ByteReader: reads values sequentially from a byte buffer.
//
// Usage:
//   ByteReader r(data);
//   auto id = r.read<uint32_t>();
//   auto name = r.read_string();
// ---------------------------------------------------------------------------
class ByteReader
{
public:
    explicit ByteReader(const std::vector<uint8_t> &data) : m_data(data.data()), m_size(data.size()) {}

    ByteReader(const uint8_t *data, size_t size) : m_data(data), m_size(size) {}

    // Read a trivially-copyable scalar.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    T read()
    {
        check(sizeof(T));
        T val;
        std::memcpy(&val, m_data + m_pos, sizeof(T));
        m_pos += sizeof(T);
        return val;
    }

    bool read_bool() { return read<uint8_t>() != 0; }

    std::string read_string()
    {
        uint32_t len = read<uint32_t>();
        check(len);
        std::string s(reinterpret_cast<const char *>(m_data + m_pos), len);
        m_pos += len;
        return s;
    }

    std::vector<uint8_t> read_bytes()
    {
        uint32_t len = read<uint32_t>();
        check(len);
        std::vector<uint8_t> v(m_data + m_pos, m_data + m_pos + len);
        m_pos += len;
        return v;
    }

    std::vector<uint32_t> read_u32_vec()
    {
        uint32_t count = read<uint32_t>();
        size_t byte_len = count * sizeof(uint32_t);
        check(byte_len);
        std::vector<uint32_t> v(count);
        std::memcpy(v.data(), m_data + m_pos, byte_len);
        m_pos += byte_len;
        return v;
    }

    // Read a contiguous buffer/array of trivially-copyable elements in-place.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void read_span(T *ptr, size_t count)
    {
        if (count == 0) return;
        check(count * sizeof(T));
        std::memcpy(ptr, m_data + m_pos, count * sizeof(T));
        m_pos += count * sizeof(T);
    }

    size_t remaining() const { return m_size - m_pos; }

private:
    void check(size_t n) const
    {
        if (m_pos + n > m_size) { throw std::runtime_error("ByteReader: read past end of buffer"); }
    }

    const uint8_t *m_data;
    size_t m_size;
    size_t m_pos = 0;
};

}   // namespace distributed
