#pragma once

#include "protocol.hh"
#include <Cellerator/io/buffers.hh>
#include <time.h>

namespace cellshard::serve::preloaded_wire {

namespace io = cellerator::io;

inline constexpr uint64_t version = 0x3130444c505343ull; // CSPLD01
inline constexpr size_t max_body_bytes = 64u*1024u*1024u;

enum class Operation : uint64_t {
    describe = 1, prepare, read, major_lengths, axis_requirements, read_axis
};

// Headers contain little-endian words only. For numeric data the three
// segments are values, indices, and offsets. For an axis they are row
// offsets, field offsets, and text. Length queries use the first segment.
struct Segments {
    uint64_t first = 0, second = 0, third = 0;
};

struct Request {
    uint64_t protocol = version;
    Operation operation{};
    uint64_t generation = 0;
    uint64_t row_first = 0, row_count = 0, column_first = 0, column_count = 0, axis = 0;
    Segments capacity{};
};

struct Reply {
    uint64_t protocol = version, status = 0, generation = 0, body_bytes = 0;
    uint64_t count = 0, service_ns = 0;
    Segments bytes{};
};

struct Description {
    uint64_t rows, columns, row_axis, column_axis, row_role, column_role;
    uint64_t layout, value, index, offset, entries, axes;
    uint64_t startup_ns, retained_bytes, budget_bytes;
};

static_assert(sizeof(Request) == 88 && sizeof(Reply) == 72 && sizeof(Description) == 120);
static_assert(uint8_t(io::Status::ok) == 0 && uint8_t(io::Status::io_error) == 8);
static_assert(uint8_t(io::Layout::dense) == 0 && uint8_t(io::Layout::csr) == 1
              && uint8_t(io::Layout::csc) == 2);
static_assert(uint8_t(io::ScalarType::invalid) == 0 && uint8_t(io::ScalarType::f64) == 12);

inline uint64_t now() noexcept {
    timespec time{};
    return clock_gettime(CLOCK_MONOTONIC, &time) == 0
        ? uint64_t(time.tv_sec)*1000000000ull + uint64_t(time.tv_nsec) : 0;
}

inline bool segment_size(Segments b, size_t *bytes) noexcept {
    if (b.first > max_body_bytes || b.second > max_body_bytes-b.first
        || b.third > max_body_bytes-b.first-b.second) return false;
    *bytes = size_t(b.first+b.second+b.third);
    return true;
}

inline bool capacity_fits(Segments required, Segments available) noexcept {
    return required.first <= available.first && required.second <= available.second
        && required.third <= available.third;
}

inline Segments numeric_segments(const io::ReadPlan &plan) noexcept {
    return {plan.value_bytes, plan.index_bytes, plan.offset_bytes};
}

inline bool axis_segments(io::AxisRequirements req, Segments *bytes) noexcept {
    if (req.rows >= max_body_bytes/sizeof(uint64_t)
        || req.fields >= max_body_bytes/sizeof(uint64_t) || req.text_bytes > max_body_bytes) return false;
    *bytes = {(req.rows+1)*sizeof(uint64_t), (req.fields+1)*sizeof(uint64_t), req.text_bytes};
    return true;
}

inline io::Block block(const Request &request) noexcept {
    return {{request.row_first, request.row_count}, {request.column_first, request.column_count}};
}

inline bool integer_type(io::ScalarType type) noexcept {
    return type >= io::ScalarType::i8 && type <= io::ScalarType::u64;
}

template<class Function>
bool with_integer(io::ScalarType type, Function fn) noexcept {
    using io::ScalarType;
    switch (type) {
        case ScalarType::i8: return fn.template operator()<int8_t>();
        case ScalarType::u8: return fn.template operator()<uint8_t>();
        case ScalarType::i16: return fn.template operator()<int16_t>();
        case ScalarType::u16: return fn.template operator()<uint16_t>();
        case ScalarType::i32: return fn.template operator()<int32_t>();
        case ScalarType::u32: return fn.template operator()<uint32_t>();
        case ScalarType::i64: return fn.template operator()<int64_t>();
        case ScalarType::u64: return fn.template operator()<uint64_t>();
        default: return false;
    }
}

// Return UINT64_MAX for a negative stored index. Valid extents are at most
// SIZE_MAX and valid indices are strictly below their extent.
inline uint64_t index_at(const void *storage, io::ScalarType type, uint64_t i) noexcept {
    using io::ScalarType;
    switch (type) {
        case ScalarType::i8: {
            const int8_t x = static_cast<const int8_t *>(storage)[i];
            return x < 0 ? UINT64_MAX : uint64_t(x);
        }
        case ScalarType::i16: {
            const int16_t x = static_cast<const int16_t *>(storage)[i];
            return x < 0 ? UINT64_MAX : uint64_t(x);
        }
        case ScalarType::i32: {
            const int32_t x = static_cast<const int32_t *>(storage)[i];
            return x < 0 ? UINT64_MAX : uint64_t(x);
        }
        case ScalarType::i64: {
            const int64_t x = static_cast<const int64_t *>(storage)[i];
            return x < 0 ? UINT64_MAX : uint64_t(x);
        }
        case ScalarType::u8: return static_cast<const uint8_t *>(storage)[i];
        case ScalarType::u16: return static_cast<const uint16_t *>(storage)[i];
        case ScalarType::u32: return static_cast<const uint32_t *>(storage)[i];
        case ScalarType::u64: return static_cast<const uint64_t *>(storage)[i];
        default: return UINT64_MAX;
    }
}

inline bool offsets_valid(const uint64_t *offsets, size_t count, uint64_t last) noexcept {
    if (offsets[0] || offsets[count] != last) return false;
    for (size_t i = 0; i < count; ++i)
        if (offsets[i] > offsets[i+1]) return false;
    return true;
}

inline bool sparse_payload_valid(const io::MatrixInfo &info, const io::ReadPlan &plan,
                                 const io::Buffers &buffers) noexcept {
    const bool csr = info.layout == io::Layout::csr;
    const uint64_t major = csr ? plan.block.rows.count : plan.block.columns.count;
    const uint64_t minor = csr ? plan.block.columns.count : plan.block.rows.count;
    return with_integer(info.offset, [&]<class T>() noexcept {
        const auto *offsets = static_cast<const T *>(buffers.offsets);
        if (offsets[0] || uint64_t(offsets[major]) != plan.entries) return false;
        for (uint64_t i = 0; i < major; ++i)
            if (offsets[i] > offsets[i+1]) return false;
        return true;
    }) && with_integer(info.index, [&]<class T>() noexcept {
        const auto *indices = static_cast<const T *>(buffers.indices);
        for (uint64_t i = 0; i < plan.entries; ++i)
            if ((T(-1) < T(0) && indices[i] < T(0)) || uint64_t(indices[i]) >= minor) return false;
        return true;
    });
}

} // namespace cellshard::serve::preloaded_wire
