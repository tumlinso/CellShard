#pragma once

#include <stddef.h>
#include <stdint.h>

namespace cellshard::serve {

struct SourceStamp;

inline constexpr uint32_t tile_rows = 2048;

enum class ExtentStatus { ok, not_found, capacity, invalid, stale, io, busy };
enum class ExtentEncoding : uint8_t { binary16 = 2, binary64 = 8 };

struct ExtentRef {
    uint64_t first_row, file_offset;
    uint32_t row_count, feature_count, entry_count, directory_crc;
};

struct ExtentPosting {
    uint32_t feature, begin, count, row_crc, value_crc;
};

template<class ValueBits>
struct BasicExtentTile {
    uint64_t first_row;
    uint32_t row_count, feature_count, entry_count;
    const ExtentPosting *postings;
    const uint16_t *rows;
    const ValueBits *values;
};

using ExtentTile = BasicExtentTile<uint16_t>;
using ExtentTile64 = BasicExtentTile<uint64_t>;

// One writer. The catalog and committed extent bytes remain stable until close.
// The quota bounds newly committed bytes, including directories and alignment.
// max_tiles provisions both directory buffers; transactions allocate nothing.
class ExtentStore {
public:
    ExtentStore() noexcept = default;
    ~ExtentStore();
    ExtentStore(const ExtentStore &) = delete;
    ExtentStore &operator=(const ExtentStore &) = delete;

    ExtentStatus open(const char *path, const SourceStamp &source, uint64_t quota,
                      uint32_t max_tiles, ExtentEncoding encoding = ExtentEncoding::binary16) noexcept;
    ExtentStatus create(const char *path, const SourceStamp &source, uint64_t quota,
                        uint32_t max_tiles, const void *catalog, size_t catalog_bytes,
                        ExtentEncoding encoding = ExtentEncoding::binary16) noexcept;
    void close() noexcept;

    const void *catalog(size_t *bytes) const noexcept;
    uint64_t committed_bytes() const noexcept { return committed_end_; }
    bool find(uint64_t first_row, ExtentRef *ref) const noexcept;

    // Optional counters accumulate bytes moved by I/O, including on failure.
    ExtentStatus read_directory(const ExtentRef &ref, ExtentPosting *postings, uint32_t capacity,
                                uint64_t *bytes = nullptr) const noexcept;
    ExtentStatus read_posting(const ExtentRef &ref, const ExtentPosting &posting,
                              uint16_t *rows, uint16_t *values, uint32_t capacity,
                              uint64_t *bytes = nullptr) const noexcept;
    ExtentStatus read_posting64(const ExtentRef &ref, const ExtentPosting &posting,
                                uint16_t *rows, uint64_t *values, uint32_t capacity,
                                uint64_t *bytes = nullptr) const noexcept;

    // A failed append may be aborted without publishing any of its tiles.
    // The input lists are contiguous by feature, with ascending unique local rows.
    ExtentStatus begin() noexcept;
    ExtentStatus append(const ExtentTile &tile, uint64_t *bytes = nullptr) noexcept;
    ExtentStatus append64(const ExtentTile64 &tile, uint64_t *bytes = nullptr) noexcept;
    ExtentStatus commit(uint64_t *bytes = nullptr) noexcept;
    void abort() noexcept;

private:
    ExtentStatus provision(uint64_t quota, uint32_t max_tiles) noexcept;
    ExtentStatus read_posting_bits(const ExtentRef &, const ExtentPosting &, uint16_t *rows,
                                  void *values, uint32_t capacity, uint64_t *bytes) const noexcept;
    template<class ValueBits>
    ExtentStatus append_tile(const BasicExtentTile<ValueBits> &, uint64_t *bytes) noexcept;

    int fd_ = -1;
    void *catalog_ = nullptr;
    size_t catalog_bytes_ = 0;
    uint64_t committed_end_ = 0, directory_offset_ = 0, pending_end_ = 0, quota_ = 0, sequence_ = 0;
    uint64_t source_[8]{};
    ExtentRef *directory_ = nullptr;
    ExtentRef *pending_ = nullptr;
    ExtentEncoding encoding_ = ExtentEncoding::binary16;
    uint32_t catalog_crc_ = 0, count_ = 0, pending_count_ = 0, max_tiles_ = 0;
    bool transaction_ = false, publish_failed_ = false;
};

} // namespace cellshard::serve
