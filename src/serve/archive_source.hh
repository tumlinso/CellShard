#pragma once

#include <stdint.h>

namespace cellshard::serve {

struct SourceStamp {
    uint64_t device, inode, bytes;
    uint64_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    uint64_t generation;
};

struct TextTable {
    uint64_t count;
    // IDs are slices of one byte array. A slice may include a trailing NUL.
    const uint64_t *offsets;
    const char *data;
    uint64_t bytes;
};

struct ArchiveMetadata {
    uint64_t rows;
    uint32_t feature_count, partition_count, dataset_count;
    const uint64_t *partition_rows;  // Global row offsets, partition_count + 1 entries.
    const uint64_t *partition_input_bytes;
    const uint64_t *dataset_begin, *dataset_end;
    TextTable dataset_ids, feature_ids;
};

struct ArchiveRow {
    const uint32_t *indices;
    const void *values;  // Consecutive binary16 representations, two bytes per slot.
    uint32_t slots;
};

class ArchiveSource {
public:
    ArchiveSource() noexcept = default;
    ~ArchiveSource();
    ArchiveSource(const ArchiveSource&) = delete;
    ArchiveSource& operator=(const ArchiveSource&) = delete;

    bool open(const char *path) noexcept;
    // Load the catalog only when a new extent store needs it. Views borrow this source.
    bool read_metadata() noexcept;
    const SourceStamp& stamp() const noexcept { return stamp_; }
    const ArchiveMetadata& metadata() const noexcept { return metadata_; }
    bool unchanged() const noexcept;

    bool load_partition(uint32_t partition_id, uint64_t *read_bytes) noexcept;
    uint32_t partition_rows() const noexcept;
    uint32_t partition_features() const noexcept;
    // A row borrows the loaded partition until release or another partition load.
    bool row(uint32_t canonical_row, ArchiveRow *out) const noexcept;
    void release_partition() noexcept;

private:
    struct State;
    State *state_ = nullptr;
    SourceStamp stamp_{};
    ArchiveMetadata metadata_{};
};

} // namespace cellshard::serve
