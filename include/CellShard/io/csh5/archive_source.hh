#pragma once

#include <stddef.h>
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
    uint64_t entries;
    const uint64_t *partition_entries;
};

struct ArchiveRow {
    const uint32_t *indices;
    const void *values;  // Consecutive binary16 representations, two bytes per slot.
    uint32_t slots;
};

struct ArchiveRowBytes {
    const unsigned char *indices, *values;
    uint32_t slots;
};

// Borrowed view of one stored partition. Its arrays contain potentially
// unaligned native-endian bytes. Keep the caller's workspace alive through use.
class ArchivePartition {
public:
    uint32_t rows() const noexcept { return rows_; }
    bool row(uint32_t canonical_row, ArchiveRowBytes *out) const noexcept;
    bool validate_entries(uint32_t features, uint64_t *entries) const noexcept;

private:
    friend class ArchiveSource;
    bool bind(const void *blob, size_t bytes, uint32_t features, size_t *segment_positions) noexcept;

    const unsigned char *blob_ = nullptr;
    const unsigned char *segment_rows_ = nullptr, *canonical_to_exec_ = nullptr;
    const size_t *segment_positions_ = nullptr;
    uint32_t rows_ = 0, segments_ = 0;
};

class ArchiveSource {
public:
    ArchiveSource() noexcept = default;
    ~ArchiveSource();
    ArchiveSource(const ArchiveSource&) = delete;
    ArchiveSource& operator=(const ArchiveSource&) = delete;

    bool open(const char *path) noexcept;
    // Load the full labeled catalog for the extent server. Catalog views are
    // valid until another metadata load or destruction of the source.
    bool read_metadata() noexcept;
    // Load the row/partition directory, with optional feature identifiers.
    bool read_numeric_metadata() noexcept;
    bool read_observation_ids() noexcept;
    const SourceStamp& stamp() const noexcept { return stamp_; }
    const ArchiveMetadata& metadata() const noexcept { return metadata_; }
    const TextTable& observation_ids() const noexcept { return observation_ids_; }
    bool unchanged() const noexcept;

    // The returned workspace size is a conservative upper bound for reading
    // and binding a stored partition. Zero denotes an unsupported size.
    static size_t partition_workspace(uint64_t bytes) noexcept;
    static bool independent_workers() noexcept;
    bool read_partition_into(uint32_t partition_id, void *workspace, size_t capacity,
                             ArchivePartition *out, uint64_t *read_bytes) const noexcept;

    bool load_partition(uint32_t partition_id, uint64_t *read_bytes) noexcept;
    uint32_t partition_rows() const noexcept;
    uint32_t partition_features() const noexcept;
    // A row borrows the loaded partition until release or another partition load.
    bool row(uint32_t canonical_row, ArchiveRow *out) const noexcept;
    void release_partition() noexcept;

private:
    struct State;
    bool read_metadata_impl(bool need_labels) noexcept;
    State *state_ = nullptr;
    SourceStamp stamp_{};
    ArchiveMetadata metadata_{};
    TextTable observation_ids_{};
};

} // namespace cellshard::serve
