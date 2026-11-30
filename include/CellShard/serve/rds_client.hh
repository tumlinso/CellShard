#pragma once

#include <Cellerator/execution/streaming/source.hh>

namespace cellshard::serve {

namespace streaming = cellerator::execution::streaming;

inline constexpr size_t rds_max_cells = 16384;
inline constexpr size_t rds_max_pack_cells = 1024;
inline constexpr size_t rds_max_panel = 1048576;
inline constexpr size_t rds_max_reply_bytes = 64u*1024u*1024u;

enum class RdsOperation : uint8_t { describe = 1, requirements, read, announce, cancel };
enum class RdsStatus : uint8_t {
    ok, pending, invalid_argument, stale_source, invalid_data, capacity,
    io_error, unavailable, timeout, protocol_error
};

struct RdsCell {
    uint64_t dataset, row, generation;
};

struct RdsRequest {
    RdsOperation operation{};
    uint64_t dataset = 0; // Used by describe.
    // Nonzero daemon-local ID for announcing, consuming, or canceling a batch.
    uint64_t batch_id = 0;
    const RdsCell *cells = nullptr;
    size_t cell_count = 0;
    const uint32_t *panel = nullptr; // Empty selects all features in canonical order.
    size_t panel_count = 0;
    uint64_t deadline_ns = 0; // Absolute CLOCK_MONOTONIC time, or client default.
};

struct RdsWork {
    uint64_t source_bytes = 0, decoded_bytes = 0, extent_bytes = 0, appended_bytes = 0;
    uint64_t response_bytes = 0, unused_bytes = 0;
};

struct RdsReply {
    RdsStatus status = RdsStatus::invalid_argument;
    uint64_t entries = 0, cells = 0, features = 0, generation = 0, feature_axis = 0;
    bool source_verified = false;
    bool via_subprocess = false;
    RdsWork work{};
};

struct RdsClientOptions {
    const char *socket_path = nullptr;
    // Optional native executable for automatic read fallback. Pass an absolute path.
    const char *executable = nullptr;
    const char *manifest = nullptr;
    const char *cache_dir = nullptr;
    // The short daemon deadline covers connecting and acknowledging receipt.
    // Accepted reads use the caller's deadline, with time reserved for fallback.
    uint32_t timeout_ms = 30000, daemon_timeout_ms = 250, fallback_reserve_ms = 1000;
};

// Options and request arrays are borrowed through their last use. The client
// writes disjoint, aligned caller arrays (FP64 values, u32 indices, u64 offsets).
// Destination contents are valid after an ok reply only.
class RdsClient {
public:
    explicit RdsClient(RdsClientOptions options) noexcept : options_(options) {}
    RdsReply request(const RdsRequest &, streaming::SparseBuffers = {}) const noexcept;

private:
    RdsClientOptions options_;
};

// Bind an immutable dataset generation and panel to the standard FetchSource.
// The reader, client and panel stay live through use of the returned source.
class RdsRangeReader {
public:
    RdsReply open(const RdsClient &, uint64_t dataset, const uint32_t *panel,
                  size_t panel_count, uint64_t feature_axis = 0) noexcept;
    streaming::FetchSource source() noexcept;
    RdsReply requirements(streaming::CellRange) const noexcept;
    RdsReply read_into(streaming::CellRange, streaming::SparseBuffers) const noexcept;

private:
    RdsReply run(RdsOperation, streaming::CellRange, streaming::SparseBuffers) const noexcept;
    const RdsClient *client_ = nullptr;
    const uint32_t *panel_ = nullptr;
    size_t panel_count_ = 0;
    uint64_t dataset_ = 0, axis_ = 0;
    RdsReply description_{};
};

} // namespace cellshard::serve
