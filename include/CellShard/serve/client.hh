#pragma once

#include <Cellerator/execution/streaming/source.hh>

namespace cellshard::serve {

namespace streaming = cellerator::execution::streaming;
namespace memory = cellerator::memory;

inline constexpr uint64_t max_request_rows = 16384;
inline constexpr uint64_t max_request_features = 1048576;
inline constexpr uint64_t max_response_bytes = 64u*1024u*1024u;

struct Description {
    uint64_t rows = 0, features = 0;
    uint64_t source_generation = 0, catalog_bytes = 0;
};

struct WorkStats {
    uint64_t source_bytes = 0, extent_bytes = 0, appended_bytes = 0;
    // Framed reply size, including the reply header.
    uint64_t response_bytes = 0;
};

// A null catalog with zero capacity requests only the description. To retrieve
// the versioned catalog blob, supply storage of at least catalog_bytes bytes.
memory::status describe(const char *socket_path, Description *description,
                        void *catalog = nullptr, size_t catalog_capacity = 0) noexcept;

// Borrow the socket path and unique, ordered archive feature ordinals. Keep
// those inputs and the Client at stable addresses for the lifetime of any
// FetchSource bound to it. Each call uses one connection to the bound source
// generation. The feature axis tag identifies the caller's selected panel.
// Pass the description used to select the panel to reject a source change
// between reading the catalog and opening the client.
class Client {
public:
    memory::status open(const char *socket_path, const uint32_t *panel,
                        size_t panel_count, uint64_t feature_axis,
                        const Description *expected = nullptr) noexcept;

    streaming::FetchSource source() noexcept;

    memory::status requirements(streaming::CellRange range, uint64_t *entries,
                                WorkStats *stats = nullptr) noexcept;

    // Arrays must be disjoint, host-resident, and aligned for u64 offsets, u32
    // panel-local indices and f16 values. Contents are valid on success.
    memory::status read_into(streaming::CellRange range, streaming::SparseBuffers buffers,
                             WorkStats *stats = nullptr) noexcept;

private:
    const char *socket_path_ = nullptr;
    const uint32_t *panel_ = nullptr;
    size_t panel_count_ = 0;
    uint64_t feature_axis_ = 0;
    Description description_{};
};

} // namespace cellshard::serve
