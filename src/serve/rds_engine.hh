#pragma once

#include <CellShard/serve/rds_client.hh>

namespace cellshard::serve {

struct RdsOptions {
    uint64_t checkpoint_spacing = 8ull<<20, cache_bytes = 1ull<<30;
    uint32_t lookahead = 2;
    bool background = true, early = true;
};

class RdsEngine {
public:
    struct State;

    RdsEngine() noexcept = default;
    ~RdsEngine();
    RdsEngine(const RdsEngine&) = delete;
    RdsEngine& operator=(const RdsEngine&) = delete;

    // Manifest entries are numeric dataset IDs and absolute RDS paths, tab separated.
    RdsStatus open(const char *manifest, const char *cache_dir,
                   const RdsOptions &options = {}) noexcept;
    // Calls use one frontend thread. The engine owns its background workers.
    RdsReply process(const RdsRequest &, streaming::SparseBuffers = {}) noexcept;
    void close() noexcept;
private:
    State *state_ = nullptr;
};

} // namespace cellshard::serve
