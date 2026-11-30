#pragma once

#include <CellShard/serve/client.hh>

namespace cellshard::serve {

using ConnectionHandler = void (*)(int, void *) noexcept;

// Run a same-user foreground listener. Each accepted connection is handled
// serially and closed as soon as the handler returns.
int serve_connections(const char *path, ConnectionHandler handle, void *context) noexcept;

struct Service {
    void *context = nullptr;
    Description description{};
    const void *catalog = nullptr;

    // Calls are serialized. Validate unique panel ordinals and produce exact
    // panel-local CSR in the supplied capacities. Set entries on success.
    memory::status (*requirements)(void *, streaming::CellRange, const uint32_t *, size_t,
                                   uint64_t *entries, WorkStats *) noexcept = nullptr;
    memory::status (*read_into)(void *, streaming::CellRange, const uint32_t *, size_t,
                                streaming::SparseBuffers, uint64_t *entries,
                                WorkStats *) noexcept = nullptr;
};

// Run the foreground listener through SIGINT or SIGTERM. The service and
// catalog remain live for the duration of the call.
int serve_socket(const char *path, const Service &service) noexcept;

} // namespace cellshard::serve
