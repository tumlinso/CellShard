#include "protocol.hh"

#include <unistd.h>

namespace cellshard::serve {
namespace {

using memory::status;
using wire::Operation;
using wire::Reply;
using wire::Request;

struct Connection {
    int fd = -1;
    ~Connection() { if (fd >= 0) close(fd); }
};

status exchange(Connection &connection, const char *path, const Request &request,
                const uint32_t *panel, Reply *reply) noexcept {
    sockaddr_un address{};
    socklen_t address_bytes = 0;
    if (!wire::socket_address(path, &address, &address_bytes)) return status::invalid_argument;

    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    connection.fd = fd;
    Reply found{};
    if (fd < 0 || !wire::set_timeout(fd, 120)
        || connect(fd, reinterpret_cast<const sockaddr *>(&address), address_bytes) != 0
        || !wire::same_user(fd, geteuid())
        || !wire::send_bytes(fd, &request, sizeof(request))
        || !wire::send_bytes(fd, panel, size_t(request.panel_count)*sizeof(uint32_t))
        || !wire::receive_bytes(fd, &found, sizeof(found))) return status::invalid_state;

    if (found.protocol != wire::version || found.status > uint64_t(status::cuda_failure)
        || found.body_bytes > wire::max_body_bytes
        || found.work.response_bytes != sizeof(found) + found.body_bytes
        || (found.status && (found.body_bytes || found.entries)))
        return status::invalid_state;
    *reply = found;
    return status(found.status);
}

status validate_range(const char *path, const Description &description, streaming::CellRange range) noexcept {
    return !path ? status::invalid_state
        : range.first > description.rows || range.count > description.rows - range.first ? status::invalid_argument
        : range.count > max_request_rows ? status::capacity_exceeded
        : status::success;
}

bool overlaps(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (!a_bytes || !b_bytes) return false;
    const auto p = reinterpret_cast<uintptr_t>(a), q = reinterpret_cast<uintptr_t>(b);
    return p < q ? q - p < a_bytes : p - q < b_bytes;
}

} // namespace

status describe(const char *socket_path, Description *description, void *catalog, size_t catalog_capacity) noexcept {
    if (!description || bool(catalog) != bool(catalog_capacity)) return status::invalid_argument;

    Request request{};
    request.operation = Operation::describe;
    request.catalog_capacity = catalog_capacity;
    Reply reply{};
    Connection connection;
    const auto result = exchange(connection, socket_path, request, nullptr, &reply);
    if (result != status::success) return result;

    Description found{};
    if (reply.entries || reply.body_bytes < sizeof(found)
        || !wire::receive_bytes(connection.fd, &found, sizeof(found))
        || found.features > uint64_t(UINT32_MAX) + 1
        || found.catalog_bytes > wire::max_catalog_bytes) return status::invalid_state;
    const uint64_t catalog_bytes = catalog_capacity ? found.catalog_bytes : 0;
    if (catalog_bytes > catalog_capacity || reply.body_bytes != sizeof(found) + catalog_bytes
        || !wire::receive_bytes(connection.fd, catalog, size_t(catalog_bytes))) return status::invalid_state;

    *description = found;
    return status::success;
}

status Client::open(const char *socket_path, const uint32_t *panel, size_t panel_count, uint64_t feature_axis,
                    const Description *expected) noexcept {
    if (panel_count && !panel) return status::invalid_argument;
    if (panel_count > max_request_features) return status::capacity_exceeded;
    Description found{};
    const auto result = describe(socket_path, &found);
    if (result != status::success) return result;
    if (expected && (expected->source_generation != found.source_generation
        || expected->rows != found.rows || expected->features != found.features)) return status::invalid_state;
    if (panel_count > found.features) return status::invalid_argument;
    for (size_t i = 0; i < panel_count; ++i)
        if (panel[i] >= found.features) return status::invalid_argument;

    socket_path_ = socket_path;
    panel_ = panel;
    panel_count_ = panel_count;
    feature_axis_ = feature_axis;
    description_ = found;
    return status::success;
}

streaming::FetchSource Client::source() noexcept {
    if (!socket_path_) return {};
    using streaming::ScalarType;
    const streaming::SourceInfo info{description_.rows, panel_count_, feature_axis_,
                                     ScalarType::f16, ScalarType::u32, ScalarType::u64};
    return {this, info,
        [](void *context, streaming::CellRange range, uint64_t *entries) noexcept {
            return static_cast<Client *>(context)->requirements(range, entries);
        },
        [](void *context, streaming::CellRange range, streaming::SparseBuffers buffers,
           streaming::ReadStats *stats) noexcept {
            WorkStats work{};
            const auto result = static_cast<Client *>(context)->read_into(range, buffers, stats ? &work : nullptr);
            if (stats) {
                stats->compressed_bytes = work.source_bytes > UINT64_MAX - work.extent_bytes
                    ? UINT64_MAX : work.source_bytes + work.extent_bytes;
                stats->decoded_bytes = result == status::success ? work.response_bytes - sizeof(Reply) : 0;
            }
            return result;
        }, nullptr};
}

status Client::requirements(streaming::CellRange range, uint64_t *entries, WorkStats *stats) noexcept {
    if (stats) *stats = {};
    if (!entries) return status::invalid_argument;
    const auto valid = validate_range(socket_path_, description_, range);
    if (valid != status::success) return valid;

    const Request request{wire::version, Operation::requirements, description_.source_generation,
                          range.first, range.count, panel_count_};
    Reply reply{};
    Connection connection;
    const auto result = exchange(connection, socket_path_, request, panel_, &reply);
    if (stats) *stats = reply.work;
    if (result != status::success) return result;
    const uint64_t offset_bytes = (range.count + 1)*sizeof(uint64_t);
    if (reply.body_bytes || reply.entries > range.count*panel_count_
        || reply.entries > (wire::max_body_bytes - offset_bytes)/(sizeof(uint32_t) + sizeof(uint16_t)))
        return status::invalid_state;

    *entries = reply.entries;
    return status::success;
}

status Client::read_into(streaming::CellRange range, streaming::SparseBuffers buffers, WorkStats *stats) noexcept {
    if (stats) *stats = {};
    const auto valid = validate_range(socket_path_, description_, range);
    if (valid != status::success) return valid;
    const size_t offset_bytes = (size_t(range.count) + 1)*sizeof(uint64_t);
    if (!buffers.offsets || (buffers.index_bytes && !buffers.indices) || (buffers.value_bytes && !buffers.values))
        return status::invalid_argument;
    if (reinterpret_cast<uintptr_t>(buffers.offsets)%alignof(uint64_t)
        || reinterpret_cast<uintptr_t>(buffers.indices)%alignof(uint32_t)
        || reinterpret_cast<uintptr_t>(buffers.values)%alignof(uint16_t)) return status::invalid_alignment;
    if (offset_bytes > buffers.offset_bytes) return status::capacity_exceeded;

    const Request request{wire::version, Operation::read_into, description_.source_generation,
                          range.first, range.count, panel_count_,
                          buffers.offset_bytes, buffers.index_bytes, buffers.value_bytes};
    Reply reply{};
    Connection connection;
    const auto result = exchange(connection, socket_path_, request, panel_, &reply);
    if (stats) *stats = reply.work;
    if (result != status::success) return result;
    if (reply.entries > range.count*panel_count_
        || reply.entries > (wire::max_body_bytes - offset_bytes)/(sizeof(uint32_t) + sizeof(uint16_t)))
        return status::invalid_state;
    const size_t index_bytes = size_t(reply.entries)*sizeof(uint32_t);
    const size_t value_bytes = size_t(reply.entries)*sizeof(uint16_t);
    if (reply.body_bytes != offset_bytes + index_bytes + value_bytes
        || index_bytes > buffers.index_bytes || value_bytes > buffers.value_bytes) return status::invalid_state;
    if (overlaps(buffers.offsets, offset_bytes, buffers.indices, index_bytes)
        || overlaps(buffers.offsets, offset_bytes, buffers.values, value_bytes)
        || overlaps(buffers.indices, index_bytes, buffers.values, value_bytes)) return status::invalid_argument;

    if (!wire::receive_bytes(connection.fd, buffers.offsets, offset_bytes)
        || !wire::receive_bytes(connection.fd, buffers.indices, index_bytes)
        || !wire::receive_bytes(connection.fd, buffers.values, value_bytes)) return status::invalid_state;

    auto *offsets = static_cast<const uint64_t *>(buffers.offsets);
    auto *indices = static_cast<const uint32_t *>(buffers.indices);
    if (offsets[0] || offsets[range.count] != reply.entries) return status::invalid_state;
    for (size_t i = 0; i < range.count; ++i) {
        const uint64_t first = offsets[i], end = offsets[i + 1];
        if (end < first || end > reply.entries) return status::invalid_state;
        for (uint64_t j = first; j < end; ++j)
            if (indices[j] >= panel_count_ || (j > first && indices[j] <= indices[j - 1])) return status::invalid_state;
    }
    return status::success;
}

} // namespace cellshard::serve
