#include "socket_server.hh"
#include "protocol.hh"

#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellshard::serve {
namespace {

using memory::status;
using wire::Operation;
using wire::Reply;
using wire::Request;

volatile sig_atomic_t stop_requested = 0;

void stop(int) noexcept { stop_requested = 1; }

bool send_header(int fd, Reply *reply, status result) noexcept {
    reply->status = uint64_t(result);
    reply->work.response_bytes = sizeof(Reply) + reply->body_bytes;
    return wire::send_bytes(fd, reply, sizeof(Reply));
}

void handle_request(int fd, const Service &service, uint32_t *panel, char *response) noexcept {
    Request request{};
    if (!wire::receive_bytes(fd, &request, sizeof(request)) || request.protocol != wire::version) return;
    const auto &description = service.description;
    Reply reply{};

    if (request.operation == Operation::describe) {
        if (request.source_generation || request.first || request.count || request.panel_count
            || request.offset_bytes || request.index_bytes || request.value_bytes) {
            send_header(fd, &reply, status::invalid_argument);
            return;
        }
        if (request.catalog_capacity && request.catalog_capacity < description.catalog_bytes) {
            send_header(fd, &reply, status::capacity_exceeded);
            return;
        }
        const size_t catalog_bytes = request.catalog_capacity ? size_t(description.catalog_bytes) : 0;
        reply.body_bytes = sizeof(description) + catalog_bytes;
        if (send_header(fd, &reply, status::success)
            && wire::send_bytes(fd, &description, sizeof(description)))
            wire::send_bytes(fd, service.catalog, catalog_bytes);
        return;
    }

    const bool size_only = request.operation == Operation::requirements;
    if ((!size_only && request.operation != Operation::read_into) || request.catalog_capacity
        || (size_only && (request.offset_bytes || request.index_bytes || request.value_bytes))
        || request.first > description.rows || request.count > description.rows - request.first
        || request.panel_count > description.features) {
        send_header(fd, &reply, status::invalid_argument);
        return;
    }
    if (request.source_generation != description.source_generation) {
        send_header(fd, &reply, status::invalid_state);
        return;
    }
    if (request.count > max_request_rows || request.panel_count > max_request_features) {
        send_header(fd, &reply, status::capacity_exceeded);
        return;
    }
    const size_t panel_count = size_t(request.panel_count);
    if (!wire::receive_bytes(fd, panel, panel_count*sizeof(uint32_t))) return;
    for (size_t i = 0; i < panel_count; ++i) {
        if (panel[i] < description.features) continue;
        send_header(fd, &reply, status::invalid_argument);
        return;
    }

    const streaming::CellRange range{request.first, request.count};
    uint64_t entries = 0;
    const size_t offsets_bytes = (size_t(range.count) + 1)*sizeof(uint64_t);
    const size_t entry_bytes = sizeof(uint32_t) + sizeof(uint16_t);
    size_t capacity = size_t(wire::max_body_bytes - offsets_bytes)/entry_bytes;
    if (size_only) {
        auto result = service.requirements(service.context, range, panel, panel_count, &entries, &reply.work);
        if (result == status::success && entries > range.count*panel_count) result = status::invalid_state;
        if (result == status::success && entries > capacity) result = status::capacity_exceeded;
        if (result == status::success) reply.entries = entries;
        send_header(fd, &reply, result);
        return;
    }

    if (request.offset_bytes < offsets_bytes) {
        send_header(fd, &reply, status::capacity_exceeded);
        return;
    }
    if (request.index_bytes/sizeof(uint32_t) < capacity)
        capacity = size_t(request.index_bytes/sizeof(uint32_t));
    if (request.value_bytes/sizeof(uint16_t) < capacity)
        capacity = size_t(request.value_bytes/sizeof(uint16_t));
    const uint64_t dense_entries = range.count*panel_count;
    if (dense_entries < capacity) capacity = size_t(dense_entries);

    auto *offsets = reinterpret_cast<uint64_t *>(response);
    auto *indices = response + offsets_bytes;
    auto *values = indices + capacity*sizeof(uint32_t);
    const streaming::SparseBuffers output{values, indices, offsets,
                                         capacity*sizeof(uint16_t), capacity*sizeof(uint32_t), offsets_bytes};
    auto result = service.read_into(service.context, range, panel, panel_count, output, &entries, &reply.work);
    if (result == status::success && (entries > capacity || offsets[0] || offsets[range.count] != entries))
        result = status::invalid_state;
    if (result != status::success) {
        send_header(fd, &reply, result);
        return;
    }
    const size_t count = size_t(entries);
    reply.entries = entries;
    reply.body_bytes = offsets_bytes + count*entry_bytes;
    if (send_header(fd, &reply, status::success)
        && wire::send_bytes(fd, offsets, offsets_bytes)
        && wire::send_bytes(fd, indices, count*sizeof(uint32_t)))
        wire::send_bytes(fd, values, count*sizeof(uint16_t));
}

int listen_and_serve(int fd, const sockaddr_un &address, socklen_t address_bytes,
                     ConnectionHandler handle, void *context) noexcept {
    const mode_t saved_mask = umask(0177);
    const int bound = bind(fd, reinterpret_cast<const sockaddr *>(&address), address_bytes);
    umask(saved_mask);
    if (bound != 0) return 1;

    struct stat bound_path{};
    if (lstat(address.sun_path, &bound_path) != 0 || !S_ISSOCK(bound_path.st_mode)) return 1;
    int result = listen(fd, 16) != 0;
    const uid_t uid = geteuid();
    while (!result && !stop_requested) {
        pollfd ready{fd, POLLIN, 0};
        const int n = poll(&ready, 1, 100);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || (ready.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            result = 1;
            break;
        }
        if (!(ready.revents & POLLIN) || stop_requested) continue;
        const int peer = accept4(fd, nullptr, nullptr, SOCK_CLOEXEC);
        if (peer < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
            result = 1;
            break;
        }
        if (wire::same_user(peer, uid) && wire::set_timeout(peer, 5))
            handle(peer, context);
        close(peer);
    }

    struct stat current_path{};
    if (lstat(address.sun_path, &current_path) == 0 && S_ISSOCK(current_path.st_mode)
        && current_path.st_dev == bound_path.st_dev && current_path.st_ino == bound_path.st_ino)
        unlink(address.sun_path);
    return result;
}

} // namespace

int serve_connections(const char *path, ConnectionHandler handle, void *context) noexcept {
    sockaddr_un address{};
    socklen_t address_bytes = 0;
    if (!handle || !wire::socket_address(path, &address, &address_bytes)) return 1;
    int result = 1;
    struct sigaction action{}, saved_int{}, saved_term{};
    action.sa_handler = stop;
    sigemptyset(&action.sa_mask);
    stop_requested = 0;
    if (sigaction(SIGINT, &action, &saved_int) == 0) {
        if (sigaction(SIGTERM, &action, &saved_term) == 0) {
            const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
            if (fd >= 0) {
                result = listen_and_serve(fd, address, address_bytes, handle, context);
                close(fd);
            }
            sigaction(SIGTERM, &saved_term, nullptr);
        }
        sigaction(SIGINT, &saved_int, nullptr);
    }
    return result;
}

int serve_socket(const char *path, const Service &service) noexcept {
    sockaddr_un address{};
    socklen_t address_bytes = 0;
    const auto &description = service.description;
    if (!wire::socket_address(path, &address, &address_bytes) || !service.requirements || !service.read_into
        || description.features > uint64_t(UINT32_MAX) + 1 || description.catalog_bytes > wire::max_catalog_bytes
        || (description.catalog_bytes && !service.catalog)) return 1;

    const auto panel_capacity = description.features < max_request_features
        ? size_t(description.features) : size_t(max_request_features);
    auto *panel = static_cast<uint32_t *>(malloc(panel_capacity*sizeof(uint32_t)));
    auto *response = static_cast<char *>(malloc(wire::max_body_bytes));
    int result = 1;
    if ((!panel_capacity || panel) && response) {
        struct Work { const Service &service; uint32_t *panel; char *response; };
        Work work{service, panel, response};
        result = serve_connections(path, [](int fd, void *context) noexcept {
            const auto &state = *static_cast<Work *>(context);
            handle_request(fd, state.service, state.panel, state.response);
        }, &work);
    }
    free(response);
    free(panel);
    return result;
}

} // namespace cellshard::serve
