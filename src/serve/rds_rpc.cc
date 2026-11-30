#include "rds_rpc.hh"
#include "rds_engine.hh"
#include "rds_wire.hh"
#include "protocol.hh"

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/stat.h>

namespace cellshard::serve {
namespace {

using rds_wire::Reply;
using rds_wire::Request;

struct Buffers {
    RdsCell cells[rds_max_cells];
    uint32_t panel[rds_max_panel];
    alignas(double) unsigned char output[rds_wire::max_body_bytes];
};

volatile sig_atomic_t rds_stop_requested = 0;

void stop_rds(int) noexcept { rds_stop_requested = 1; }

bool send_reply(int fd, bool socket, const RdsReply &result, uint64_t deadline,
                 size_t offset_bytes = 0, size_t index_bytes = 0, size_t value_bytes = 0,
                 streaming::SparseBuffers output = {}) noexcept {
    Reply reply{};
    reply.status = uint64_t(result.status);
    reply.entries = result.entries;
    reply.cells = result.cells;
    reply.features = result.features;
    reply.generation = result.generation;
    reply.feature_axis = result.feature_axis;
    reply.source_verified = result.source_verified;
    reply.body_bytes = offset_bytes + index_bytes + value_bytes;
    reply.work = result.work;
    reply.work.response_bytes = sizeof(rds_wire::accepted) + sizeof(Reply) + reply.body_bytes;
    return rds_wire::send(fd, &reply, sizeof(reply), socket, deadline) == RdsStatus::ok
        && rds_wire::send(fd, output.offsets, offset_bytes, socket, deadline) == RdsStatus::ok
        && rds_wire::send(fd, output.indices, index_bytes, socket, deadline) == RdsStatus::ok
        && rds_wire::send(fd, output.values, value_bytes, socket, deadline) == RdsStatus::ok;
}

bool handle_rds_request(int in, int out, bool socket, RdsEngine &engine,
                        Buffers &buffers) noexcept {
    const auto header_deadline = rds_wire::after_ms(rds_wire::now(), 5000);
    Request request{};
    if (rds_wire::receive(in, &request, sizeof(request), socket, header_deadline) != RdsStatus::ok)
        return false;
    if (request.protocol != rds_wire::version) return false;
    const auto op = RdsOperation(request.operation);
    if (request.operation > uint64_t(RdsOperation::cancel)
        || !rds_wire::shape(op, request.batch_id, size_t(request.cell_count), size_t(request.panel_count))
        || (op != RdsOperation::read && (request.offset_bytes || request.index_bytes || request.value_bytes)))
        return rds_wire::send(out, &rds_wire::accepted, sizeof(rds_wire::accepted), socket, header_deadline)
                == RdsStatus::ok
            && send_reply(out, socket, {RdsStatus::invalid_argument}, header_deadline);
    const auto deadline = request.deadline_ns
        ? request.deadline_ns : rds_wire::after_ms(rds_wire::now(), 30000);
    const auto input_deadline = deadline < header_deadline ? deadline : header_deadline;
    const auto cells = size_t(request.cell_count), panel = size_t(request.panel_count);
    if (rds_wire::receive(in, buffers.cells, cells*sizeof(RdsCell), socket, input_deadline) != RdsStatus::ok
        || rds_wire::receive(in, buffers.panel, panel*sizeof(uint32_t), socket, input_deadline) != RdsStatus::ok)
        return false;
    if (rds_wire::send(out, &rds_wire::accepted, sizeof(rds_wire::accepted), socket, input_deadline)
        != RdsStatus::ok) return false;
    const RdsRequest issued{op, request.dataset, request.batch_id, buffers.cells, cells,
                            buffers.panel, panel, deadline};

    const auto offset_bytes = rds_wire::offset_bytes(cells);
    const auto capacity = (rds_wire::max_body_bytes - offset_bytes)/rds_wire::entry_bytes;
    if (op != RdsOperation::read) {
        auto reply = engine.process(issued, {});
        if (op == RdsOperation::requirements && reply.status == RdsStatus::ok
            && reply.entries > capacity) reply.status = RdsStatus::capacity;
        return send_reply(out, socket, reply, deadline);
    }
    if (request.offset_bytes < offset_bytes)
        return send_reply(out, socket, {RdsStatus::capacity}, deadline);
    auto limit = capacity;
    if (request.index_bytes/sizeof(uint32_t) < limit) limit = size_t(request.index_bytes/sizeof(uint32_t));
    if (request.value_bytes/sizeof(double) < limit) limit = size_t(request.value_bytes/sizeof(double));
    const auto value_capacity = limit*sizeof(double), index_capacity = limit*sizeof(uint32_t);
    auto *offsets = buffers.output;
    auto *values = buffers.output + offset_bytes;
    auto *indices = values + value_capacity;
    const streaming::SparseBuffers output{values, indices, offsets, value_capacity, index_capacity, offset_bytes};
    auto reply = engine.process(issued, output);
    if (reply.status != RdsStatus::ok) return send_reply(out, socket, reply, deadline);
    if (reply.entries > limit
        || !rds_wire::csr_valid(output, cells, size_t(reply.entries), panel ? panel : reply.features))
        return send_reply(out, socket, {RdsStatus::invalid_data}, deadline);
    reply.cells = cells;
    return send_reply(out, socket, reply, deadline, offset_bytes,
                      size_t(reply.entries)*sizeof(uint32_t), size_t(reply.entries)*sizeof(double), output);
}

int listen_rds(int fd, const sockaddr_un &address, socklen_t length,
                RdsEngine &engine, Buffers &buffers) noexcept {
    const auto mask = umask(0177);
    const int bound = bind(fd, reinterpret_cast<const sockaddr *>(&address), length);
    umask(mask);
    if (bound != 0) return 1;
    struct stat initial{};
    if (lstat(address.sun_path, &initial) != 0 || !S_ISSOCK(initial.st_mode)) return 1;

    int result = listen(fd, 16) != 0;
    const uid_t uid = geteuid();
    while (!result && !rds_stop_requested) {
        pollfd pending{fd, POLLIN, 0};
        const int n = poll(&pending, 1, 100);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || (pending.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            result = 1;
            break;
        }
        if (!(pending.revents & POLLIN) || rds_stop_requested) continue;
        const int peer = accept4(fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
        if (peer < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
            result = 1;
            break;
        }
        if (wire::same_user(peer, uid)) handle_rds_request(peer, peer, true, engine, buffers);
        close(peer);
    }
    struct stat current{};
    if (lstat(address.sun_path, &current) == 0 && S_ISSOCK(current.st_mode)
        && current.st_dev == initial.st_dev && current.st_ino == initial.st_ino)
        unlink(address.sun_path);
    return result;
}

bool nonblocking(int fd) noexcept {
    const int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

} // namespace

int run_rds_daemon(const char *socket_path, RdsEngine &engine) noexcept {
    sockaddr_un address{};
    socklen_t length = 0;
    if (!wire::socket_address(socket_path, &address, &length)) return 1;
    auto *buffers = static_cast<Buffers *>(malloc(sizeof(Buffers)));
    if (!buffers) return 1;

    struct sigaction action{}, saved_int{}, saved_term{};
    action.sa_handler = stop_rds;
    sigemptyset(&action.sa_mask);
    rds_stop_requested = 0;
    int result = 1;
    if (sigaction(SIGINT, &action, &saved_int) == 0) {
        if (sigaction(SIGTERM, &action, &saved_term) == 0) {
            const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
            if (fd >= 0) {
                result = listen_rds(fd, address, length, engine, *buffers);
                close(fd);
            }
            sigaction(SIGTERM, &saved_term, nullptr);
        }
        sigaction(SIGINT, &saved_int, nullptr);
    }
    free(buffers);
    return result;
}

int run_rds_subprocess(RdsEngine &engine) noexcept {
    if (!nonblocking(STDIN_FILENO) || !nonblocking(STDOUT_FILENO)) return 1;
    auto *buffers = static_cast<Buffers *>(malloc(sizeof(Buffers)));
    if (!buffers) return 1;
    const bool sent = handle_rds_request(STDIN_FILENO, STDOUT_FILENO, false, engine, *buffers);
    free(buffers);
    return sent ? 0 : 1;
}

} // namespace cellshard::serve
