#include "rds_wire.hh"
#include "protocol.hh"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

namespace cellshard::serve {
namespace {

using streaming::SparseBuffers;
using rds_wire::Reply;
using rds_wire::Request;

struct Fd {
    int fd = -1;
    ~Fd() noexcept { if (fd >= 0) close(fd); }
};

struct Attempt {
    RdsReply reply;
    bool transport = false;
};

Attempt transport_error(RdsStatus status, uint64_t received = 0) noexcept {
    Attempt result{{status}, true};
    result.reply.work.response_bytes = received;
    return result;
}

bool overlaps(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (!a_bytes || !b_bytes) return false;
    const auto p = reinterpret_cast<uintptr_t>(a), q = reinterpret_cast<uintptr_t>(b);
    return p < q ? q - p < a_bytes : p - q < b_bytes;
}

RdsStatus check_buffers(SparseBuffers b, size_t cells) noexcept {
    if (b.offset_bytes < rds_wire::offset_bytes(cells)) return RdsStatus::capacity;
    if (!b.offsets || (b.index_bytes && !b.indices) || (b.value_bytes && !b.values)
        || reinterpret_cast<uintptr_t>(b.offsets)%alignof(uint64_t)
        || reinterpret_cast<uintptr_t>(b.indices)%alignof(uint32_t)
        || reinterpret_cast<uintptr_t>(b.values)%alignof(double)
        || overlaps(b.offsets, b.offset_bytes, b.indices, b.index_bytes)
        || overlaps(b.offsets, b.offset_bytes, b.values, b.value_bytes)
        || overlaps(b.values, b.value_bytes, b.indices, b.index_bytes))
        return RdsStatus::invalid_argument;
    return RdsStatus::ok;
}

RdsStatus connect_local(const char *path, uint64_t deadline, Fd &out) noexcept {
    if (!path) return RdsStatus::unavailable;
    sockaddr_un address{};
    socklen_t length = 0;
    if (!wire::socket_address(path, &address, &length)) return RdsStatus::invalid_argument;
    out.fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (out.fd < 0) return RdsStatus::unavailable;
    if (connect(out.fd, reinterpret_cast<const sockaddr *>(&address), length) != 0) {
        if (errno != EINPROGRESS && errno != EINTR) return RdsStatus::unavailable;
        const auto status = rds_wire::ready(out.fd, POLLOUT, deadline);
        if (status != RdsStatus::ok) return status;
        int error = 0;
        socklen_t bytes = sizeof(error);
        if (getsockopt(out.fd, SOL_SOCKET, SO_ERROR, &error, &bytes) != 0 || error)
            return RdsStatus::unavailable;
    }
    return wire::same_user(out.fd, geteuid()) ? RdsStatus::ok : RdsStatus::protocol_error;
}

Attempt exchange(int fd, const RdsRequest &request, SparseBuffers buffers,
                 uint64_t setup_deadline, uint64_t deadline) noexcept {
    Request sent{};
    sent.operation = uint64_t(request.operation);
    sent.dataset = request.dataset;
    sent.batch_id = request.batch_id;
    sent.cell_count = request.cell_count;
    sent.panel_count = request.panel_count;
    sent.deadline_ns = deadline;
    if (request.operation == RdsOperation::read) {
        sent.offset_bytes = buffers.offset_bytes;
        sent.index_bytes = buffers.index_bytes;
        sent.value_bytes = buffers.value_bytes;
    }

    auto status = rds_wire::send(fd, &sent, sizeof(sent), true, setup_deadline);
    if (status == RdsStatus::ok)
        status = rds_wire::send(fd, request.cells, request.cell_count*sizeof(RdsCell), true, setup_deadline);
    if (status == RdsStatus::ok)
        status = rds_wire::send(fd, request.panel, request.panel_count*sizeof(uint32_t), true, setup_deadline);
    if (status != RdsStatus::ok) return transport_error(status);

    uint64_t ack = 0;
    uint64_t received = 0;
    status = rds_wire::receive(fd, &ack, sizeof(ack), true, setup_deadline, &received);
    if (status != RdsStatus::ok) return transport_error(status, received);
    if (ack != rds_wire::accepted) return {{RdsStatus::protocol_error}};
    Reply reply{};
    status = rds_wire::receive(fd, &reply, sizeof(reply), true, deadline, &received);
    if (status != RdsStatus::ok) return transport_error(status, received);
    if (reply.protocol != rds_wire::version || reply.status > uint64_t(RdsStatus::protocol_error)
        || reply.body_bytes > rds_wire::max_body_bytes || reply.source_verified > 1
        || reply.work.response_bytes != sizeof(ack) + sizeof(Reply) + reply.body_bytes)
        return {{RdsStatus::protocol_error}};

    RdsReply result{RdsStatus(reply.status), reply.entries, reply.cells, reply.features,
                    reply.generation, reply.feature_axis, bool(reply.source_verified),
                    false, reply.work};
    if (result.status != RdsStatus::ok || request.operation != RdsOperation::read)
        return reply.body_bytes ? Attempt{{RdsStatus::protocol_error}} : Attempt{result};

    const size_t offsets = rds_wire::offset_bytes(request.cell_count);
    const uint64_t features = request.panel_count ? request.panel_count : reply.features;
    if (reply.cells != request.cell_count || features > uint64_t(UINT32_MAX) + 1
        || reply.entries > (rds_wire::max_body_bytes - offsets)/rds_wire::entry_bytes
        || reply.body_bytes != offsets + reply.entries*rds_wire::entry_bytes
        || reply.entries > buffers.index_bytes/sizeof(uint32_t)
        || reply.entries > buffers.value_bytes/sizeof(double))
        return {{RdsStatus::protocol_error}};
    const auto entries = size_t(reply.entries);
    status = rds_wire::receive(fd, buffers.offsets, offsets, true, deadline, &received);
    if (status == RdsStatus::ok)
        status = rds_wire::receive(fd, buffers.indices, entries*sizeof(uint32_t), true, deadline, &received);
    if (status == RdsStatus::ok)
        status = rds_wire::receive(fd, buffers.values, entries*sizeof(double), true, deadline, &received);
    if (status != RdsStatus::ok) {
        result.status = status;
        result.work.response_bytes = received;
        return {result, true};
    }
    if (!rds_wire::csr_valid(buffers, request.cell_count, entries, features))
        return {{RdsStatus::protocol_error}};
    return {result};
}

bool above_stdio(Fd &d) noexcept {
    if (d.fd >= 3) return true;
    const int replacement = fcntl(d.fd, F_DUPFD_CLOEXEC, 3);
    if (replacement < 0) return false;
    close(d.fd);
    d.fd = replacement;
    return true;
}

RdsReply subprocess(const RdsClientOptions &options, const RdsRequest &request,
                    SparseBuffers buffers, uint64_t deadline) noexcept {
    int endpoints[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, endpoints) != 0)
        return {RdsStatus::unavailable};
    Fd client{endpoints[0]}, child{endpoints[1]};
    if (!above_stdio(client) || !above_stdio(child)) return {RdsStatus::unavailable};

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return {RdsStatus::unavailable};
    bool prepared = posix_spawn_file_actions_adddup2(&actions, child.fd, STDIN_FILENO) == 0
        && posix_spawn_file_actions_adddup2(&actions, child.fd, STDOUT_FILENO) == 0;
#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
    if (prepared) prepared = posix_spawn_file_actions_addclosefrom_np(&actions, 3) == 0;
#endif
#endif
    const char *arguments[]{options.executable, "read-rds", "--manifest", options.manifest,
                            "--cache-dir", options.cache_dir, nullptr};
    pid_t pid = -1;
    const auto spawned = prepared ? posix_spawn(&pid, options.executable, &actions, nullptr,
                                                const_cast<char *const *>(arguments), environ) : EINVAL;
    posix_spawn_file_actions_destroy(&actions);
    if (spawned != 0) return {RdsStatus::unavailable};
    close(child.fd);
    child.fd = -1;
    auto attempt = exchange(client.fd, request, buffers, deadline, deadline);
    close(client.fd);
    client.fd = -1;

    // Allow the helper to release its reader normally while time remains.
    pid_t reaped;
    do {
        reaped = waitpid(pid, nullptr, WNOHANG);
        if (reaped != 0 || attempt.transport || rds_wire::now() >= deadline) break;
        const timespec pause{0, 250000};
        nanosleep(&pause, nullptr);
    } while (true);
    while (reaped < 0 && errno == EINTR) reaped = waitpid(pid, nullptr, WNOHANG);
    if (!reaped) {
        kill(pid, SIGKILL);
        do { reaped = waitpid(pid, nullptr, 0); } while (reaped < 0 && errno == EINTR);
    }
    attempt.reply.via_subprocess = true;
    return attempt.reply;
}

void add_work(RdsWork &out, const RdsWork &prior) noexcept {
    auto sum = [](uint64_t a, uint64_t b) noexcept {
        return b > UINT64_MAX - a ? UINT64_MAX : a + b;
    };
    out.source_bytes = sum(out.source_bytes, prior.source_bytes);
    out.decoded_bytes = sum(out.decoded_bytes, prior.decoded_bytes);
    out.extent_bytes = sum(out.extent_bytes, prior.extent_bytes);
    out.appended_bytes = sum(out.appended_bytes, prior.appended_bytes);
    out.response_bytes = sum(out.response_bytes, prior.response_bytes);
    out.unused_bytes = sum(out.unused_bytes, prior.unused_bytes);
}

cellerator::memory::status fetch_status(RdsStatus status) noexcept {
    using memory_status = cellerator::memory::status;
    switch (status) {
    case RdsStatus::ok: return memory_status::success;
    case RdsStatus::invalid_argument: return memory_status::invalid_argument;
    case RdsStatus::capacity: return memory_status::capacity_exceeded;
    case RdsStatus::stale_source: return memory_status::generation_clear_required;
    default: return memory_status::invalid_state;
    }
}

} // namespace

RdsReply RdsClient::request(const RdsRequest &request, SparseBuffers buffers) const noexcept {
    if (!rds_wire::shape(request.operation, request.batch_id, request.cell_count, request.panel_count)
        || (request.cell_count && !request.cells) || (request.panel_count && !request.panel))
        return {RdsStatus::invalid_argument};
    if (request.operation == RdsOperation::read) {
        const auto status = check_buffers(buffers, request.cell_count);
        if (status != RdsStatus::ok) return {status};
    }
    const auto time = rds_wire::now();
    const auto deadline = request.deadline_ns ? request.deadline_ns
                                              : rds_wire::after_ms(time, options_.timeout_ms);
    if (deadline <= time) return {RdsStatus::timeout};
    const bool fallback = options_.executable && options_.executable[0] == '/'
        && options_.manifest && options_.cache_dir
        && request.operation != RdsOperation::announce && request.operation != RdsOperation::cancel;
    const auto left = deadline - time;
    const auto reserve = fallback ? uint64_t(options_.fallback_reserve_ms)*rds_wire::ns_per_ms : 0;
    const auto daemon_deadline = deadline - (reserve < left/4 ? reserve : left/4);
    const auto budget = options_.daemon_timeout_ms
        ? rds_wire::after_ms(time, options_.daemon_timeout_ms) : daemon_deadline;
    const auto setup_deadline = budget < daemon_deadline ? budget : daemon_deadline;
    Attempt attempt{};
    {
        Fd service;
        const auto status = connect_local(options_.socket_path, setup_deadline, service);
        attempt = status == RdsStatus::ok ? exchange(service.fd, request, buffers, setup_deadline, daemon_deadline)
            : status == RdsStatus::unavailable || status == RdsStatus::timeout ? transport_error(status)
            : Attempt{{status}};
    }
    if (!attempt.transport || !fallback || rds_wire::now() >= deadline)
        return attempt.reply;
    auto reply = subprocess(options_, request, buffers, deadline);
    add_work(reply.work, attempt.reply.work);
    return reply;
}

RdsReply RdsRangeReader::open(const RdsClient &client, uint64_t dataset,
                              const uint32_t *panel, size_t panel_count,
                              uint64_t feature_axis) noexcept {
    if (panel_count > rds_max_panel || (panel_count && !panel)) return {RdsStatus::invalid_argument};
    auto described = client.request({RdsOperation::describe, dataset});
    if (described.status != RdsStatus::ok) return described;
    if (!described.generation || !described.features || described.features > uint64_t(UINT32_MAX) + 1
        || panel_count > described.features) return {RdsStatus::invalid_argument};
    for (size_t i = 0; i < panel_count; ++i)
        if (panel[i] >= described.features) return {RdsStatus::invalid_argument};
    uint64_t axis = feature_axis ? feature_axis : described.feature_axis;
    if (!feature_axis && axis && panel_count)
        for (size_t i = 0; i < panel_count; ++i) axis = (axis ^ (uint64_t(panel[i]) + 1))*1099511628211ull;
    client_ = &client;
    panel_ = panel;
    panel_count_ = panel_count;
    dataset_ = dataset;
    axis_ = axis;
    description_ = described;
    return described;
}

RdsReply RdsRangeReader::run(RdsOperation op, streaming::CellRange range,
                             SparseBuffers buffers) const noexcept {
    if (!client_ || range.first > description_.cells || range.count > description_.cells - range.first)
        return {RdsStatus::invalid_argument};
    if (range.count > rds_max_cells) return {RdsStatus::capacity};
    if (!range.count) {
        if (op == RdsOperation::read) {
            const auto status = check_buffers(buffers, 0);
            if (status != RdsStatus::ok) return {status};
            *static_cast<uint64_t *>(buffers.offsets) = 0;
        }
        return {RdsStatus::ok};
    }
    RdsCell cells[rds_max_cells];
    for (size_t i = 0; i < range.count; ++i)
        cells[i] = {dataset_, range.first + i, description_.generation};
    return client_->request({op, 0, 0, cells, size_t(range.count), panel_, panel_count_}, buffers);
}

RdsReply RdsRangeReader::requirements(streaming::CellRange range) const noexcept {
    return run(RdsOperation::requirements, range, {});
}

RdsReply RdsRangeReader::read_into(streaming::CellRange range, SparseBuffers buffers) const noexcept {
    return run(RdsOperation::read, range, buffers);
}

streaming::FetchSource RdsRangeReader::source() noexcept {
    if (!client_) return {};
    using streaming::ScalarType;
    const streaming::SourceInfo info{description_.cells,
        panel_count_ ? panel_count_ : description_.features, axis_,
        ScalarType::f64, ScalarType::u32, ScalarType::u64};
    return {this, info,
        [](void *context, streaming::CellRange range, uint64_t *entries) noexcept {
            if (!entries) return cellerator::memory::status::invalid_argument;
            const auto reply = static_cast<RdsRangeReader *>(context)->requirements(range);
            if (reply.status == RdsStatus::ok) *entries = reply.entries;
            return fetch_status(reply.status);
        },
        [](void *context, streaming::CellRange range, SparseBuffers b,
           streaming::ReadStats *stats) noexcept {
            const auto reply = static_cast<RdsRangeReader *>(context)->read_into(range, b);
            if (stats) {
                stats->compressed_bytes = reply.work.source_bytes;
                stats->decoded_bytes = reply.work.decoded_bytes;
            }
            return fetch_status(reply.status);
        }, nullptr};
}

} // namespace cellshard::serve
