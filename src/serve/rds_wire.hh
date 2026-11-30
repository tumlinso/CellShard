#pragma once

#include <CellShard/serve/rds_client.hh>

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace cellshard::serve::rds_wire {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
inline constexpr uint64_t version = 0x31305344525343ull; // CSRDS01
inline constexpr uint64_t accepted = 0x31544b43415343ull; // CSACKT1
inline constexpr uint64_t ns_per_ms = 1000000;

struct Request {
    uint64_t protocol = version, operation = 0, dataset = 0, batch_id = 0;
    uint64_t cell_count = 0, panel_count = 0, deadline_ns = 0;
    uint64_t offset_bytes = 0, index_bytes = 0, value_bytes = 0;
};

struct Reply {
    uint64_t protocol = version, status = 0, body_bytes = 0;
    uint64_t entries = 0, cells = 0, features = 0, generation = 0, feature_axis = 0;
    uint64_t source_verified = 0;
    RdsWork work{};
};

static_assert(sizeof(Request) == 80 && sizeof(Reply) == 120 && sizeof(RdsCell) == 24);
inline constexpr size_t max_body_bytes = rds_max_reply_bytes - sizeof(accepted) - sizeof(Reply);
inline constexpr size_t entry_bytes = sizeof(uint32_t) + sizeof(double);

inline uint64_t now() noexcept {
    timespec t{};
    return clock_gettime(CLOCK_MONOTONIC, &t) == 0
        ? uint64_t(t.tv_sec)*1000000000ull + uint64_t(t.tv_nsec) : 0;
}

inline uint64_t after_ms(uint64_t time, uint32_t ms) noexcept {
    const uint64_t ns = uint64_t(ms)*ns_per_ms;
    return ns > UINT64_MAX - time ? UINT64_MAX : time + ns;
}

inline RdsStatus ready(int fd, short events, uint64_t deadline) noexcept {
    pollfd p{fd, events, 0};
    for (;;) {
        const auto time = now();
        if (time >= deadline) return RdsStatus::timeout;
        const uint64_t left = deadline - time;
        const uint64_t ms = left/ns_per_ms + bool(left%ns_per_ms);
        const int n = poll(&p, 1, ms > INT_MAX ? INT_MAX : int(ms));
        if (n > 0) return p.revents & POLLNVAL ? RdsStatus::unavailable : RdsStatus::ok;
        if (n < 0 && errno != EINTR) return RdsStatus::unavailable;
    }
}

inline RdsStatus receive(int fd, void *data, size_t bytes, bool socket,
                         uint64_t deadline, uint64_t *received = nullptr) noexcept {
    auto *p = static_cast<unsigned char *>(data);
    while (bytes) {
        if (now() >= deadline) return RdsStatus::timeout;
        const ssize_t n = socket ? recv(fd, p, bytes, MSG_DONTWAIT) : read(fd, p, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const auto active = ready(fd, POLLIN, deadline);
            if (active != RdsStatus::ok) return active;
            continue;
        }
        if (n <= 0) return RdsStatus::unavailable;
        p += n; bytes -= size_t(n);
        if (received) *received += uint64_t(n);
    }
    return RdsStatus::ok;
}

inline RdsStatus send(int fd, const void *data, size_t bytes, bool socket,
                      uint64_t deadline) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    while (bytes) {
        if (now() >= deadline) return RdsStatus::timeout;
        const ssize_t n = socket ? ::send(fd, p, bytes, MSG_DONTWAIT | MSG_NOSIGNAL)
                                 : write(fd, p, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const auto active = ready(fd, POLLOUT, deadline);
            if (active != RdsStatus::ok) return active;
            continue;
        }
        if (n <= 0) return RdsStatus::unavailable;
        p += n; bytes -= size_t(n);
    }
    return RdsStatus::ok;
}

inline size_t offset_bytes(size_t cells) noexcept { return (cells + 1)*sizeof(uint64_t); }

inline bool shape(RdsOperation op, uint64_t batch_id, size_t cells, size_t panel) noexcept {
    if (panel > rds_max_panel) return false;
    switch (op) {
    case RdsOperation::describe: return !batch_id && !cells && !panel;
    case RdsOperation::requirements:
    case RdsOperation::read: return cells && cells <= rds_max_cells;
    case RdsOperation::announce: return batch_id && cells && cells <= rds_max_pack_cells;
    case RdsOperation::cancel: return batch_id && !cells && !panel;
    }
    return false;
}

inline bool csr_valid(streaming::SparseBuffers b, size_t cells, size_t entries,
                      uint64_t features) noexcept {
    const auto *offsets = static_cast<const uint64_t *>(b.offsets);
    const auto *indices = static_cast<const uint32_t *>(b.indices);
    if (!offsets || offsets[0] || offsets[cells] != entries) return false;
    for (size_t i = 0; i < cells; ++i) {
        const uint64_t split = offsets[i], end = offsets[i + 1];
        if (split > end || end > entries) return false;
        for (uint64_t j = split; j < end; ++j)
            if (indices[j] >= features || (j > split && indices[j] <= indices[j - 1]))
                return false;
    }
    return true;
}

} // namespace cellshard::serve::rds_wire
