#pragma once

#include <CellShard/serve/client.hh>

#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>

namespace cellshard::serve::wire {

// Version 1 uses little-endian 64-bit words for fixed headers. One request
// and one reply per connection. The request header precedes panel ordinals.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
inline constexpr uint64_t version = 0x3130455652455343ull; // CSERVE01

enum class Operation : uint64_t { describe = 1, requirements = 2, read_into = 3 };

struct Request {
    uint64_t protocol = version;
    Operation operation{};
    uint64_t source_generation = 0, first = 0, count = 0, panel_count = 0;
    uint64_t offset_bytes = 0, index_bytes = 0, value_bytes = 0, catalog_capacity = 0;
};

struct Reply {
    uint64_t protocol = version;
    uint64_t status = 0, body_bytes = 0, entries = 0;
    WorkStats work{};
};

static_assert(sizeof(Request) == 80 && sizeof(Reply) == 64 && sizeof(Description) == 32);
inline constexpr uint64_t max_body_bytes = max_response_bytes - sizeof(Reply);
inline constexpr uint64_t max_catalog_bytes = max_body_bytes - sizeof(Description);

inline bool socket_address(const char *path, sockaddr_un *address, socklen_t *bytes) noexcept {
    if (!path) return false;
    size_t n = 0;
    while (n < sizeof(address->sun_path) && path[n]) ++n;
    if (!n || n == sizeof(address->sun_path)) return false;
    address->sun_family = AF_UNIX;
    __builtin_memcpy(address->sun_path, path, n + 1);
    *bytes = socklen_t(offsetof(sockaddr_un, sun_path) + n + 1);
    return true;
}

inline bool set_timeout(int fd, long seconds) noexcept {
    const timeval timeout{seconds, 0};
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0
        && setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0;
}

inline bool same_user(int fd, uid_t uid) noexcept {
    ucred credentials{};
    socklen_t n = sizeof(credentials);
    return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &n) == 0
        && n == sizeof(credentials) && credentials.uid == uid;
}

inline bool send_bytes(int fd, const void *data, size_t bytes) noexcept {
    auto *p = static_cast<const char *>(data);
    while (bytes) {
        const ssize_t n = send(fd, p, bytes, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n);
    }
    return true;
}

inline bool receive_bytes(int fd, void *data, size_t bytes) noexcept {
    auto *p = static_cast<char *>(data);
    while (bytes) {
        const ssize_t n = recv(fd, p, bytes, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n);
    }
    return true;
}

} // namespace cellshard::serve::wire
