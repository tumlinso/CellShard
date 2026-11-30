#include "extent_store.hh"
#include "archive_source.hh"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellshard::serve {
namespace {

constexpr uint64_t magic16 = 0x3230445241485343ull; // CSHARD02
constexpr uint64_t magic64 = 0x3330445241485343ull; // CSHARD03
constexpr uint32_t endian_tag = 0x01020304;
constexpr uint64_t slot_bytes = 4096, catalog_offset = 2*slot_bytes;
constexpr uint64_t max_catalog_bytes = 8u << 20;

bool valid_encoding(ExtentEncoding encoding) noexcept {
    return encoding == ExtentEncoding::binary16 || encoding == ExtentEncoding::binary64;
}

uint64_t magic(ExtentEncoding encoding) noexcept {
    return encoding == ExtentEncoding::binary64 ? magic64 : magic16;
}

struct Commit {
    uint64_t magic, sequence, source[8], catalog_bytes, directory_offset;
    uint32_t directory_count, catalog_crc, directory_crc, endian, reserved, checksum;
};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
static_assert(sizeof(size_t) == 8 && sizeof(off_t) == 8);
static_assert(sizeof(Commit) == 120 && offsetof(Commit, checksum) == 116);
static_assert(sizeof(ExtentRef) == 32 && sizeof(ExtentPosting) == 20);

struct CrcTable {
    uint32_t values[256]{};
    constexpr CrcTable() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t x = i;
            for (int b = 0; b < 8; ++b)
                x = (x >> 1) ^ (0x82f63b78u & (0u - (x & 1u)));
            values[i] = x;
        }
    }
};
constexpr CrcTable crc_table;

uint32_t update_crc(uint32_t crc, const void *data, size_t bytes) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i)
        crc = (crc >> 8) ^ crc_table.values[(crc ^ p[i]) & 255u];
    return crc;
}

uint32_t checksum(const void *data, size_t bytes) noexcept {
    return ~update_crc(~0u, data, bytes);
}

constexpr uint64_t align_tile(uint64_t offset) noexcept { return (offset + 63u) & ~uint64_t(63u); }

bool contains(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= limit - offset;
}

bool read_at(int fd, uint64_t offset, void *data, size_t bytes, uint64_t *moved = nullptr) noexcept {
    auto *p = static_cast<unsigned char *>(data);
    while (bytes) {
        const ssize_t n = pread(fd, p, bytes, off_t(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n); offset += uint64_t(n);
        if (moved) *moved += uint64_t(n);
    }
    return true;
}

bool write_at(int fd, uint64_t offset, const void *data, size_t bytes,
              uint64_t *moved = nullptr) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    while (bytes) {
        const ssize_t n = pwrite(fd, p, bytes, off_t(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n); offset += uint64_t(n);
        if (moved) *moved += uint64_t(n);
    }
    return true;
}

bool sync_file(int fd) noexcept {
    int result;
    do result = fdatasync(fd); while (result < 0 && errno == EINTR);
    return result == 0;
}

bool sync_parent(const char *path) noexcept {
    char parent[PATH_MAX];
    size_t slash = 0;
    for (size_t i = 0; path[i]; ++i)
        if (path[i] == '/') slash = i + 1;
    if (!slash) {
        parent[0] = '.';
        slash = 1;
    } else {
        __builtin_memcpy(parent, path, slash);
    }
    parent[slash] = '\0';
    const int fd = open(parent, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (fd < 0) return false;
    int result;
    do result = fsync(fd); while (result < 0 && errno == EINTR);
    close(fd);
    return result == 0;
}

void source_words(const SourceStamp &stamp, uint64_t (&words)[8]) noexcept {
    words[0] = stamp.device; words[1] = stamp.inode; words[2] = stamp.bytes;
    words[3] = stamp.mtime_sec; words[4] = stamp.mtime_nsec;
    words[5] = stamp.ctime_sec; words[6] = stamp.ctime_nsec; words[7] = stamp.generation;
}

Commit make_commit(ExtentEncoding encoding, uint64_t sequence, const uint64_t (&source)[8], size_t catalog_bytes,
                   uint32_t catalog_crc, uint64_t directory_offset, const ExtentRef *directory,
                   uint32_t count) noexcept {
    Commit slot{};
    slot.magic = magic(encoding);
    slot.sequence = sequence;
    __builtin_memcpy(slot.source, source, sizeof(slot.source));
    slot.catalog_bytes = catalog_bytes;
    slot.directory_offset = directory_offset;
    slot.directory_count = count;
    slot.catalog_crc = catalog_crc;
    slot.directory_crc = checksum(directory, size_t(count)*sizeof(ExtentRef));
    slot.endian = endian_tag;
    slot.checksum = checksum(&slot, offsetof(Commit, checksum));
    return slot;
}

bool valid_commit(const Commit &commit, uint64_t file_bytes, ExtentEncoding encoding) noexcept {
    return commit.magic == magic(encoding) && commit.sequence && commit.endian == endian_tag
        && !commit.reserved && commit.checksum == checksum(&commit, offsetof(Commit, checksum))
        && commit.catalog_bytes <= max_catalog_bytes
        && commit.directory_offset >= align_tile(catalog_offset + commit.catalog_bytes)
        && !(commit.directory_offset & 63u)
        && contains(commit.directory_offset, uint64_t(commit.directory_count)*sizeof(ExtentRef), file_bytes);
}

uint64_t tile_bytes(const ExtentRef &ref, ExtentEncoding encoding) noexcept {
    return uint64_t(ref.feature_count)*sizeof(ExtentPosting)
        + uint64_t(ref.entry_count)*(sizeof(uint16_t) + size_t(encoding));
}

bool valid_shape(const ExtentRef &ref) noexcept {
    return ref.row_count && ref.row_count <= tile_rows && ref.first_row <= UINT64_MAX - ref.row_count
        && ref.feature_count <= ref.entry_count
        && ref.entry_count <= uint64_t(ref.feature_count)*ref.row_count;
}

bool valid_ref(const ExtentRef &ref, uint64_t begin, uint64_t end, ExtentEncoding encoding) noexcept {
    return valid_shape(ref) && !(ref.file_offset & 63u) && ref.file_offset >= begin
        && contains(ref.file_offset, tile_bytes(ref, encoding), end);
}

uint32_t lower(const ExtentRef *directory, uint32_t count, uint64_t first_row) noexcept {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo)/2;
        if (directory[mid].first_row < first_row) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

bool ordered_rows(const uint16_t *rows, uint32_t count, uint32_t height) noexcept {
    for (uint32_t i = 0; i < count; ++i)
        if (rows[i] >= height || (i && rows[i] <= rows[i - 1])) return false;
    return true;
}

bool valid_posting(const ExtentRef &ref, const ExtentPosting &p) noexcept {
    return p.count && p.count <= ref.row_count
        && p.begin <= ref.entry_count && p.count <= ref.entry_count - p.begin;
}

} // namespace

ExtentStore::~ExtentStore() { close(); }

ExtentStatus ExtentStore::provision(uint64_t quota, uint32_t max_tiles) noexcept {
    if (!max_tiles || quota > INT64_MAX) return ExtentStatus::invalid;
    if (uint64_t(max_tiles) > SIZE_MAX/sizeof(ExtentRef)) return ExtentStatus::capacity;
    directory_ = static_cast<ExtentRef *>(malloc(size_t(max_tiles)*sizeof(ExtentRef)));
    pending_ = static_cast<ExtentRef *>(malloc(size_t(max_tiles)*sizeof(ExtentRef)));
    if (!directory_ || !pending_) return ExtentStatus::capacity;
    quota_ = quota; max_tiles_ = max_tiles;
    return ExtentStatus::ok;
}

ExtentStatus ExtentStore::open(const char *path, const SourceStamp &source,
                               uint64_t quota, uint32_t max_tiles, ExtentEncoding encoding) noexcept {
    if (fd_ >= 0 || !path || !*path || !valid_encoding(encoding)) return ExtentStatus::invalid;
    fd_ = ::open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd_ < 0) return errno == ENOENT ? ExtentStatus::not_found : ExtentStatus::io;
    auto fail = [this](ExtentStatus status) noexcept {
        close();
        return status;
    };
    if (flock(fd_, LOCK_EX | LOCK_NB) < 0)
        return fail(errno == EWOULDBLOCK ? ExtentStatus::busy : ExtentStatus::io);
    struct stat file{};
    if (fstat(fd_, &file) < 0) return fail(ExtentStatus::io);
    if (!S_ISREG(file.st_mode) || file.st_size < 0) return fail(ExtentStatus::invalid);
    const uint64_t file_bytes = uint64_t(file.st_size);
    Commit slots[2]{};
    bool valid[2]{};
    for (unsigned i = 0; i < 2; ++i)
        valid[i] = contains(i*slot_bytes, sizeof(Commit), file_bytes)
            && read_at(fd_, i*slot_bytes, &slots[i], sizeof(Commit))
            && valid_commit(slots[i], file_bytes, encoding) && ((slots[i].sequence - 1) & 1u) == i;
    if (!valid[0] && !valid[1]) return fail(ExtentStatus::invalid);

    source_words(source, source_);
    ExtentStatus status = provision(quota, max_tiles);
    if (status != ExtentStatus::ok) return fail(status);
    const unsigned newest = valid[1] && (!valid[0] || slots[1].sequence > slots[0].sequence);
    status = ExtentStatus::invalid;
    for (unsigned k = 0; k < 2; ++k) {
        const unsigned i = newest ^ k;
        if (!valid[i]) continue;
        const auto &slot = slots[i];
        if (__builtin_memcmp(source_, slot.source, sizeof(source_))) return fail(ExtentStatus::stale);
        if (slot.directory_count > max_tiles_) return fail(ExtentStatus::capacity);
        const size_t metadata_bytes = size_t(slot.catalog_bytes);
        const size_t directory_bytes = size_t(slot.directory_count)*sizeof(ExtentRef);
        void *metadata = metadata_bytes ? malloc(metadata_bytes) : nullptr;
        if (metadata_bytes && !metadata) return fail(ExtentStatus::capacity);
        if (!read_at(fd_, catalog_offset, metadata, metadata_bytes)
            || !read_at(fd_, slot.directory_offset, directory_, directory_bytes)) {
            free(metadata);
            status = ExtentStatus::io;
            continue;
        }
        bool matches = checksum(metadata, metadata_bytes) == slot.catalog_crc
            && checksum(directory_, directory_bytes) == slot.directory_crc;
        for (uint32_t j = 0; matches && j < slot.directory_count; ++j) {
            const auto &ref = directory_[j];
            matches = valid_ref(ref, align_tile(catalog_offset + slot.catalog_bytes), slot.directory_offset, encoding)
                && (!j || directory_[j - 1].first_row + directory_[j - 1].row_count <= ref.first_row);
        }
        if (!matches) {
            free(metadata);
            continue;
        }
        catalog_ = metadata; catalog_bytes_ = metadata_bytes; catalog_crc_ = slot.catalog_crc;
        count_ = slot.directory_count; sequence_ = slot.sequence;
        directory_offset_ = slot.directory_offset; committed_end_ = directory_offset_ + directory_bytes;
        encoding_ = encoding;
        return ExtentStatus::ok;
    }
    return fail(status);
}

ExtentStatus ExtentStore::create(const char *path, const SourceStamp &source,
                                 uint64_t quota, uint32_t max_tiles, const void *catalog,
                                 size_t catalog_bytes, ExtentEncoding encoding) noexcept {
    if (fd_ >= 0 || !path || !*path || (catalog_bytes && !catalog) || !valid_encoding(encoding))
        return ExtentStatus::invalid;
    if (catalog_bytes > max_catalog_bytes) return ExtentStatus::capacity;
    char temporary[PATH_MAX];
    constexpr char suffix[] = ".tmp.XXXXXX";
    const size_t n = __builtin_strlen(path);
    if (n > sizeof(temporary) - sizeof(suffix)) return ExtentStatus::invalid;
    __builtin_memcpy(temporary, path, n);
    __builtin_memcpy(temporary + n, suffix, sizeof(suffix));

    const uint64_t end = align_tile(catalog_offset + catalog_bytes);
    if (end > quota) return ExtentStatus::capacity;
    ExtentStatus status = provision(quota, max_tiles);
    if (status != ExtentStatus::ok) {
        close();
        return status;
    }
    catalog_ = catalog_bytes ? malloc(catalog_bytes) : nullptr;
    if (catalog_bytes && !catalog_) {
        close();
        return ExtentStatus::capacity;
    }
    if (catalog_bytes) __builtin_memcpy(catalog_, catalog, catalog_bytes);
    catalog_bytes_ = catalog_bytes;
    catalog_crc_ = checksum(catalog_, catalog_bytes_);
    source_words(source, source_);
    fd_ = mkostemp(temporary, O_CLOEXEC);
    if (fd_ < 0) {
        close();
        return ExtentStatus::io;
    }
    auto fail = [&](ExtentStatus error) noexcept {
        unlink(temporary);
        close();
        return error;
    };
    if (flock(fd_, LOCK_EX | LOCK_NB) < 0 || ftruncate(fd_, off_t(end)) < 0
        || !write_at(fd_, catalog_offset, catalog_, catalog_bytes_) || !sync_file(fd_))
        return fail(ExtentStatus::io);
    const Commit slot = make_commit(encoding, 1, source_, catalog_bytes_, catalog_crc_, end, nullptr, 0);
    if (!write_at(fd_, 0, &slot, sizeof(slot)) || !sync_file(fd_)) return fail(ExtentStatus::io);

    // Publish a complete initial store without replacing any existing path.
    if (link(temporary, path) < 0)
        return fail(errno == EEXIST ? ExtentStatus::busy : ExtentStatus::io);
    if (unlink(temporary) < 0 || !sync_parent(path)) {
        close();
        return ExtentStatus::io;
    }
    committed_end_ = end; directory_offset_ = end; sequence_ = 1;
    encoding_ = encoding;
    return ExtentStatus::ok;
}

void ExtentStore::close() noexcept {
    if (fd_ >= 0) ::close(fd_);
    free(catalog_);
    free(directory_);
    free(pending_);
    fd_ = -1;
    catalog_ = nullptr; catalog_bytes_ = 0; catalog_crc_ = 0;
    directory_ = nullptr; pending_ = nullptr;
    encoding_ = ExtentEncoding::binary16;
    committed_end_ = 0; directory_offset_ = 0; pending_end_ = 0; quota_ = 0; sequence_ = 0;
    count_ = 0; pending_count_ = 0; max_tiles_ = 0;
    transaction_ = false; publish_failed_ = false;
}

const void *ExtentStore::catalog(size_t *bytes) const noexcept {
    if (bytes) *bytes = catalog_bytes_;
    return catalog_;
}

bool ExtentStore::find(uint64_t first_row, ExtentRef *ref) const noexcept {
    const uint32_t at = lower(directory_, count_, first_row);
    if (!ref || at == count_ || directory_[at].first_row != first_row) return false;
    *ref = directory_[at];
    return true;
}

ExtentStatus ExtentStore::read_directory(const ExtentRef &ref, ExtentPosting *postings,
                                         uint32_t capacity, uint64_t *moved) const noexcept {
    if (fd_ < 0 || !valid_ref(ref, align_tile(catalog_offset + catalog_bytes_), directory_offset_, encoding_))
        return ExtentStatus::invalid;
    if (ref.feature_count > capacity) return ExtentStatus::capacity;
    if (ref.feature_count && !postings) return ExtentStatus::invalid;
    const size_t bytes = size_t(ref.feature_count)*sizeof(ExtentPosting);
    if (!read_at(fd_, ref.file_offset, postings, bytes, moved)) return ExtentStatus::io;
    if (checksum(postings, bytes) != ref.directory_crc) return ExtentStatus::invalid;
    uint32_t begin = 0;
    for (uint32_t i = 0; i < ref.feature_count; ++i) {
        const auto &p = postings[i];
        if (!valid_posting(ref, p) || p.begin != begin || (i && p.feature <= postings[i - 1].feature))
            return ExtentStatus::invalid;
        begin += p.count;
    }
    return begin == ref.entry_count ? ExtentStatus::ok : ExtentStatus::invalid;
}

ExtentStatus ExtentStore::read_posting(const ExtentRef &ref, const ExtentPosting &p,
                                      uint16_t *rows, uint16_t *values, uint32_t capacity,
                                      uint64_t *moved) const noexcept {
    if (encoding_ != ExtentEncoding::binary16) return ExtentStatus::invalid;
    return read_posting_bits(ref, p, rows, values, capacity, moved);
}

ExtentStatus ExtentStore::read_posting64(const ExtentRef &ref, const ExtentPosting &p,
                                        uint16_t *rows, uint64_t *values, uint32_t capacity,
                                        uint64_t *moved) const noexcept {
    if (encoding_ != ExtentEncoding::binary64) return ExtentStatus::invalid;
    return read_posting_bits(ref, p, rows, values, capacity, moved);
}

ExtentStatus ExtentStore::read_posting_bits(const ExtentRef &ref, const ExtentPosting &p,
                                           uint16_t *rows, void *values, uint32_t capacity,
                                           uint64_t *moved) const noexcept {
    if (fd_ < 0 || !valid_ref(ref, align_tile(catalog_offset + catalog_bytes_), directory_offset_, encoding_)
        || !valid_posting(ref, p) || !rows) return ExtentStatus::invalid;
    if (p.count > capacity) return ExtentStatus::capacity;
    const uint64_t at = ref.file_offset + uint64_t(ref.feature_count)*sizeof(ExtentPosting);
    const size_t row_bytes = size_t(p.count)*sizeof(uint16_t);
    if (!read_at(fd_, at + uint64_t(p.begin)*sizeof(uint16_t), rows, row_bytes, moved))
        return ExtentStatus::io;
    if (checksum(rows, row_bytes) != p.row_crc || !ordered_rows(rows, p.count, ref.row_count))
        return ExtentStatus::invalid;
    if (values) {
        const uint64_t value_at = at + uint64_t(ref.entry_count)*sizeof(uint16_t)
            + uint64_t(p.begin)*size_t(encoding_);
        const size_t value_bytes = size_t(p.count)*size_t(encoding_);
        if (!read_at(fd_, value_at, values, value_bytes, moved))
            return ExtentStatus::io;
        if (checksum(values, value_bytes) != p.value_crc) return ExtentStatus::invalid;
    }
    return ExtentStatus::ok;
}

ExtentStatus ExtentStore::begin() noexcept {
    if (fd_ < 0 || transaction_) return ExtentStatus::invalid;
    if (publish_failed_) return ExtentStatus::io;
    if (sequence_ == UINT64_MAX) return ExtentStatus::capacity;
    if (count_) __builtin_memcpy(pending_, directory_, size_t(count_)*sizeof(ExtentRef));
    pending_count_ = count_; pending_end_ = committed_end_; transaction_ = true;
    return ExtentStatus::ok;
}

ExtentStatus ExtentStore::append(const ExtentTile &tile, uint64_t *moved) noexcept {
    if (encoding_ != ExtentEncoding::binary16) return ExtentStatus::invalid;
    return append_tile(tile, moved);
}

ExtentStatus ExtentStore::append64(const ExtentTile64 &tile, uint64_t *moved) noexcept {
    if (encoding_ != ExtentEncoding::binary64) return ExtentStatus::invalid;
    return append_tile(tile, moved);
}

template<class ValueBits>
ExtentStatus ExtentStore::append_tile(const BasicExtentTile<ValueBits> &tile, uint64_t *moved) noexcept {
    if (!transaction_) return ExtentStatus::invalid;
    ExtentRef ref{tile.first_row, align_tile(pending_end_), tile.row_count, tile.feature_count,
                  tile.entry_count, 0};
    if (!valid_shape(ref) || (ref.feature_count && !tile.postings)
        || (ref.entry_count && (!tile.rows || !tile.values))) return ExtentStatus::invalid;
    if (pending_count_ == max_tiles_) return ExtentStatus::capacity;
    const uint64_t data_bytes = tile_bytes(ref, encoding_);
    const uint64_t directory_bytes = uint64_t(pending_count_ + 1)*sizeof(ExtentRef);
    if (!contains(ref.file_offset, data_bytes, quota_)
        || !contains(align_tile(ref.file_offset + data_bytes), directory_bytes, quota_))
        return ExtentStatus::capacity;
    const uint32_t pos = lower(pending_, pending_count_, ref.first_row);
    if ((pos && pending_[pos - 1].first_row + pending_[pos - 1].row_count > ref.first_row)
        || (pos < pending_count_ && pending_[pos].first_row < ref.first_row + ref.row_count))
        return ExtentStatus::invalid;

    ExtentPosting records[256];
    uint32_t begin = 0, crc = ~0u;
    for (uint32_t i = 0; i < ref.feature_count;) {
        const uint32_t remaining = ref.feature_count - i;
        const uint32_t n = remaining < 256 ? remaining : 256;
        for (uint32_t j = 0; j < n; ++j) {
            const auto &p = tile.postings[i + j];
            if (!valid_posting(ref, p) || p.begin != begin
                || (i + j && p.feature <= tile.postings[i + j - 1].feature)
                || !ordered_rows(tile.rows + begin, p.count, ref.row_count)) return ExtentStatus::invalid;
            records[j] = {p.feature, begin, p.count,
                          checksum(tile.rows + begin, size_t(p.count)*sizeof(uint16_t)),
                          checksum(tile.values + begin, size_t(p.count)*sizeof(ValueBits))};
            begin += p.count;
        }
        const size_t bytes = size_t(n)*sizeof(ExtentPosting);
        crc = update_crc(crc, records, bytes);
        if (!write_at(fd_, ref.file_offset + uint64_t(i)*sizeof(ExtentPosting), records, bytes, moved))
            return ExtentStatus::io;
        i += n;
    }
    if (begin != ref.entry_count) return ExtentStatus::invalid;
    const uint64_t data = ref.file_offset + uint64_t(ref.feature_count)*sizeof(ExtentPosting);
    const size_t row_bytes = size_t(ref.entry_count)*sizeof(uint16_t);
    const size_t value_bytes = size_t(ref.entry_count)*sizeof(ValueBits);
    if (!write_at(fd_, data, tile.rows, row_bytes, moved)
        || !write_at(fd_, data + row_bytes, tile.values, value_bytes, moved)) return ExtentStatus::io;

    ref.directory_crc = ~crc;
    if (pos < pending_count_)
        __builtin_memmove(pending_ + pos + 1, pending_ + pos, size_t(pending_count_ - pos)*sizeof(ExtentRef));
    pending_[pos] = ref;
    ++pending_count_;
    pending_end_ = ref.file_offset + data_bytes;
    return ExtentStatus::ok;
}

ExtentStatus ExtentStore::commit(uint64_t *moved) noexcept {
    if (!transaction_) return ExtentStatus::invalid;
    if (count_ == pending_count_) {
        abort();
        return ExtentStatus::ok;
    }
    const uint64_t at = align_tile(pending_end_);
    const size_t bytes = size_t(pending_count_)*sizeof(ExtentRef);
    if (!write_at(fd_, at, pending_, bytes, moved) || !sync_file(fd_)) return ExtentStatus::io;

    const Commit slot = make_commit(encoding_, sequence_ + 1, source_, catalog_bytes_, catalog_crc_, at,
                                    pending_, pending_count_);
    if (!write_at(fd_, (sequence_ & 1u)*slot_bytes, &slot, sizeof(slot), moved) || !sync_file(fd_)) {
        // Reopen to determine which slot survived a publication I/O error.
        publish_failed_ = true;
        abort();
        return ExtentStatus::io;
    }
    ExtentRef *old = directory_;
    directory_ = pending_; pending_ = old;
    count_ = pending_count_; directory_offset_ = at; committed_end_ = at + bytes;
    sequence_ = slot.sequence;
    abort();
    return ExtentStatus::ok;
}

void ExtentStore::abort() noexcept {
    transaction_ = false;
    pending_count_ = 0; pending_end_ = 0;
}

} // namespace cellshard::serve
