#include "archive_source.hh"
#include "extent_store.hh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace cellshard::serve;

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "extent store test, line %d: %s\n", __LINE__, #test); \
        std::abort(); \
    } \
} while (false)

namespace {

constexpr SourceStamp source{3, 7, 65, 11, 13, 17, 19, 23};
constexpr uint64_t quota = 64u << 10;
constexpr uint32_t tile_capacity = 8;
constexpr char metadata[] = "dataset and feature identities";
constexpr ExtentPosting features[]{{6, 0, 2, 0, 0}, {17, 2, 1, 0, 0}};
constexpr uint16_t rows[]{0, 11, 2}, values[]{0x3c00, 0x3555, 0x8000};

uint64_t file_size(const char *path) {
    struct stat info{};
    CHECK(stat(path, &info) == 0);
    return uint64_t(info.st_size);
}

void flip_byte(const char *path, uint64_t at) {
    const int fd = open(path, O_RDWR | O_CLOEXEC);
    CHECK(fd >= 0);
    unsigned char byte = 0;
    CHECK(pread(fd, &byte, 1, off_t(at)) == 1);
    byte ^= 1;
    CHECK(pwrite(fd, &byte, 1, off_t(at)) == 1);
    CHECK(close(fd) == 0);
}

ExtentTile tile(uint64_t first_row) { return {first_row, 16, 2, 3, features, rows, values}; }

void check_postings(const ExtentStore &store, uint64_t first_row, ExtentRef *ref) {
    CHECK(store.find(first_row, ref));
    CHECK(ref->row_count == 16 && ref->feature_count == 2 && ref->entry_count == 3);
    ExtentPosting entries[2]{};
    uint64_t reads = 0;
    CHECK(store.read_directory(*ref, entries, 1, &reads) == ExtentStatus::capacity && !reads);
    CHECK(store.read_directory(*ref, entries, 2, &reads) == ExtentStatus::ok);
    CHECK(entries[0].feature == 6 && entries[0].count == 2);
    CHECK(entries[1].feature == 17 && entries[1].count == 1);
    CHECK(reads == sizeof(entries));
    uint16_t row_data[2]{}, value_data[2]{};
    CHECK(store.read_posting(*ref, entries[0], row_data, nullptr, 2, &reads) == ExtentStatus::ok);
    CHECK(row_data[0] == 0 && row_data[1] == 11 && !value_data[0] && !value_data[1]);
    CHECK(reads == sizeof(entries) + 4);
    CHECK(store.read_posting(*ref, entries[1], row_data, value_data, 2, &reads) == ExtentStatus::ok);
    CHECK(row_data[0] == 2 && value_data[0] == values[2] && reads == sizeof(entries) + 8);
    CHECK(store.read_posting(*ref, entries[0], row_data, value_data, 2, &reads) == ExtentStatus::ok);
    CHECK(std::memcmp(rows, row_data, sizeof(row_data)) == 0);
    CHECK(std::memcmp(values, value_data, sizeof(value_data)) == 0);
}

void append_third(ExtentStore &store, ExtentRef *ref) {
    CHECK(store.begin() == ExtentStatus::ok);
    CHECK(store.append(tile(1024)) == ExtentStatus::ok);
    CHECK(store.commit() == ExtentStatus::ok);
    check_postings(store, 1024, ref);
}

void expect_previous_commit(ExtentStore &store, const char *path, uint64_t committed) {
    CHECK(store.open(path, source, quota, tile_capacity) == ExtentStatus::ok);
    CHECK(store.committed_bytes() == committed);
    ExtentRef ref{};
    CHECK(store.find(0, &ref) && store.find(4096, &ref));
    CHECK(!store.find(1024, &ref));
}

} // namespace

int main() {
    char temporary[] = "/tmp/cellshard-extents.XXXXXX";
    CHECK(mkdtemp(temporary));
    char path[256];
    const int length = std::snprintf(path, sizeof(path), "%s/slice.cshard", temporary);
    CHECK(length > 0 && size_t(length) < sizeof(path));
    ExtentStore store, another;

    CHECK(store.open(path, source, quota, tile_capacity) == ExtentStatus::not_found);
    CHECK(store.create(path, source, 512, tile_capacity, metadata, sizeof(metadata)) == ExtentStatus::capacity);
    CHECK(store.create(path, source, quota, tile_capacity, metadata, sizeof(metadata)) == ExtentStatus::ok);
    CHECK(another.open(path, source, quota, tile_capacity) == ExtentStatus::busy);
    CHECK(another.create(path, source, quota, tile_capacity, metadata, sizeof(metadata)) == ExtentStatus::busy);
    uint64_t writes = 0;
    CHECK(store.begin() == ExtentStatus::ok);
    CHECK(store.append(tile(4096), &writes) == ExtentStatus::ok);
    CHECK(store.append({0, 8, 0, 0, nullptr, nullptr, nullptr}, &writes) == ExtentStatus::ok);
    CHECK(store.append(tile(4), &writes) == ExtentStatus::invalid);
    const uint16_t repeated[]{0, 0, 2};
    CHECK(store.append({2048, 16, 2, 3, features, repeated, values}, &writes) == ExtentStatus::invalid);
    ExtentRef ref{};
    CHECK(!store.find(4096, &ref));
    CHECK(store.commit(&writes) == ExtentStatus::ok);
    const uint64_t committed = store.committed_bytes();
    CHECK(writes == 2*sizeof(ExtentPosting) + sizeof(rows) + sizeof(values) + 2*sizeof(ExtentRef) + 120);
    CHECK(store.find(0, &ref) && store.read_directory(ref, nullptr, 0) == ExtentStatus::ok);
    check_postings(store, 4096, &ref);

    // A crashed append can leave data beyond the last committed directory.
    CHECK(store.begin() == ExtentStatus::ok);
    CHECK(store.append(tile(1024)) == ExtentStatus::ok);
    CHECK(file_size(path) > committed);
    store.close();
    expect_previous_commit(store, path, committed);
    size_t metadata_bytes = 0;
    const void *catalog = store.catalog(&metadata_bytes);
    CHECK(metadata_bytes == sizeof(metadata) && std::memcmp(catalog, metadata, metadata_bytes) == 0);
    append_third(store, &ref);
    uint64_t latest = store.committed_bytes();
    store.close();

    // A damaged newer directory leaves the previous publication readable.
    flip_byte(path, latest - 3*sizeof(ExtentRef));
    expect_previous_commit(store, path, committed);
    append_third(store, &ref);
    latest = store.committed_bytes();
    store.close();

    // A full directory is required even if its root slot reaches disk.
    CHECK(truncate(path, off_t(latest - 1)) == 0);
    expect_previous_commit(store, path, committed);
    append_third(store, &ref);
    store.close();

    // The first commit occupied slot zero, so the third commit is there too.
    flip_byte(path, 0);
    expect_previous_commit(store, path, committed);
    append_third(store, &ref);
    store.close();

    // Corruption of the values is independent from the row-only sizing read.
    flip_byte(path, ref.file_offset + ref.feature_count*sizeof(ExtentPosting)
                    + ref.entry_count*sizeof(uint16_t));
    CHECK(store.open(path, source, quota, tile_capacity) == ExtentStatus::ok);
    CHECK(store.find(1024, &ref));
    ExtentPosting entries[2]{};
    uint16_t row_data[2]{}, value_data[2]{};
    CHECK(store.read_directory(ref, entries, 2) == ExtentStatus::ok);
    CHECK(store.read_posting(ref, entries[0], row_data, nullptr, 2) == ExtentStatus::ok);
    CHECK(store.read_posting(ref, entries[0], row_data, value_data, 2) == ExtentStatus::invalid);
    latest = store.committed_bytes();
    store.close();

    // A reduced quota still allows already committed tiles to be read.
    CHECK(store.open(path, source, latest, tile_capacity) == ExtentStatus::ok);
    check_postings(store, 4096, &ref);
    CHECK(store.begin() == ExtentStatus::ok);
    CHECK(store.append(tile(8192)) == ExtentStatus::capacity);
    CHECK(store.commit() == ExtentStatus::ok && store.committed_bytes() == latest);
    store.close();
    SourceStamp changed = source;
    ++changed.generation;
    CHECK(store.open(path, changed, quota, tile_capacity) == ExtentStatus::stale);
    CHECK(store.open(path, source, quota, 2) == ExtentStatus::capacity);
    CHECK(unlink(path) == 0 && rmdir(temporary) == 0);
}
