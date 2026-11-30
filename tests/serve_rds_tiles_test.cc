#include "archive_source.hh"
#include "rds_tiles.hh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

using namespace cellshard::serve;

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "RDS tile test, line %d: %s\n", __LINE__, #test); \
        std::abort(); \
    } \
} while (false)

int main() {
    char temporary[] = "/tmp/cellshard-rds-extents.XXXXXX";
    CHECK(mkdtemp(temporary));
    char path[256];
    int length = std::snprintf(path, sizeof(path), "%s/slice.cshard", temporary);
    CHECK(length > 0 && size_t(length) < sizeof(path));
    constexpr SourceStamp source{3, 7, 65, 11, 13, 17, 19, 23};
    constexpr uint64_t quota = 64u << 10;
    constexpr auto encoding = ExtentEncoding::binary64;
    constexpr char catalog[] = "RDS feature axis";
    ExtentStore store;
    CHECK(store.create(path, source, quota, 8, catalog, sizeof(catalog), encoding) == ExtentStatus::ok);

    constexpr int32_t source_offsets[]{0, 3, 4, 4, 6};
    constexpr int32_t source_indices[]{0, 2, 4, 2, 1, 4};
    constexpr uint64_t bits[]{
        0, 0x7ff8000000000001ull, 0x8000000000000000ull,
        1, 0x3ff0000000000001ull, 0xc01d000000000000ull,
    };
    double source_values[6];
    std::memcpy(source_values, bits, sizeof(bits));
    uint32_t feature_cursors[5];
    ExtentPosting postings[5];
    uint16_t rows[6];
    uint64_t values[6];
    const RdsTilePackScratch pack{feature_cursors, 5, postings, 5, rows, values, 6};
    ExtentTile64 tile{};
    constexpr int32_t repeated_indices[]{0, 2, 2, 2, 1, 4};
    CHECK(pack_rds_tile(128, 4, 5, source_offsets, repeated_indices, source_values, 6, pack, &tile)
          == ExtentStatus::invalid);
    CHECK(pack_rds_tile(128, 4, 5, source_offsets, source_indices, source_values, 6, pack, &tile)
          == ExtentStatus::ok);
    CHECK(store.begin() == ExtentStatus::ok);
    CHECK(store.append({128, 4, 0, 0, nullptr, nullptr, nullptr}) == ExtentStatus::invalid);
    uint64_t moved = 0;
    CHECK(store.append64(tile, &moved) == ExtentStatus::ok);
    CHECK(moved == 4*sizeof(ExtentPosting) + sizeof(rows) + sizeof(values));
    CHECK(store.commit() == ExtentStatus::ok);
    CHECK(store.begin() == ExtentStatus::ok);
    tile.first_row = 256;
    CHECK(store.append64(tile) == ExtentStatus::ok);
    store.close();

    CHECK(store.open(path, source, quota, 8) == ExtentStatus::invalid);
    CHECK(store.open(path, source, quota, 8, encoding) == ExtentStatus::ok);
    ExtentRef ref{};
    CHECK(!store.find(256, &ref) && store.find(128, &ref));
    CHECK(store.read_directory(ref, postings, 5) == ExtentStatus::ok);
    CHECK(store.read_posting(ref, postings[0], rows, nullptr, 6) == ExtentStatus::invalid);
    constexpr uint32_t panel[]{4, 0, 2, 1, 3};
    uint64_t cursors[4], offsets[5];
    uint32_t indices[6], written = 0;
    double result[6];
    const RdsTileReadScratch scratch{postings, 5, rows, values, cursors, 4};
    moved = 0;
    CHECK(read_tile64_panel(store, ref, 0, 4, panel, 5, scratch, nullptr,
                            nullptr, nullptr, 0, &written, &moved) == ExtentStatus::ok);
    CHECK(written == 6 && moved == 4*sizeof(ExtentPosting));
    CHECK(read_tile64_panel(store, ref, 0, 4, panel, 5, scratch, offsets,
                            indices, result, 5, &written) == ExtentStatus::capacity);
    CHECK(written == 6);
    CHECK(read_tile64_panel(store, ref, 0, 4, panel, 5, scratch, offsets,
                            indices, result, 6, &written) == ExtentStatus::ok);
    constexpr uint64_t full_offsets[]{0, 3, 4, 4, 6};
    constexpr uint32_t full_indices[]{0, 1, 2, 2, 0, 3};
    constexpr uint64_t full_bits[]{bits[2], bits[0], bits[1], bits[3], bits[5], bits[4]};
    CHECK(std::memcmp(offsets, full_offsets, sizeof(full_offsets)) == 0);
    CHECK(std::memcmp(indices, full_indices, sizeof(full_indices)) == 0);
    CHECK(std::memcmp(result, full_bits, sizeof(full_bits)) == 0);
    CHECK(read_tile64_panel(store, ref, 1, 3, panel, 5, scratch, offsets,
                            indices, result, 6, &written) == ExtentStatus::ok);
    constexpr uint64_t clipped_offsets[]{0, 1, 1, 3};
    CHECK(written == 3 && std::memcmp(offsets, clipped_offsets, sizeof(clipped_offsets)) == 0);
    CHECK(std::memcmp(indices, full_indices + 3, 3*sizeof(uint32_t)) == 0);
    CHECK(std::memcmp(result, full_bits + 3, 3*sizeof(uint64_t)) == 0);
    store.close();

    const int fd = open(path, O_RDWR | O_CLOEXEC);
    CHECK(fd >= 0);
    char magic[8]{};
    CHECK(pread(fd, magic, sizeof(magic), 0) == sizeof(magic));
    CHECK(std::memcmp(magic, "CSHARD03", sizeof(magic)) == 0);
    // Damage the FP64 value for feature zero and leave its row posting intact.
    const off_t at = off_t(ref.file_offset + ref.feature_count*sizeof(ExtentPosting)
                           + ref.entry_count*sizeof(uint16_t) + 7);
    unsigned char byte = 0;
    CHECK(pread(fd, &byte, 1, at) == 1);
    byte ^= 1;
    CHECK(pwrite(fd, &byte, 1, at) == 1 && close(fd) == 0);
    CHECK(store.open(path, source, quota, 8, encoding) == ExtentStatus::ok);
    CHECK(store.find(128, &ref));
    CHECK(read_tile64_panel(store, ref, 0, 1, panel, 5, scratch, offsets,
                            nullptr, nullptr, 0, &written) == ExtentStatus::ok && written == 3);
    CHECK(read_tile64_panel(store, ref, 0, 1, panel, 5, scratch, offsets,
                            indices, result, 6, &written) == ExtentStatus::invalid);
    store.close();
    CHECK(unlink(path) == 0 && rmdir(temporary) == 0);
}
