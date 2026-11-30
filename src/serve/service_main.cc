#include "service_main.hh"

#include "archive_source.hh"
#include "catalog_encoding.hh"
#include "extent_store.hh"
#include "socket_server.hh"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

namespace cellshard::serve {
namespace {

using cellerator::execution::streaming::CellRange;
using cellerator::execution::streaming::SparseBuffers;
using cellerator::memory::status;

constexpr uint64_t source_partition_limit = 512ull*1024*1024;
constexpr uint64_t default_quota = 1024ull*1024*1024;
constexpr uint32_t build_entry_limit = (64u*1024*1024)/(2*sizeof(uint16_t));
constexpr size_t staged_entries = max_response_bytes/(sizeof(uint32_t)+sizeof(uint16_t));

struct TileRange {
    uint64_t first, end;
    uint32_t partition;
};

struct StagedEntry {
    uint32_t panel_col;
    uint16_t row, value;
};

status extent_status(ExtentStatus result) noexcept {
    switch (result) {
    case ExtentStatus::ok: return status::success;
    case ExtentStatus::capacity: return status::capacity_exceeded;
    case ExtentStatus::stale: return status::generation_clear_required;
    default: return status::invalid_state;
    }
}

uint64_t generation_id(const SourceStamp &stamp) noexcept {
    uint64_t id = 14695981039346656037ull;
    const auto *bytes = reinterpret_cast<const unsigned char *>(&stamp);
    for (size_t i = 0; i < sizeof(stamp); ++i) id = (id ^ bytes[i])*1099511628211ull;
    return id ? id : 1;
}

unsigned char *encode_catalog(const ArchiveMetadata &m, size_t *bytes) noexcept {
    if (m.dataset_ids.count != m.dataset_count || m.feature_ids.count != m.feature_count
        || !m.partition_rows || !m.partition_input_bytes || !m.feature_ids.offsets
        || !m.feature_ids.data
        || (m.dataset_count && (!m.dataset_begin || !m.dataset_end
                                || !m.dataset_ids.offsets || !m.dataset_ids.data)))
        return nullptr;
    const CatalogHeader h{m.rows, m.feature_count, m.partition_count, m.dataset_count,
                          m.dataset_ids.bytes, m.feature_ids.bytes};
    *bytes = catalog_size(h);
    if (!*bytes) return nullptr;
    auto *blob = static_cast<unsigned char *>(malloc(*bytes));
    if (!blob) return nullptr;
    __builtin_memcpy(blob, &h, sizeof(h));
    auto *p = blob+sizeof(h);
    auto write = [&](const void *src, size_t n) noexcept {
        if (n) __builtin_memcpy(p, src, n);
        p += n;
    };
    const uint64_t zero = 0;
    write(m.partition_rows, sizeof(uint64_t)*(m.partition_count+1));
    write(m.partition_input_bytes, sizeof(uint64_t)*m.partition_count);
    write(m.dataset_begin, sizeof(uint64_t)*m.dataset_count);
    write(m.dataset_end, sizeof(uint64_t)*m.dataset_count);
    write(m.dataset_count ? m.dataset_ids.offsets : &zero, sizeof(uint64_t)*(m.dataset_count+1));
    write(m.feature_ids.offsets, sizeof(uint64_t)*(m.feature_count+1));
    write(m.dataset_ids.data, m.dataset_ids.bytes);
    write(m.feature_ids.data, m.feature_ids.bytes);
    return blob;
}

TileRange tile_at(const Catalog &c, uint64_t row) noexcept {
    uint32_t lo = 0, hi = c.partitions;
    while (hi-lo > 1) {
        const uint32_t mid = lo+(hi-lo)/2;
        if (c.partition_offsets[mid] <= row) lo = mid;
        else hi = mid;
    }
    const uint64_t start = c.partition_offsets[lo], end = c.partition_offsets[lo+1];
    const uint64_t first = start+((row-start)/tile_rows)*tile_rows;
    return {first, end-first < tile_rows ? end : first+tile_rows, lo};
}

const ExtentPosting *find_feature(const ExtentPosting *directory, uint32_t n, uint32_t feature) noexcept {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t mid = lo+(hi-lo)/2;
        if (directory[mid].feature < feature) lo = mid+1;
        else hi = mid;
    }
    return lo < n && directory[lo].feature == feature ? directory+lo : nullptr;
}

uint32_t lower_row(const uint16_t *rows, uint32_t count, uint32_t key) noexcept {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        const uint32_t mid = lo+(hi-lo)/2;
        if (rows[mid] < key) lo = mid+1;
        else hi = mid;
    }
    return lo;
}

class Engine {
public:
    Engine() noexcept = default;
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
    ~Engine() {
        free(postings_);
        free(feature_counts_);
        free(stage_);
        free(build_pairs_);
    }

    status open(const char *source, const char *extents, uint64_t quota) noexcept {
        if (!archive_.open(source)) return status::unsupported_domain;
        const auto &stamp = archive_.stamp();
        ExtentStatus result = store_.open(extents, stamp, quota, max_tiles);
        if (result == ExtentStatus::not_found) {
            if (!archive_.read_metadata()) return status::invalid_state;
            size_t n = 0;
            auto *blob = encode_catalog(archive_.metadata(), &n);
            if (!blob) return status::capacity_exceeded;
            Catalog valid;
            result = bind_catalog(blob, n, &valid) && archive_.unchanged()
                ? store_.create(extents, stamp, quota, max_tiles, blob, n) : ExtentStatus::invalid;
            free(blob);
        }
        if (result != ExtentStatus::ok) return extent_status(result);
        size_t n = 0;
        catalog_blob_ = store_.catalog(&n);
        if (!bind_catalog(catalog_blob_, n, &catalog_)) return status::invalid_state;
        description_ = {catalog_.rows, catalog_.features, generation_id(stamp), n};
        postings_ = static_cast<ExtentPosting *>(malloc(sizeof(ExtentPosting)*catalog_.features));
        feature_counts_ = static_cast<uint32_t *>(malloc(sizeof(uint32_t)*catalog_.features));
        stage_ = static_cast<StagedEntry *>(malloc(sizeof(StagedEntry)*staged_entries));
        return postings_ && feature_counts_ && stage_ ? status::success : status::allocation_failed;
    }

    Service service() noexcept {
        return {this, description_, catalog_blob_,
            [](void *ctx, CellRange range, const uint32_t *panel, size_t n, uint64_t *entries,
               WorkStats *work) noexcept {
                return static_cast<Engine *>(ctx)->scan(range, panel, n, nullptr, entries, *work);
            },
            [](void *ctx, CellRange range, const uint32_t *panel, size_t n, SparseBuffers out,
               uint64_t *entries, WorkStats *work) noexcept {
                return static_cast<Engine *>(ctx)->scan(range, panel, n, &out, entries, *work);
            }};
    }

private:
    status fill_tile(TileRange tile, WorkStats &work) noexcept;
    status ensure_tiles(CellRange range, WorkStats &work) noexcept;
    status scan(CellRange range, const uint32_t *panel, size_t n, const SparseBuffers *out,
                uint64_t *entries, WorkStats &work) noexcept;

    ArchiveSource archive_;
    ExtentStore store_;
    Catalog catalog_{};
    Description description_{};
    const void *catalog_blob_ = nullptr;
    ExtentPosting *postings_ = nullptr;
    uint32_t *feature_counts_ = nullptr;
    StagedEntry *stage_ = nullptr;
    uint16_t *build_pairs_ = nullptr;
    uint32_t build_capacity_ = 0;
};

status Engine::fill_tile(TileRange tile, WorkStats &work) noexcept {
    const uint64_t partition_first = catalog_.partition_offsets[tile.partition];
    const uint32_t first = uint32_t(tile.first-partition_first);
    const uint32_t rows = uint32_t(tile.end-tile.first);
    __builtin_memset(feature_counts_, 0, sizeof(uint32_t)*catalog_.features);

    uint32_t nnz = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        ArchiveRow row;
        if (!archive_.row(first+r, &row)) return status::invalid_state;
        const auto *bits = static_cast<const unsigned char *>(row.values);
        for (uint32_t i = 0; i < row.slots; ++i) {
            uint16_t value;
            __builtin_memcpy(&value, bits+i*sizeof(value), sizeof(value));
            const uint32_t f = row.indices[i];
            if (f >= catalog_.features || !(value & 0x7fffu)) continue;
            if (nnz == build_entry_limit || feature_counts_[f] == rows)
                return status::capacity_exceeded;
            ++feature_counts_[f];
            ++nnz;
        }
    }

    if (nnz > build_capacity_) {
        auto *pairs = static_cast<uint16_t *>(malloc(2ull*nnz*sizeof(uint16_t)));
        if (!pairs) return status::allocation_failed;
        free(build_pairs_);
        build_pairs_ = pairs;
        build_capacity_ = nnz;
    }
    auto *row_ids = build_pairs_;
    auto *values = build_pairs_ ? build_pairs_+build_capacity_ : nullptr;
    uint32_t features = 0, begin = 0;
    for (uint32_t f = 0; f < catalog_.features; ++f) {
        const uint32_t count = feature_counts_[f];
        if (count) postings_[features++] = {f, begin, count, 0, 0};
        feature_counts_[f] = begin;
        begin += count;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        ArchiveRow row;
        if (!archive_.row(first+r, &row)) return status::invalid_state;
        const auto *bits = static_cast<const unsigned char *>(row.values);
        for (uint32_t i = 0; i < row.slots; ++i) {
            uint16_t value;
            __builtin_memcpy(&value, bits+i*sizeof(value), sizeof(value));
            const uint32_t f = row.indices[i];
            if (f >= catalog_.features || !(value & 0x7fffu)) continue;
            const uint32_t dst = feature_counts_[f]++;
            row_ids[dst] = uint16_t(r);
            values[dst] = value;
        }
    }
    return extent_status(store_.append({tile.first, rows, features, nnz, postings_, row_ids, values},
                                       &work.appended_bytes));
}

status Engine::ensure_tiles(CellRange range, WorkStats &work) noexcept {
    if (!archive_.unchanged()) return status::generation_clear_required;
    status result = status::success;
    bool appending = false;
    uint32_t loaded = UINT32_MAX;
    const uint64_t end = range.first+range.count;
    for (uint64_t row = range.first; row < end;) {
        const TileRange tile = tile_at(catalog_, row);
        row = tile.end;
        ExtentRef extent;
        if (store_.find(tile.first, &extent)) continue;
        if (!appending) {
            result = extent_status(store_.begin());
            if (result != status::success) break;
            appending = true;
        }
        if (tile.partition != loaded) {
            if (catalog_.partition_bytes[tile.partition] > source_partition_limit) {
                result = status::capacity_exceeded;
                break;
            }
            archive_.release_partition();
            uint64_t bytes = 0;
            const bool read = archive_.load_partition(tile.partition, &bytes);
            work.source_bytes += bytes;
            if (!read || archive_.partition_features() != catalog_.features
                || archive_.partition_rows() != catalog_.partition_offsets[tile.partition+1]
                    -catalog_.partition_offsets[tile.partition]) {
                result = status::invalid_state;
                break;
            }
            loaded = tile.partition;
        }
        result = fill_tile(tile, work);
        if (result != status::success) break;
    }
    archive_.release_partition();
    if (appending && result == status::success) {
        result = archive_.unchanged() ? extent_status(store_.commit(&work.appended_bytes))
                                      : status::generation_clear_required;
    }
    if (appending && result != status::success) store_.abort();
    return result;
}

status Engine::scan(CellRange range, const uint32_t *panel, size_t n,
                    const SparseBuffers *out, uint64_t *entries, WorkStats &work) noexcept {
    if (!entries || !n || n > catalog_.features || !panel || range.count > max_request_rows
        || range.first > catalog_.rows || range.count > catalog_.rows-range.first)
        return status::invalid_argument;
    __builtin_memset(feature_counts_, 0, sizeof(uint32_t)*catalog_.features);
    for (size_t i = 0; i < n; ++i) {
        if (panel[i] >= catalog_.features || feature_counts_[panel[i]]) return status::invalid_argument;
        feature_counts_[panel[i]] = 1;
    }

    const size_t offset_bytes = sizeof(uint64_t)*(range.count+1);
    if (out && (!out->offsets || offset_bytes > out->offset_bytes))
        return status::capacity_exceeded;
    size_t capacity = (max_response_bytes-offset_bytes)/(sizeof(uint32_t)+sizeof(uint16_t));
    if (out) {
        const size_t ic = out->index_bytes/sizeof(uint32_t), vc = out->value_bytes/sizeof(uint16_t);
        if (ic < capacity) capacity = ic;
        if (vc < capacity) capacity = vc;
        if (capacity && (!out->indices || !out->values)) return status::invalid_argument;
    }
    const auto ready = ensure_tiles(range, work);
    if (ready != status::success) return ready;

    auto *offsets = out ? static_cast<uint64_t *>(out->offsets) : nullptr;
    auto *indices = out ? static_cast<uint32_t *>(out->indices) : nullptr;
    auto *values = out ? static_cast<uint16_t *>(out->values) : nullptr;
    uint64_t cursor[tile_rows];
    uint16_t row_ids[tile_rows], posting_values[tile_rows];
    uint64_t total = 0;
    if (offsets) offsets[0] = 0;
    const uint64_t end = range.first+range.count;
    for (uint64_t row = range.first; row < end;) {
        const TileRange tile = tile_at(catalog_, row);
        const uint64_t next = tile.end < end ? tile.end : end;
        const uint32_t lo = uint32_t(row-tile.first), hi = uint32_t(next-tile.first);
        const bool clipped = lo || next != tile.end;
        ExtentRef ref;
        if (!store_.find(tile.first, &ref) || ref.row_count != tile.end-tile.first)
            return status::invalid_state;
        const auto directory = store_.read_directory(ref, postings_, catalog_.features, &work.extent_bytes);
        if (directory != ExtentStatus::ok) return extent_status(directory);
        if (out) __builtin_memset(cursor+lo, 0, sizeof(uint64_t)*(hi-lo));
        size_t staged = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const auto *p = find_feature(postings_, ref.feature_count, panel[i]);
            if (!p) continue;
            uint32_t a = 0, b = p->count;
            if (out || clipped) {
                const auto result = store_.read_posting(ref, *p, row_ids, out ? posting_values : nullptr,
                                                        tile_rows, &work.extent_bytes);
                if (result != ExtentStatus::ok) return extent_status(result);
                if (clipped) {
                    a = lower_row(row_ids, p->count, lo);
                    b = lower_row(row_ids, p->count, hi);
                }
            }
            if (b-a > capacity-total) return status::capacity_exceeded;
            total += b-a;
            if (out) {
                for (uint32_t j = a; j < b; ++j) {
                    ++cursor[row_ids[j]];
                    stage_[staged++] = {i, row_ids[j], posting_values[j]};
                }
            }
        }
        if (out) {
            uint64_t prefix = total-staged;
            for (uint32_t r = lo; r < hi; ++r) {
                const uint64_t count = cursor[r];
                cursor[r] = prefix;
                prefix += count;
                offsets[tile.first+r-range.first+1] = prefix;
            }
            for (size_t i = 0; i < staged; ++i) {
                const auto &entry = stage_[i];
                const uint64_t pos = cursor[entry.row]++;
                indices[pos] = entry.panel_col;
                values[pos] = entry.value;
            }
        }
        row = next;
    }
    *entries = total;
    return status::success;
}

} // namespace
} // namespace cellshard::serve

int cellshard_serve_main(int argc, char **argv) noexcept {
    using namespace cellshard::serve;
    const char *source = nullptr, *extents = nullptr, *socket = nullptr;
    uint64_t quota = default_quota;
    bool has_quota = false, valid = argc%2 == 0;
    for (int i = 0; valid && i < argc; i += 2) {
        const char *arg = argv[i], *value = argv[i+1];
        if (!__builtin_strcmp(arg, "--source") && !source) source = value;
        else if (!__builtin_strcmp(arg, "--extent-file") && !extents) extents = value;
        else if (!__builtin_strcmp(arg, "--socket") && !socket) socket = value;
        else if (!__builtin_strcmp(arg, "--extent-budget-mib") && !has_quota) {
            char *end = nullptr;
            errno = 0;
            const auto mib = strtoull(value, &end, 10);
            valid = value[0] >= '0' && value[0] <= '9' && !*end && !errno
                && mib && mib <= uint64_t(INT64_MAX)/(1024*1024);
            if (valid) quota = uint64_t(mib)*1024*1024;
            has_quota = true;
        } else valid = false;
    }
    if (!valid || !source || !*source || !extents || !*extents || !socket || !*socket) {
        fprintf(stderr, "usage: cellshard serve --source FILE --extent-file FILE --socket PATH "
                        "[--extent-budget-mib N]\n");
        return 2;
    }
    Engine engine;
    const auto result = engine.open(source, extents, quota);
    if (result != status::success) {
        const char *reason = result == status::unsupported_domain ? "unsupported or unreadable .csh5"
            : result == status::generation_clear_required ? "extent file belongs to a different source generation"
            : result == status::capacity_exceeded ? "catalog or extent capacity exceeded"
            : result == status::allocation_failed ? "workspace allocation failed"
            : "could not open or validate the source catalog and extent file";
        fprintf(stderr, "cellshard serve: %s\n", reason);
        return 1;
    }
    const int serving = serve_socket(socket, engine.service());
    if (serving) fprintf(stderr, "cellshard serve: could not open or serve socket %s\n", socket);
    return serving;
}
