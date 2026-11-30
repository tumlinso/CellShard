#include "rds_tiles.hh"

namespace cellshard::serve {
namespace {

static_assert(sizeof(double) == sizeof(uint64_t));

const ExtentPosting *find_posting(const ExtentPosting *postings, uint32_t count,
                                 uint32_t feature) noexcept {
    uint32_t first = 0, end = count;
    while (first < end) {
        const uint32_t middle = first + (end - first)/2;
        if (postings[middle].feature < feature) first = middle + 1;
        else end = middle;
    }
    return first < count && postings[first].feature == feature ? postings + first : nullptr;
}

uint32_t lower_row(const uint16_t *rows, uint32_t count, uint32_t row) noexcept {
    uint32_t first = 0, end = count;
    while (first < end) {
        const uint32_t middle = first + (end - first)/2;
        if (rows[middle] < row) first = middle + 1;
        else end = middle;
    }
    return first;
}

} // namespace

ExtentStatus pack_rds_tile(uint64_t first_row, uint32_t row_count, uint32_t feature_count,
                           const int32_t *offsets, const int32_t *indices, const double *values,
                           uint32_t entries, RdsTilePackScratch s, ExtentTile64 *out) noexcept {
    if (!out || !offsets || !row_count || row_count > rds_tile_rows || first_row > UINT64_MAX - row_count
        || entries > INT32_MAX || (entries && (!indices || !values))
        || offsets[0] || offsets[row_count] != int32_t(entries)) return ExtentStatus::invalid;
    if (feature_count > s.feature_capacity || entries > s.entry_capacity) return ExtentStatus::capacity;
    if ((feature_count && !s.feature_cursors) || (entries && (!s.rows || !s.values)))
        return ExtentStatus::invalid;

    if (feature_count) __builtin_memset(s.feature_cursors, 0, size_t(feature_count)*sizeof(uint32_t));
    for (uint32_t row = 0; row < row_count; ++row) {
        const int32_t begin = offsets[row], end = offsets[row + 1];
        if (begin < 0 || begin > end || uint32_t(end) > entries) return ExtentStatus::invalid;
        int32_t previous = -1;
        for (int32_t i = begin; i < end; ++i) {
            const int32_t feature = indices[i];
            if (feature <= previous || uint32_t(feature) >= feature_count) return ExtentStatus::invalid;
            ++s.feature_cursors[feature];
            previous = feature;
        }
    }

    uint32_t postings = 0, begin = 0;
    for (uint32_t feature = 0; feature < feature_count; ++feature) {
        const uint32_t count = s.feature_cursors[feature];
        if (!count) continue;
        if (postings == s.posting_capacity) return ExtentStatus::capacity;
        if (!s.postings) return ExtentStatus::invalid;
        s.postings[postings++] = {feature, begin, count, 0, 0};
        s.feature_cursors[feature] = begin;
        begin += count;
    }
    for (uint32_t row = 0; row < row_count; ++row)
        for (int32_t i = offsets[row]; i < offsets[row + 1]; ++i) {
            const uint32_t at = s.feature_cursors[indices[i]]++;
            s.rows[at] = uint16_t(row);
            __builtin_memcpy(s.values + at, values + i, sizeof(uint64_t));
        }
    *out = {first_row, row_count, postings, entries, s.postings, s.rows, s.values};
    return ExtentStatus::ok;
}

ExtentStatus read_tile64_panel(const ExtentStore &store, const ExtentRef &ref,
                               uint32_t row_start, uint32_t row_count,
                               const uint32_t *panel, uint32_t panel_count,
                               RdsTileReadScratch s, uint64_t *offsets, uint32_t *indices,
                               double *values, uint32_t entry_capacity, uint32_t *written,
                               uint64_t *bytes) noexcept {
    const bool gather = values != nullptr;
    if (!written || (panel_count && !panel) || gather != bool(indices) || (gather && !offsets)
        || ref.row_count > rds_tile_rows || row_start > ref.row_count || row_count > ref.row_count - row_start)
        return ExtentStatus::invalid;
    if (!row_count || !panel_count) {
        if (offsets) __builtin_memset(offsets, 0, (size_t(row_count) + 1)*sizeof(uint64_t));
        *written = 0;
        return ExtentStatus::ok;
    }
    const bool full = !row_start && row_count == ref.row_count;
    const bool read_rows = !full || offsets;
    if (read_rows && s.row_capacity < ref.row_count) return ExtentStatus::capacity;
    if ((read_rows && !s.posting_rows) || (gather && (!s.posting_values || !s.row_cursors)))
        return ExtentStatus::invalid;

    auto status = store.read_directory(ref, s.directory, s.directory_capacity, bytes);
    if (status != ExtentStatus::ok) return status;
    if (offsets) __builtin_memset(offsets, 0, (size_t(row_count) + 1)*sizeof(uint64_t));
    uint64_t total = 0;
    for (uint32_t i = 0; i < panel_count; ++i) {
        const auto *p = find_posting(s.directory, ref.feature_count, panel[i]);
        if (!p) continue;
        uint32_t first = 0, end = p->count;
        if (read_rows) {
            status = store.read_posting64(ref, *p, s.posting_rows, nullptr, s.row_capacity, bytes);
            if (status != ExtentStatus::ok) return status;
            if (!full) {
                first = lower_row(s.posting_rows, end, row_start);
                end = lower_row(s.posting_rows, end, row_start + row_count);
            }
            if (offsets)
                for (uint32_t j = first; j < end; ++j) ++offsets[s.posting_rows[j] - row_start + 1];
        }
        total += end - first;
    }
    if (total > UINT32_MAX) return ExtentStatus::capacity;
    *written = uint32_t(total);
    if (gather && total > entry_capacity) return ExtentStatus::capacity;
    if (offsets)
        for (uint32_t row = 0; row < row_count; ++row) offsets[row + 1] += offsets[row];
    if (!gather || !total) return ExtentStatus::ok;

    __builtin_memcpy(s.row_cursors, offsets, size_t(row_count)*sizeof(uint64_t));
    for (uint32_t i = 0; i < panel_count; ++i) {
        const auto *p = find_posting(s.directory, ref.feature_count, panel[i]);
        if (!p) continue;
        status = store.read_posting64(ref, *p, s.posting_rows, s.posting_values, s.row_capacity, bytes);
        if (status != ExtentStatus::ok) return status;
        const uint32_t first = full ? 0 : lower_row(s.posting_rows, p->count, row_start);
        const uint32_t end = full ? p->count : lower_row(s.posting_rows, p->count, row_start + row_count);
        for (uint32_t j = first; j < end; ++j) {
            const uint64_t at = s.row_cursors[s.posting_rows[j] - row_start]++;
            indices[at] = i;
            __builtin_memcpy(values + at, s.posting_values + j, sizeof(uint64_t));
        }
    }
    return ExtentStatus::ok;
}

} // namespace cellshard::serve
