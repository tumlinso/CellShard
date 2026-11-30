#pragma once

#include "extent_store.hh"

namespace cellshard::serve {

inline constexpr uint32_t rds_tile_rows = 128;

struct RdsTilePackScratch {
    uint32_t *feature_cursors;
    uint32_t feature_capacity;
    ExtentPosting *postings;
    uint32_t posting_capacity;
    uint16_t *rows;
    uint64_t *values;
    uint32_t entry_capacity;
};

// One contiguous run of cells with zero-based offsets and ordered source
// feature indices. The tile borrows the supplied scratch through append64.
ExtentStatus pack_rds_tile(uint64_t first_row, uint32_t row_count, uint32_t feature_count,
                           const int32_t *offsets, const int32_t *indices, const double *values,
                           uint32_t entries, RdsTilePackScratch scratch, ExtentTile64 *out) noexcept;

struct RdsTileReadScratch {
    ExtentPosting *directory;
    uint32_t directory_capacity;
    uint16_t *posting_rows;
    uint64_t *posting_values;
    uint64_t *row_cursors;
    uint32_t row_capacity;
};

// row_start is tile-local and panel ordinals are unique. Output features are
// panel-local. Pass both index and value buffers null for sizing. Sizing can
// omit offsets when only the total is needed. Other calls supply row_count+1
// offsets, at least entry_capacity indices/values, and disjoint scratch.
ExtentStatus read_tile64_panel(const ExtentStore &, const ExtentRef &,
                               uint32_t row_start, uint32_t row_count,
                               const uint32_t *panel, uint32_t panel_count,
                               RdsTileReadScratch scratch, uint64_t *offsets, uint32_t *indices,
                               double *values, uint32_t entry_capacity, uint32_t *written,
                               uint64_t *bytes = nullptr) noexcept;

} // namespace cellshard::serve
