#pragma once

#include <CellShard/serve/catalog.hh>

namespace cellshard::serve {

inline constexpr size_t catalog_limit = 8u*1024u*1024u;
inline constexpr uint32_t max_tiles = 65536;
inline constexpr uint32_t max_features = 65536;

struct CatalogHeader {
    uint64_t rows, features, partitions, datasets, dataset_id_bytes, feature_id_bytes;
};

inline size_t catalog_size(const CatalogHeader &h) noexcept {
    if (!h.features || h.features > max_features || !h.partitions || h.partitions > max_tiles
        || h.datasets > max_tiles || h.dataset_id_bytes > catalog_limit
        || h.feature_id_bytes > catalog_limit)
        return 0;
    const size_t bytes = sizeof(h) + sizeof(uint64_t)*(2*h.partitions + 3*h.datasets + h.features + 3)
        + h.dataset_id_bytes + h.feature_id_bytes;
    return bytes <= catalog_limit ? bytes : 0;
}

} // namespace cellshard::serve
