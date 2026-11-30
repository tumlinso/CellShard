#pragma once

#include <stddef.h>
#include <stdint.h>

namespace cellshard::serve {

struct CatalogText {
    const uint64_t *offsets = nullptr;
    const char *data = nullptr;
    uint64_t bytes = 0;
};

struct Catalog {
    uint64_t rows = 0;
    uint32_t features = 0, partitions = 0, datasets = 0;
    const uint64_t *partition_offsets = nullptr;
    const uint64_t *partition_bytes = nullptr;
    const uint64_t *dataset_begin = nullptr;
    const uint64_t *dataset_end = nullptr;
    CatalogText dataset_ids{}, feature_ids{};
};

// The result borrows the caller's catalog bytes. The blob must be uint64_t aligned.
bool bind_catalog(const void *data, size_t bytes, Catalog *out) noexcept;

} // namespace cellshard::serve
