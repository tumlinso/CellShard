#include "catalog_encoding.hh"

namespace cellshard::serve {

namespace {

bool valid_text(const CatalogText &table, uint32_t count) noexcept {
    if (table.offsets[0] || table.offsets[count] != table.bytes) return false;
    for (uint32_t i = 0; i < count; ++i)
        if (table.offsets[i] >= table.offsets[i+1]) return false;
    return true;
}

} // namespace

bool bind_catalog(const void *data, size_t bytes, Catalog *out) noexcept {
    if (!out || !data || bytes < sizeof(CatalogHeader) || uintptr_t(data)%alignof(uint64_t))
        return false;
    CatalogHeader h;
    __builtin_memcpy(&h, data, sizeof(h));
    if (bytes != catalog_size(h) || !h.rows) return false;

    Catalog c;
    c.rows = h.rows;
    c.features = uint32_t(h.features);
    c.partitions = uint32_t(h.partitions);
    c.datasets = uint32_t(h.datasets);
    const auto *p = reinterpret_cast<const uint64_t *>(static_cast<const char *>(data) + sizeof(h));
    c.partition_offsets = p; p += c.partitions+1;
    c.partition_bytes = p; p += c.partitions;
    c.dataset_begin = p; p += c.datasets;
    c.dataset_end = p; p += c.datasets;
    c.dataset_ids.offsets = p; p += c.datasets+1;
    c.feature_ids.offsets = p; p += c.features+1;
    c.dataset_ids.data = reinterpret_cast<const char *>(p);
    c.dataset_ids.bytes = h.dataset_id_bytes;
    c.feature_ids.data = c.dataset_ids.data + h.dataset_id_bytes;
    c.feature_ids.bytes = h.feature_id_bytes;
    if (c.partition_offsets[0] || c.partition_offsets[c.partitions] != c.rows) return false;
    for (uint32_t i = 0; i < c.partitions; ++i)
        if (c.partition_offsets[i] >= c.partition_offsets[i+1] || !c.partition_bytes[i])
            return false;
    for (uint32_t i = 0; i < c.datasets; ++i)
        if (c.dataset_begin[i] > c.dataset_end[i] || c.dataset_end[i] > c.rows
            || (i && c.dataset_begin[i] < c.dataset_end[i-1])) return false;
    if (!valid_text(c.dataset_ids, c.datasets) || !valid_text(c.feature_ids, c.features))
        return false;
    *out = c;
    return true;
}

} // namespace cellshard::serve
