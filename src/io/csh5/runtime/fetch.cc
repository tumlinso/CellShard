#include <CellShard/io/csh5/archive_source.hh>

#include "shared.hh"

int fetch_dataset_blocked_ell_h5_partition(sharded<::cellerator::tensor::base::blocked_ell> *m,
                                           const shard_storage *s,
                                           unsigned long partition_id) {
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    const unsigned long shard_id = state != 0 && state->partition_shard_ids != 0
        ? (unsigned long) state->partition_shard_ids[partition_id]
        : 0ul;
    if (m == 0 || storage == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    if (ensure_cspack_ready(storage, state, shard_id)) {
        return load_blocked_ell_part_from_cspack(m, state, partition_id);
    }
    if (!shard_storage_has_capability(storage, shard_storage_cap_canonical_read) || !open_dataset_h5_backend(storage)) return 0;
    if (blocked_ell_uses_execution_payload(state)) return load_blocked_ell_part_from_optimized_shard(m, state, partition_id);
    return load_or_materialize_blocked_ell_parts(m, state, shard_id, partition_id, partition_id + 1u, 1, 0, 0);
}

int fetch_dataset_blocked_ell_h5_shard(sharded<::cellerator::tensor::base::blocked_ell> *m,
                                       const shard_storage *s,
                                       unsigned long shard_id) {
    unsigned long begin = 0ul;
    unsigned long end = 0ul;
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    if (m == 0 || storage == 0 || state == 0 || shard_id >= m->num_shards) return 0;
    begin = first_partition_in_shard(m, shard_id);
    end = last_partition_in_shard(m, shard_id);
    if (ensure_cspack_ready(storage, state, shard_id)) {
        for (unsigned long i = begin; i < end; ++i) {
            if (!load_blocked_ell_part_from_cspack(m, state, i)) return 0;
        }
        return 1;
    }
    if (!shard_storage_has_capability(storage, shard_storage_cap_canonical_read) || !open_dataset_h5_backend(storage)) return 0;
    if (blocked_ell_uses_execution_payload(state)) {
        for (unsigned long i = begin; i < end; ++i) {
            if (!load_blocked_ell_part_from_optimized_shard(m, state, i)) return 0;
        }
        return 1;
    }
    if (!load_or_materialize_blocked_ell_parts(m, state, shard_id, begin, end, 1, 0, 0)) return 0;
    for (unsigned long i = begin; i < end; ++i) {
        if (m->parts[i] == nullptr) return 0;
    }
    return 1;
}

#if CELLSHARD_ENABLE_CELLERATOR_QUANTIZED
int fetch_dataset_quantized_blocked_ell_h5_partition(sharded<sparse::quantized_blocked_ell> *m,
                                                     const shard_storage *s,
                                                     unsigned long partition_id) {
    return fetch_cached_partition_common(m, s, partition_id, load_quantized_blocked_ell_part_from_cspack);
}

int fetch_dataset_quantized_blocked_ell_h5_shard(sharded<sparse::quantized_blocked_ell> *m,
                                                 const shard_storage *s,
                                                 unsigned long shard_id) {
    return fetch_cached_shard_common(m, s, shard_id, load_quantized_blocked_ell_part_from_cspack);
}
#endif

int fetch_dataset_sliced_ell_h5_partition(sharded<::cellerator::tensor::base::sliced_ell> *m,
                                          const shard_storage *s,
                                          unsigned long partition_id) {
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    const unsigned long shard_id = state != 0 && state->partition_shard_ids != 0
        ? (unsigned long) state->partition_shard_ids[partition_id]
        : 0ul;
    if (m == 0 || storage == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    if (!ensure_cspack_ready(storage, state, shard_id)) return 0;
    return load_sliced_ell_part_from_cspack(m, state, partition_id);
}

int fetch_dataset_sliced_ell_h5_shard(sharded<::cellerator::tensor::base::sliced_ell> *m,
                                      const shard_storage *s,
                                      unsigned long shard_id) {
    const unsigned long begin = first_partition_in_shard(m, shard_id);
    const unsigned long end = last_partition_in_shard(m, shard_id);
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    if (m == 0 || storage == 0 || state == 0 || shard_id >= m->num_shards) return 0;
    if (!ensure_cspack_ready(storage, state, shard_id)) return 0;
    for (unsigned long i = begin; i < end; ++i) {
        if (!load_sliced_ell_part_from_cspack(m, state, i)) return 0;
    }
    return 1;
}

int fetch_dataset_dense_h5_partition(sharded<::cellshard::dense> *m,
                                     const shard_storage *s,
                                     unsigned long partition_id) {
    return fetch_cached_partition_common(m, s, partition_id, load_dense_part_from_cspack);
}

int fetch_dataset_dense_h5_shard(sharded<::cellshard::dense> *m,
                                 const shard_storage *s,
                                 unsigned long shard_id) {
    return fetch_cached_shard_common(m, s, shard_id, load_dense_part_from_cspack);
}

#if CELLSHARD_ENABLE_CUDA
int acquire_dataset_sliced_ell_h5_bucketed_partition_device(dataset_sliced_bucketed_device_partition_view *out,
                                                            const sharded<::cellerator::tensor::base::sliced_ell> *m,
                                                            const shard_storage *s,
                                                            unsigned long partition_id,
                                                            int device_id,
                                                            std::uint64_t cache_budget_bytes) {
    dataset_runtime_service_view runtime_service{};
    bucketed_sliced_ell_partition fetched;
    device::partition_record<::cellerator::tensor::base::sliced_ell> *uploaded_segments = 0;
    std::uint64_t expected_bytes = 0u;
    std::uint64_t uploaded_bytes = 0u;
    sliced_execution_device_cache_state *state = 0;
    std::lock_guard<std::mutex> lock(sliced_execution_device_caches_mutex());

    init(&runtime_service);
    init(&fetched);
    if (out == 0 || m == 0 || s == 0 || s->source_path == 0 || partition_id >= m->num_partitions) return 0;
    init(out);
    if (!get_dataset_h5_runtime_service(s, &runtime_service)) return 0;

    state = find_sliced_execution_device_cache(s->source_path, device_id);
    if (state == 0) {
        sliced_execution_device_cache_state fresh;
        fresh.source_path = s->source_path;
        fresh.device_id = device_id;
        sliced_execution_device_caches().push_back(std::move(fresh));
        state = &sliced_execution_device_caches().back();
    }

    state->byte_budget = cache_budget_bytes != 0u
        ? cache_budget_bytes
        : default_sliced_execution_device_cache_budget(device_id);
    if (!reserve_sliced_execution_device_cache_capacity(state, (std::size_t) m->num_partitions)) return 0;

    if (state->execution_plan_generation != runtime_service.execution_plan_generation
        || state->pack_generation != runtime_service.pack_generation
        || state->service_epoch != runtime_service.service_epoch) {
        clear_sliced_execution_device_cache_state(state);
        if (!reserve_sliced_execution_device_cache_capacity(state, (std::size_t) m->num_partitions)) return 0;
        state->execution_plan_generation = runtime_service.execution_plan_generation;
        state->pack_generation = runtime_service.pack_generation;
        state->service_epoch = runtime_service.service_epoch;
    }

    {
        sliced_execution_device_cache_entry &entry = state->entries[(std::size_t) partition_id];
        if (entry.valid) {
            entry.last_use_tick = ++state->use_tick;
            out->partition_id = partition_id;
            out->segment_count = entry.host_partition.segment_count;
            out->host_partition = &entry.host_partition;
            out->device_segments = entry.device_segments;
            out->resident_bytes = entry.resident_bytes;
            out->execution_plan_generation = state->execution_plan_generation;
            out->pack_generation = state->pack_generation;
            out->service_epoch = state->service_epoch;
            return 1;
        }
    }

    if (!fetch_dataset_sliced_ell_h5_bucketed_partition(&fetched, m, s, partition_id)) return 0;
    expected_bytes = bucketed_sliced_device_bytes(&fetched);
    while (state->byte_budget != 0u
           && state->resident_bytes != 0u
           && state->resident_bytes + expected_bytes > state->byte_budget) {
        if (!evict_one_sliced_execution_device_cache_entry(state, partition_id)) break;
    }

    uploaded_segments = fetched.segment_count != 0u
        ? (device::partition_record<::cellerator::tensor::base::sliced_ell> *) std::calloc((std::size_t) fetched.segment_count,
                                                                        sizeof(device::partition_record<::cellerator::tensor::base::sliced_ell>))
        : 0;
    if (fetched.segment_count != 0u && uploaded_segments == 0) goto fail;
    if (cudaSetDevice(device_id) != cudaSuccess) goto fail;
    for (std::uint32_t segment = 0u; segment < fetched.segment_count; ++segment) {
        if (device::upload(fetched.segments + segment, uploaded_segments + segment) != cudaSuccess) goto fail;
        uploaded_bytes += (std::uint64_t) uploaded_segments[segment].allocation_bytes;
    }

    {
        sliced_execution_device_cache_entry &entry = state->entries[(std::size_t) partition_id];
        if (entry.valid) state->resident_bytes -= entry.resident_bytes;
        clear_sliced_execution_device_cache_entry(&entry, state->device_id);
        entry.host_partition = fetched;
        init(&fetched);
        entry.device_segments = uploaded_segments;
        uploaded_segments = 0;
        entry.resident_bytes = uploaded_bytes != 0u ? uploaded_bytes : expected_bytes;
        entry.last_use_tick = ++state->use_tick;
        entry.valid = 1;
        state->resident_bytes += entry.resident_bytes;

        out->partition_id = partition_id;
        out->segment_count = entry.host_partition.segment_count;
        out->host_partition = &entry.host_partition;
        out->device_segments = entry.device_segments;
        out->resident_bytes = entry.resident_bytes;
        out->execution_plan_generation = state->execution_plan_generation;
        out->pack_generation = state->pack_generation;
        out->service_epoch = state->service_epoch;
    }
    return 1;

fail:
    if (uploaded_segments != 0) {
        (void) cudaSetDevice(device_id >= 0 ? device_id : 0);
        for (std::uint32_t segment = 0u; segment < fetched.segment_count; ++segment) {
            (void) device::release(uploaded_segments + segment);
        }
    }
    std::free(uploaded_segments);
    clear(&fetched);
    return 0;
}

int release_dataset_sliced_ell_h5_bucketed_partition_device(dataset_sliced_bucketed_device_partition_view *view) {
    if (view == 0) return 0;
    init(view);
    return 1;
}

int clear_dataset_sliced_ell_h5_bucketed_device_cache(const char *source_path,
                                                      int device_id) {
    std::lock_guard<std::mutex> lock(sliced_execution_device_caches_mutex());
    if (source_path == 0) return 0;
    if (sliced_execution_device_cache_state *state = find_sliced_execution_device_cache(source_path, device_id)) {
        clear_sliced_execution_device_cache_state(state);
        return 1;
    }
    return 0;
}

int clear_all_dataset_sliced_ell_h5_bucketed_device_caches() {
    std::lock_guard<std::mutex> lock(sliced_execution_device_caches_mutex());
    std::vector<sliced_execution_device_cache_state> &caches = sliced_execution_device_caches();
    for (std::size_t i = 0u; i < caches.size(); ++i) clear_sliced_execution_device_cache_state(&caches[i]);
    return 1;
}
#endif

int prefetch_dataset_blocked_ell_h5_partition_cache(const sharded<::cellerator::tensor::base::blocked_ell> *m,
                                                    shard_storage *s,
                                                    unsigned long partition_id) {
    dataset_h5_state *state = dataset_h5_state_from_storage(s);
    const unsigned long shard_id = state != 0 && state->partition_shard_ids != 0
        ? (unsigned long) state->partition_shard_ids[partition_id]
        : 0ul;
    if (m == 0 || s == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    return ensure_cspack_ready(s, state, shard_id);
}

int prefetch_dataset_blocked_ell_h5_shard_cache(const sharded<::cellerator::tensor::base::blocked_ell> *m,
                                                shard_storage *s,
                                                unsigned long shard_id) {
    dataset_h5_state *state = dataset_h5_state_from_storage(s);
    if (m == 0 || s == 0 || state == 0 || shard_id >= m->num_shards) return 0;
    return ensure_cspack_ready(s, state, shard_id);
}

#if CELLSHARD_ENABLE_CELLERATOR_QUANTIZED
int prefetch_dataset_quantized_blocked_ell_h5_partition_cache(const sharded<sparse::quantized_blocked_ell> *m,
                                                              shard_storage *s,
                                                              unsigned long partition_id) {
    return prefetch_partition_cache_common(m, s, partition_id);
}

int prefetch_dataset_quantized_blocked_ell_h5_shard_cache(const sharded<sparse::quantized_blocked_ell> *m,
                                                          shard_storage *s,
                                                          unsigned long shard_id) {
    return prefetch_shard_cache_common(m, s, shard_id);
}
#endif

int prefetch_dataset_sliced_ell_h5_partition_cache(const sharded<::cellerator::tensor::base::sliced_ell> *m,
                                                   shard_storage *s,
                                                   unsigned long partition_id) {
    dataset_h5_state *state = dataset_h5_state_from_storage(s);
    const unsigned long shard_id = state != 0 && state->partition_shard_ids != 0
        ? (unsigned long) state->partition_shard_ids[partition_id]
        : 0ul;
    if (m == 0 || s == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    return ensure_cspack_ready(s, state, shard_id);
}

int prefetch_dataset_sliced_ell_h5_shard_cache(const sharded<::cellerator::tensor::base::sliced_ell> *m,
                                               shard_storage *s,
                                               unsigned long shard_id) {
    dataset_h5_state *state = dataset_h5_state_from_storage(s);
    if (m == 0 || s == 0 || state == 0 || shard_id >= m->num_shards) return 0;
    return ensure_cspack_ready(s, state, shard_id);
}

int prefetch_dataset_dense_h5_partition_cache(const sharded<::cellshard::dense> *m,
                                              shard_storage *s,
                                              unsigned long partition_id) {
    return prefetch_partition_cache_common(m, s, partition_id);
}

int prefetch_dataset_dense_h5_shard_cache(const sharded<::cellshard::dense> *m,
                                          shard_storage *s,
                                          unsigned long shard_id) {
    return prefetch_shard_cache_common(m, s, shard_id);
}

int fetch_dataset_sliced_ell_h5_bucketed_partition(bucketed_sliced_ell_partition *out,
                                                   const sharded<::cellerator::tensor::base::sliced_ell> *m,
                                                   const shard_storage *s,
                                                   unsigned long partition_id) {
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    unsigned long shard_id = 0ul;

    if (out == 0 || m == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    shard_id = (unsigned long) state->partition_shard_ids[partition_id];
    if (!ensure_cspack_ready(storage, state, shard_id)) return 0;
    if (load_sliced_bucketed_partition_from_cspack(state, shard_id, partition_id, out)) return 1;
    if (!shard_storage_has_capability(storage, shard_storage_cap_canonical_read)) return 0;
    return load_bucketed_sliced_ell_partition_payload(state, partition_id, out);
}

int fetch_dataset_blocked_ell_h5_pack_partition(bucketed_blocked_ell_partition *out,
                                                     const sharded<::cellerator::tensor::base::blocked_ell> *m,
                                                     const shard_storage *s,
                                                     unsigned long partition_id) {
    shard_storage *storage = const_cast<shard_storage *>(s);
    dataset_h5_state *state = dataset_h5_state_from_storage(storage);
    unsigned long shard_id = 0ul;

    if (out == 0 || m == 0 || state == 0 || partition_id >= m->num_partitions) return 0;
    shard_id = (unsigned long) state->partition_shard_ids[partition_id];
    if (!ensure_cspack_ready(storage, state, shard_id)) return 0;
    if (load_blocked_pack_partition_from_cspack(state, shard_id, partition_id, out)) return 1;
    if (!shard_storage_has_capability(storage, shard_storage_cap_materialize_pack | shard_storage_cap_canonical_read)) {
        return 0;
    }
    if (blocked_ell_uses_execution_payload(state)) {
        const std::uint64_t begin = state->shard_part_begin[shard_id];
        const std::uint64_t local_partition = partition_id - begin;
        if (!open_dataset_h5_backend(storage) || !load_optimized_blocked_ell_shard_payload(state, shard_id)) return 0;
        if (local_partition >= state->loaded_optimized_shard.partition_count) return 0;
        return clone_bucketed_partition(out, state->loaded_optimized_shard.partitions + local_partition);
    }
    if (!fetch_dataset_blocked_ell_h5_partition(const_cast<sharded<::cellerator::tensor::base::blocked_ell> *>(m), storage, partition_id)) return 0;
    return build_bucketed_execution_partition(out,
                                              m->parts[partition_id],
                                              state->partition_blocked_ell_bucket_counts != 0
                                                  ? state->partition_blocked_ell_bucket_counts[partition_id]
                                                  : 1u,
                                              0);
}

int build_bucketed_blocked_ell_partition(bucketed_blocked_ell_partition *out,
                                         const ::cellerator::tensor::base::blocked_ell *part,
                                         std::uint32_t requested_bucket_count,
                                         std::uint64_t *bucketed_bytes_out) {
    return build_bucketed_execution_partition(out, part, requested_bucket_count, bucketed_bytes_out);
}

int build_bucketed_sliced_ell_partition(bucketed_sliced_ell_partition *out,
                                        const ::cellerator::tensor::base::sliced_ell *part,
                                        std::uint32_t requested_bucket_count,
                                        std::uint64_t *bucketed_bytes_out) {
    return build_bucketed_sliced_execution_partition(out, part, requested_bucket_count, bucketed_bytes_out);
}

int choose_bucket_count_for_sliced_ell_partition(const ::cellerator::tensor::base::sliced_ell *part,
                                                 std::uint32_t *bucket_count_out,
                                                 std::uint64_t *bucketed_bytes_out) {
    return choose_bucket_count_for_sliced_part(part, bucket_count_out, bucketed_bytes_out);
}

namespace serve {
namespace {

uint32_t blob_u32(const unsigned char *p) noexcept {
    uint32_t value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

bool partition_blob_fits(const unsigned char *data, size_t bytes, uint32_t cols,
                         size_t *positions = nullptr) noexcept {
    static_assert(sizeof(::real::storage_t) == 2 && sizeof(types::idx_t) == 4);
    if (bytes < 20) return false;
    const uint32_t rows = blob_u32(data), segments = blob_u32(data + 12);
    const uint32_t slices = blob_u32(data + 16);
    if (!rows || blob_u32(data + 4) != cols || !segments || segments > rows || !slices || slices > rows) return false;
    const uint64_t tables = uint64_t(4) * (uint64_t(segments) + 2 * uint64_t(rows) + 2 * uint64_t(slices) + 2);
    if (tables > bytes - 20) return false;
    const auto *segment_offsets = data + 20;
    const auto *to_canonical = segment_offsets + 4 * (size_t(segments) + 1);
    const auto *from_canonical = to_canonical + 4 * size_t(rows);
    const auto *slice_offsets = from_canonical + 4 * size_t(rows);
    if (blob_u32(segment_offsets) || blob_u32(segment_offsets + 4 * size_t(segments)) != rows
        || blob_u32(slice_offsets) || blob_u32(slice_offsets + 4 * size_t(slices)) != rows) return false;
    for (uint32_t s = 0; s < slices; ++s)
        if (blob_u32(slice_offsets + 4 * size_t(s)) >= blob_u32(slice_offsets + 4 * (size_t(s) + 1))) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t canonical = blob_u32(to_canonical + 4 * size_t(r));
        if (canonical >= rows || blob_u32(from_canonical + 4 * size_t(canonical)) != r) return false;
    }

    // A bucket stores one Sliced-ELL slice. Validate its extent before the
    // legacy decoder allocates arrays from its stored dimensions.
    size_t at = 20 + size_t(tables);
    for (uint32_t s = 0; s < segments; ++s) {
        const uint32_t first = blob_u32(segment_offsets + 4 * size_t(s));
        const uint32_t end = blob_u32(segment_offsets + 4 * (size_t(s) + 1));
        if (first >= end || end > rows || bytes - at < 29) return false;
        const auto *seg = data + at;
        if (*seg != disk_format_sliced_ell || blob_u32(seg + 1) != end - first || blob_u32(seg + 5) != cols
            || blob_u32(seg + 13) != 1 || blob_u32(seg + 17) || blob_u32(seg + 21) != end - first) return false;
        const uint64_t slots = uint64_t(end - first) * blob_u32(seg + 25);
        if (slots < blob_u32(seg + 9) || slots > (bytes - at - 29) / 6) return false;
        if (positions) positions[s] = at;
        at += 29 + 6 * size_t(slots);
    }
    return at == bytes;
}

} // namespace

bool ArchivePartition::bind(const void *blob, size_t bytes, uint32_t features,
                            size_t *positions) noexcept {
    const auto *data = static_cast<const unsigned char *>(blob);
    if (!partition_blob_fits(data, bytes, features, positions)) return false;
    const uint32_t rows = blob_u32(data), segments = blob_u32(data + 12);
    blob_ = data;
    segment_rows_ = data + 20;
    canonical_to_exec_ = segment_rows_ + 4*(size_t(segments) + 1 + rows);
    segment_positions_ = positions;
    rows_ = rows;
    segments_ = segments;
    return true;
}

bool ArchivePartition::row(uint32_t canonical, ArchiveRowBytes *out) const noexcept {
    if (!out || canonical >= rows_) return false;
    const uint32_t physical = blob_u32(canonical_to_exec_ + 4*size_t(canonical));
    uint32_t lo = 0, hi = segments_;
    while (hi-lo > 1) {
        const uint32_t mid = lo + (hi-lo)/2;
        if (physical < blob_u32(segment_rows_ + 4*size_t(mid))) hi = mid;
        else lo = mid;
    }
    const auto *seg = blob_ + segment_positions_[lo];
    const uint32_t width = blob_u32(seg + 25);
    const size_t slot = size_t(physical - blob_u32(segment_rows_ + 4*size_t(lo)))*width;
    const size_t slots = size_t(blob_u32(seg + 1))*width;
    *out = {seg + 29 + slot*4, seg + 29 + slots*4 + slot*2, width};
    return true;
}

bool ArchivePartition::validate_entries(uint32_t features, uint64_t *entries) const noexcept {
    if (!entries || !blob_ || blob_u32(blob_ + 4) != features) return false;
    uint64_t total = 0;
    for (uint32_t s = 0; s < segments_; ++s) {
        const auto *segment = blob_ + segment_positions_[s];
        const size_t slots = size_t(blob_u32(segment + 1))*blob_u32(segment + 25);
        const auto *indices = segment + 29;
        uint64_t count = 0;
        for (size_t j = 0; j < slots; ++j) {
            const auto idx = blob_u32(indices + 4*j);
            if (idx == ::cellerator::tensor::base::sliced_ell_invalid_col) continue;
            if (idx >= features) return false;
            ++count;
        }
        if (count != blob_u32(segment + 9)) return false;
        total += count;
    }
    if (total != blob_u32(blob_ + 8)) return false;
    *entries = total;
    return true;
}

bool decode_archive_partition(void *blob, size_t bytes, uint32_t cols,
                              bucketed_sliced_ell_partition *out) noexcept {
    if (!partition_blob_fits(static_cast<const unsigned char *>(blob), bytes, cols)) return false;
    FILE *fp = fmemopen(blob, bytes, "rb");
    if (!fp) return false;
    const bool ok = load_sliced_execution_partition_blob(fp, out) != 0;
    fclose(fp);
    return ok;
}

} // namespace serve
} // namespace cellshard
