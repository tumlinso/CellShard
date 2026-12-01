#include <CellShard/io/csh5/archive_source.hh>

#include <CellShard/io/csh5/api.cuh>

#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

namespace cellshard::serve {

// Implemented beside the existing bucketed Sliced-ELL archive decoder.
bool decode_archive_partition(void *blob, size_t bytes, uint32_t cols,
                              bucketed_sliced_ell_partition *out) noexcept;

namespace {

constexpr uint64_t partition_limit = uint64_t(512) << 20;
constexpr uint64_t catalog_limit = uint64_t(64) << 20;

bool file_stamp(int fd, SourceStamp *out) noexcept {
    struct stat file;
    if (fstat(fd, &file) || !S_ISREG(file.st_mode) || file.st_size < 0) return false;
    *out = {uint64_t(file.st_dev), uint64_t(file.st_ino), uint64_t(file.st_size),
            uint64_t(file.st_mtim.tv_sec), uint64_t(file.st_mtim.tv_nsec),
            uint64_t(file.st_ctim.tv_sec), uint64_t(file.st_ctim.tv_nsec), 0};
    return true;
}

bool same_file(const SourceStamp& a, const SourceStamp& b) noexcept {
    return a.device == b.device && a.inode == b.inode && a.bytes == b.bytes
        && a.mtime_sec == b.mtime_sec && a.mtime_nsec == b.mtime_nsec
        && a.ctime_sec == b.ctime_sec && a.ctime_nsec == b.ctime_nsec;
}

bool u64_attr(hid_t object, const char *name, uint64_t *out) noexcept {
    const hid_t attr = H5Aopen(object, name, H5P_DEFAULT);
    if (attr < 0) return false;
    const hid_t space = H5Aget_space(attr);
    const hid_t type = H5Aget_type(attr);
    const bool ok = space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR
        && type >= 0 && H5Tget_class(type) == H5T_INTEGER && H5Tget_sign(type) == H5T_SGN_NONE
        && H5Tget_size(type) <= sizeof(uint64_t)
        && H5Aread(attr, H5T_NATIVE_UINT64, out) >= 0;
    if (type >= 0) H5Tclose(type);
    if (space >= 0) H5Sclose(space);
    H5Aclose(attr);
    return ok;
}

bool string_attr_is(hid_t object, const char *name, const char *expected) noexcept {
    const hid_t attr = H5Aopen(object, name, H5P_DEFAULT);
    if (attr < 0) return false;
    const hid_t type = H5Aget_type(attr), space = H5Aget_space(attr);
    char value[64]{};
    const bool ok = space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR
        && type >= 0 && H5Tget_class(type) == H5T_STRING && H5Tis_variable_str(type) == 0
        && H5Tget_size(type) < sizeof(value) && H5Aread(attr, type, value) >= 0
        && __builtin_strcmp(value, expected) == 0;
    if (space >= 0) H5Sclose(space);
    if (type >= 0) H5Tclose(type);
    H5Aclose(attr);
    return ok;
}

hid_t open_vector(hid_t parent, const char *name, hsize_t *length) noexcept {
    const hid_t dataset = H5Dopen2(parent, name, H5P_DEFAULT);
    if (dataset < 0) return -1;
    const hid_t space = H5Dget_space(dataset);
    const bool ok = space >= 0 && H5Sget_simple_extent_ndims(space) == 1
        && H5Sget_simple_extent_dims(space, length, nullptr) == 1;
    if (space >= 0) H5Sclose(space);
    if (ok) return dataset;
    H5Dclose(dataset);
    return -1;
}

bool read_u64s(hid_t parent, const char *name, uint64_t count, uint64_t *out) noexcept {
    hsize_t length = 0;
    const hid_t dataset = open_vector(parent, name, &length);
    if (dataset < 0) return false;
    const hid_t type = H5Dget_type(dataset);
    const bool ok = type >= 0 && H5Tget_class(type) == H5T_INTEGER && H5Tget_sign(type) == H5T_SGN_NONE
        && H5Tget_size(type) <= sizeof(uint64_t)
        && length == count && (!count || H5Dread(dataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, out) >= 0);
    if (type >= 0) H5Tclose(type);
    H5Dclose(dataset);
    return ok;
}

bool text_table(hid_t file, const char *path, uint32_t count, TextTable *out) noexcept {
    const hid_t group = H5Gopen2(file, path, H5P_DEFAULT);
    if (group < 0) return false;
    uint64_t *offsets = nullptr;
    char *data = nullptr;
    hsize_t bytes = 0;
    const hid_t dataset = open_vector(group, "data", &bytes);
    const hid_t type = dataset >= 0 ? H5Dget_type(dataset) : -1;
    bool ok = false;
    if (type >= 0 && H5Tget_class(type) == H5T_INTEGER && H5Tget_size(type) == 1
        && bytes <= catalog_limit && (uint64_t(count) + 1) * sizeof(uint64_t) <= catalog_limit) {
        offsets = static_cast<uint64_t *>(malloc((size_t(count) + 1) * sizeof(uint64_t)));
        data = bytes ? static_cast<char *>(malloc(size_t(bytes))) : nullptr;
        ok = offsets && (!bytes || data) && read_u64s(group, "offsets", uint64_t(count) + 1, offsets)
            && offsets[0] == 0 && offsets[count] == bytes
            && (!bytes || H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0);
        for (uint32_t i = 0; ok && i < count; ++i) ok = offsets[i] <= offsets[i + 1] && offsets[i + 1] <= bytes;
    }
    if (type >= 0) H5Tclose(type);
    if (dataset >= 0) H5Dclose(dataset);
    H5Gclose(group);
    if (ok) *out = {count, offsets, data, uint64_t(bytes)};
    else { free(offsets); free(data); }
    return ok;
}

void clear_metadata(ArchiveMetadata *metadata) noexcept {
    free(const_cast<uint64_t *>(metadata->partition_rows));
    free(const_cast<uint64_t *>(metadata->partition_input_bytes));
    free(const_cast<uint64_t *>(metadata->partition_entries));
    free(const_cast<uint64_t *>(metadata->dataset_begin));
    free(const_cast<uint64_t *>(metadata->dataset_end));
    free(const_cast<uint64_t *>(metadata->dataset_ids.offsets));
    free(const_cast<char *>(metadata->dataset_ids.data));
    free(const_cast<uint64_t *>(metadata->feature_ids.offsets));
    free(const_cast<char *>(metadata->feature_ids.data));
    *metadata = {};
}

hid_t open_partition(hid_t file, uint32_t partition_id, hsize_t *bytes) noexcept {
    char name[64];
    snprintf(name, sizeof(name), "/payload/sliced_ell/part.%u", partition_id);
    const hid_t dataset = open_vector(file, name, bytes);
    if (dataset < 0) return -1;
    const hid_t type = H5Dget_type(dataset);
    const bool ok = type >= 0 && H5Tget_class(type) == H5T_INTEGER
        && H5Tget_sign(type) == H5T_SGN_NONE && H5Tget_size(type) == 1;
    if (type >= 0) H5Tclose(type);
    if (ok) return dataset;
    H5Dclose(dataset);
    return -1;
}

} // namespace

struct ArchiveSource::State {
    hid_t file;
    int fd;
    uint64_t rows, entries;
    uint32_t features, partitions, datasets;
    bucketed_sliced_ell_partition partition;
};

ArchiveSource::~ArchiveSource() {
    clear_metadata(&metadata_);
    free(const_cast<uint64_t *>(observation_ids_.offsets));
    free(const_cast<char *>(observation_ids_.data));
    if (!state_) return;
    clear(&state_->partition);
    H5Fclose(state_->file);
    free(state_);
}

bool ArchiveSource::open(const char *path) noexcept {
    if (state_ || !path || !*path) return false;
    const hid_t properties = H5Pcreate(H5P_FILE_ACCESS);
    if (properties < 0) return false;
    hid_t file = -1;
    if (H5Pset_fapl_sec2(properties) >= 0) {
        H5E_BEGIN_TRY { file = H5Fopen(path, H5F_ACC_RDONLY, properties); } H5E_END_TRY;
    }
    H5Pclose(properties);
    if (file < 0) return false;

    uint64_t rows = 0, cols = 0, entries = 0, partitions = 0, datasets = 0, schema = 0;
    void *handle = nullptr;
    SourceStamp stamp{};
    bool ok = H5Fget_vfd_handle(file, H5P_DEFAULT, &handle) >= 0 && handle
        && file_stamp(*static_cast<const int *>(handle), &stamp)
        && string_attr_is(file, "cellshard_magic", "CSH5S1")
        && u64_attr(file, "schema_version", &schema) && schema == dataset_h5_schema_version
        && string_attr_is(file, "matrix_format", "sliced_ell")
        && string_attr_is(file, "payload_layout", "optimized_bucketed_sliced_ell")
        && u64_attr(file, "rows", &rows) && u64_attr(file, "cols", &cols)
        && u64_attr(file, "nnz", &entries)
        && u64_attr(file, "num_partitions", &partitions) && u64_attr(file, "num_datasets", &datasets)
        && cols && cols <= UINT32_MAX && partitions <= UINT32_MAX && datasets <= UINT32_MAX;
    if (ok && H5Lexists(file, "/runtime_service", H5P_DEFAULT) > 0) {
        const hid_t runtime = H5Gopen2(file, "/runtime_service", H5P_DEFAULT);
        ok = runtime >= 0;
        if (ok && H5Aexists(runtime, "canonical_generation") > 0)
            ok = u64_attr(runtime, "canonical_generation", &stamp.generation);
        if (runtime >= 0) H5Gclose(runtime);
    }
    SourceStamp current{};
    if (ok && file_stamp(*static_cast<const int *>(handle), &current) && same_file(stamp, current))
        state_ = static_cast<State *>(calloc(1, sizeof(State)));
    if (!state_) { H5Fclose(file); return false; }
    state_->file = file;
    state_->fd = *static_cast<const int *>(handle);
    state_->rows = rows;
    state_->entries = entries;
    state_->features = uint32_t(cols);
    state_->partitions = uint32_t(partitions);
    state_->datasets = uint32_t(datasets);
    stamp_ = stamp;
    return true;
}

bool ArchiveSource::unchanged() const noexcept {
    SourceStamp current{};
    return state_ && file_stamp(state_->fd, &current) && same_file(current, stamp_);
}

bool ArchiveSource::read_metadata() noexcept {
    return read_metadata_impl(true);
}

bool ArchiveSource::read_numeric_metadata() noexcept {
    return read_metadata_impl(false);
}

bool ArchiveSource::read_metadata_impl(bool need_labels) noexcept {
    if (!unchanged()) return false;
    if (metadata_.partition_rows && (!need_labels || metadata_.dataset_ids.offsets)) return true;
    const uint32_t partitions = state_->partitions, datasets = need_labels ? state_->datasets : 0;
    const uint64_t bytes = (uint64_t(partitions) * 3 + 1 + uint64_t(datasets) * 2) * sizeof(uint64_t);
    if (bytes > catalog_limit) return false;
    auto *rows = static_cast<uint64_t *>(malloc((size_t(partitions) + 1) * sizeof(uint64_t)));
    auto *sizes = partitions ? static_cast<uint64_t *>(malloc(size_t(partitions) * sizeof(uint64_t))) : nullptr;
    auto *entries = partitions ? static_cast<uint64_t *>(malloc(size_t(partitions) * sizeof(uint64_t))) : nullptr;
    auto *begin = datasets ? static_cast<uint64_t *>(malloc(size_t(datasets) * sizeof(uint64_t))) : nullptr;
    auto *end = datasets ? static_cast<uint64_t *>(malloc(size_t(datasets) * sizeof(uint64_t))) : nullptr;
    ArchiveMetadata out{state_->rows, state_->features, partitions, datasets, rows, sizes, begin, end,
                        {}, {}, state_->entries, entries};
    bool ok = rows && (!partitions || (sizes && entries)) && (!datasets || (begin && end))
        && read_u64s(state_->file, "/matrix/partition_row_offsets", uint64_t(partitions) + 1, rows)
        && rows[0] == 0 && rows[partitions] == state_->rows
        && (!partitions || read_u64s(state_->file, "/matrix/partition_nnz", partitions, entries))
        && (!datasets || (read_u64s(state_->file, "/datasets/row_begin", datasets, begin)
                          && read_u64s(state_->file, "/datasets/row_end", datasets, end)
                          && text_table(state_->file, "/datasets/dataset_ids", datasets, &out.dataset_ids)));
    if (ok && need_labels) ok = text_table(state_->file, "/provenance/feature_ids", state_->features, &out.feature_ids);
    if (ok && !need_labels) {
        H5E_BEGIN_TRY {
            if (H5Lexists(state_->file, "/provenance/feature_ids", H5P_DEFAULT) > 0)
                text_table(state_->file, "/provenance/feature_ids", state_->features, &out.feature_ids);
        } H5E_END_TRY;
    }
    if (ok && need_labels && !datasets) {
        auto *offset = static_cast<uint64_t *>(calloc(1, sizeof(uint64_t)));
        out.dataset_ids.offsets = offset;
        ok = offset != nullptr;
    }
    for (uint32_t i = 0; ok && i < datasets; ++i) ok = begin[i] <= end[i] && end[i] <= state_->rows;
    for (uint32_t i = 0; ok && i < partitions; ++i) {
        hsize_t length = 0;
        const hid_t d = open_partition(state_->file, i, &length);
        ok = d >= 0 && length && rows[i] < rows[i + 1] && rows[i + 1] - rows[i] <= UINT32_MAX;
        if (d >= 0) H5Dclose(d);
        sizes[i] = length;
    }
    if (ok && unchanged()) {
        clear_metadata(&metadata_);
        metadata_ = out;
        return true;
    }
    clear_metadata(&out);
    return false;
}

bool ArchiveSource::read_observation_ids() noexcept {
    if (!unchanged() || state_->rows > UINT32_MAX) return false;
    if (observation_ids_.offsets) return true;
    bool ok = false;
    H5E_BEGIN_TRY {
        if (H5Lexists(state_->file, "/provenance/global_barcodes", H5P_DEFAULT) > 0)
            ok = text_table(state_->file, "/provenance/global_barcodes", uint32_t(state_->rows), &observation_ids_);
    } H5E_END_TRY;
    return ok && unchanged();
}

size_t ArchiveSource::partition_workspace(uint64_t bytes) noexcept {
    if (!bytes || bytes > partition_limit) return 0;
    const size_t blob = (size_t(bytes) + alignof(size_t) - 1) / alignof(size_t) * alignof(size_t);
    return blob + size_t(bytes/29)*sizeof(size_t);
}

bool ArchiveSource::independent_workers() noexcept {
    hbool_t enabled = false;
    return H5is_library_threadsafe(&enabled) >= 0 && enabled;
}

bool ArchiveSource::read_partition_into(uint32_t partition_id, void *workspace, size_t capacity,
                                        ArchivePartition *out, uint64_t *read_bytes) const noexcept {
    if (read_bytes) *read_bytes = 0;
    if (!out || !workspace || uintptr_t(workspace) % alignof(size_t) || !unchanged() ||
        partition_id >= metadata_.partition_count) return false;
    hsize_t bytes = 0;
    const hid_t dataset = open_partition(state_->file, partition_id, &bytes);
    if (dataset < 0) return false;
    const size_t required = partition_workspace(bytes);
    const bool read = required && required <= capacity && bytes == metadata_.partition_input_bytes[partition_id] &&
        H5Dread(dataset, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, workspace) >= 0;
    H5Dclose(dataset);
    if (!read) return false;
    if (read_bytes) *read_bytes = bytes;
    auto *positions = reinterpret_cast<size_t *>(static_cast<unsigned char *>(workspace) +
        (size_t(bytes) + alignof(size_t) - 1) / alignof(size_t) * alignof(size_t));
    ArchivePartition next;
    if (!next.bind(workspace, size_t(bytes), state_->features, positions) ||
        next.rows() != metadata_.partition_rows[partition_id+1] - metadata_.partition_rows[partition_id] ||
        !unchanged()) return false;
    *out = next;
    return true;
}

bool ArchiveSource::load_partition(uint32_t partition_id, uint64_t *read_bytes) noexcept {
    release_partition();
    if (read_bytes) *read_bytes = 0;
    if (!unchanged() || partition_id >= state_->partitions) return false;
    hsize_t bytes = 0;
    const hid_t dataset = open_partition(state_->file, partition_id, &bytes);
    if (dataset < 0) return false;
    void *blob = bytes && bytes <= partition_limit ? malloc(size_t(bytes)) : nullptr;
    const bool read = blob && H5Dread(dataset, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, blob) >= 0;
    H5Dclose(dataset);
    if (read && read_bytes) *read_bytes = bytes;
    const bool ok = read && decode_archive_partition(blob, size_t(bytes), state_->features, &state_->partition)
        && unchanged();
    free(blob);
    if (!ok) release_partition();
    return ok;
}

uint32_t ArchiveSource::partition_rows() const noexcept { return state_ ? state_->partition.rows : 0; }
uint32_t ArchiveSource::partition_features() const noexcept { return state_ ? state_->partition.cols : 0; }

bool ArchiveSource::row(uint32_t canonical_row, ArchiveRow *out) const noexcept {
    if (!out || !state_ || canonical_row >= state_->partition.rows) return false;
    const auto &part = state_->partition;
    const uint32_t exec_row = part.canonical_to_exec_rows[canonical_row];
    uint32_t lo = 0, hi = part.segment_count;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (exec_row < part.segment_row_offsets[mid]) hi = mid;
        else lo = mid;
    }
    const auto &segment = part.segments[lo];
    const uint32_t width = segment.slice_widths[0];
    const size_t first = size_t(exec_row - part.segment_row_offsets[lo]) * width;
    *out = width ? ArchiveRow{segment.col_idx + first, segment.val + first, width} : ArchiveRow{};
    return true;
}

void ArchiveSource::release_partition() noexcept {
    if (state_) clear(&state_->partition);
}

} // namespace cellshard::serve
