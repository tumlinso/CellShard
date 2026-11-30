#include "serve_archive_fixture.hh"

#include <CellShard/io/csh5/api.cuh>

#include <string>
#include <vector>

namespace cellshard::serve {

float serve_fixture_value(uint32_t row, uint32_t feature) noexcept {
    switch (feature) {
    case 0: return row % 4 != 1 ? 1 + float(row % 8) : 0;
    case 1: return row % 3 == 0 ? 16 + float(row % 8) : 0;
    case 3: return row % 5 == 2 ? -8 + float(row % 4) : 0;
    case 4: return row % 7 == 3 ? 32 + float(row % 4) : 0;
    default: return 0;
    }
}

namespace {

struct TextColumn {
    std::vector<uint32_t> offsets{0};
    std::string text;

    void append(const std::string& value) {
        text.append(value);
        text.push_back('\0');
        offsets.push_back(uint32_t(text.size()));
    }
    dataset_text_column_view view() const {
        return {uint32_t(offsets.size() - 1), uint32_t(text.size()), offsets.data(), text.data()};
    }
};

struct FixturePart {
    ::cellerator::tensor::base::sliced_ell matrix{};
    bucketed_sliced_ell_partition bucketed{};

    ~FixturePart() { clear(&bucketed); clear(&matrix); }

    bool fill(uint32_t first, uint32_t rows) {
        const uint32_t offsets[]{0, rows}, widths[]{5};
        init(&matrix, rows, serve_fixture_cols, 0);
        if (!allocate(&matrix, 1, offsets, widths)) return false;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t slot = r * widths[0];
            for (uint32_t feature = 0; feature < serve_fixture_cols; ++feature) {
                const float value = serve_fixture_value(first + r, feature);
                const bool explicit_zero = feature == 2 && (first + r) % 11 == 4;
                if (!value && !explicit_zero) continue;
                matrix.col_idx[slot] = feature;
                matrix.val[slot++] = ::cellerator::real::store_f16_storage(explicit_zero ? -0.0f : value);
                ++matrix.nnz;
            }
        }
        return build_bucketed_sliced_ell_partition(&bucketed, &matrix, 3, nullptr) != 0;
    }
};

} // namespace

bool write_serve_archive_fixture(const char *path) {
    constexpr uint32_t boundary = serve_fixture_partition_boundary;
    constexpr uint32_t cells = serve_fixture_rows, cols = serve_fixture_cols;
    FixturePart parts[2];
    if (!parts[0].fill(0, boundary) || !parts[1].fill(boundary, cells - boundary)) return false;

    TextColumn dataset_ids, paths, barcodes, feature_ids, feature_types;
    dataset_ids.append("fixture0");
    dataset_ids.append("fixture1");
    paths.append(""); paths.append("");
    uint32_t cell_dataset[cells]{}, feature_dataset[cols]{};
    uint64_t local_row[cells]{}, local_feature[cols]{};
    uint32_t feature_map[cols * 2]{};
    for (uint32_t r = 0; r < cells; ++r) {
        barcodes.append("cell" + std::to_string(r));
        cell_dataset[r] = r >= boundary;
        local_row[r] = r < boundary ? r : r - boundary;
    }
    for (uint32_t c = 0; c < cols; ++c) {
        feature_ids.append("feature" + std::to_string(c));
        feature_types.append("gene");
        local_feature[c] = c;
        feature_map[c] = c;
        feature_map[cols + c] = c;
    }

    const uint32_t formats[]{3, 3}, axes[]{0, 0}, part_dataset[]{0, 1}, codec_ids[]{0, 0};
    const uint64_t nnz[]{parts[0].matrix.nnz, parts[1].matrix.nnz};
    const uint64_t begin[]{0, boundary}, end[]{boundary, cells}, rows[]{boundary, cells - boundary}, columns[]{cols, cols};
    const uint64_t row_offsets[]{0, boundary, cells}, feature_offsets[]{0, cols, 2 * cols};
    const uint64_t aux[]{partition_aux(&parts[0].matrix), partition_aux(&parts[1].matrix)};
    const dataset_codec_descriptor codec{0, dataset_codec_family_sliced_ell, uint32_t(::real::storage_code), 0, 16, 0};
    const dataset_dataset_table_view datasets{2, dataset_ids.view(), paths.view(), paths.view(), paths.view(), paths.view(),
                                              formats, begin, end, rows, columns, nnz};
    const dataset_provenance_view provenance{barcodes.view(), cell_dataset, local_row, feature_ids.view(), feature_ids.view(),
                                             feature_types.view(), feature_dataset, local_feature, feature_offsets, feature_map};
    const dataset_layout_view layout{cells, cols, nnz[0] + nnz[1], 2, 2, rows, nnz, axes, aux, row_offsets,
                                     part_dataset, codec_ids, row_offsets, &codec, 1};
    return create_dataset_sliced_ell_h5(path, &layout, &datasets, &provenance)
        && append_sliced_ell_partition_h5(path, 0, &parts[0].bucketed)
        && append_sliced_ell_partition_h5(path, 1, &parts[1].bucketed)
        && append_dataset_runtime_service_h5(path, nullptr);
}

} // namespace cellshard::serve
