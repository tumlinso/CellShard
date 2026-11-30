#include <CellShard/io/cshard.hh>

#if CELLSHARD_BUILD_SERVE_APP
#include "../serve/service_main.hh"
#endif
#if CELLSHARD_BUILD_RDS_SERVE_APP
#include "../serve/rds_main.hh"
#endif
#if CELLSHARD_BUILD_PRELOADED_SERVE_APP
#include "../serve/preloaded_server.hh"
#endif

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

#if defined(CELLSHARD_IMPORT_CELLERATOR)
import cellerator;
#else
#include <Cellerator/tensor/base/compressed.hh>
#endif

namespace csc = ::cellshard::cshard;

#if CELLSHARD_BUILD_INGEST_APP
int cellshard_ingest_mtx_series_main(int argc, char **argv);
#endif

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage:\n"
#if CELLSHARD_BUILD_SERVE_APP
                 "  cellshard serve --source FILE --extent-file FILE --socket PATH [--extent-budget-mib N]\n"
#endif
#if CELLSHARD_BUILD_RDS_SERVE_APP
                 "  cellshard serve --manifest TSV --cache-dir DIR --socket PATH [--lookahead N] [--extent-cache-mib N] [--checkpoint-mib N] [--full-index-first]\n"
#endif
#if CELLSHARD_BUILD_PRELOADED_SERVE_APP
                 "  cellshard serve-preloaded (--source FILE | --mex DIR) --socket PATH --budget-mib N [--index FILE] [--matrix NAME] [--major rows|columns]\n"
#endif
                 "  cellshard ingest mtx-series (--manifest path.tsv | --root dir) --out dataset.csh5\n"
                 "  cellshard cshard inspect <dataset.cshard>\n"
                 "  cellshard cshard validate <dataset.cshard>\n"
                 "  cellshard cshard read-rows <dataset.cshard> --start N --count N\n"
                 "  cellshard cshard convert <input.csh5> --out <output.cshard>\n");
}

bool parse_u64(const char *text, std::uint64_t *out) {
    char *end = nullptr;
    unsigned long long value = 0u;
    if (text == nullptr || out == nullptr) return false;
    value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') return false;
    *out = (std::uint64_t) value;
    return true;
}

std::string require_option(int argc, char **argv, const char *name) {
    for (int i = 0; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == name) return argv[i + 1];
    }
    throw std::runtime_error(std::string("missing required option ") + name);
}

int cshard_main(int argc, char **argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const std::string command = argv[1];
    if (command == "inspect") {
        csc::cshard_file file = csc::cshard_file::open(argv[2]);
        const csc::description desc = file.describe();
        std::printf("path: %s\n", desc.path.c_str());
        std::printf("version: %u.%u\n", desc.version_major, desc.version_minor);
        std::printf("shape: %llu x %llu\n", (unsigned long long) desc.rows, (unsigned long long) desc.cols);
        std::printf("nnz: %llu\n", (unsigned long long) desc.nnz);
        std::printf("partitions: %llu\n", (unsigned long long) desc.partitions);
        std::printf("canonical_layout: %s\n", desc.canonical_layout.c_str());
        std::printf("feature_order_hash: %llu\n", (unsigned long long) desc.feature_order_hash);
        std::printf("pack_manifest: %s\n", desc.has_pack_manifest ? "yes" : "no");
        return 0;
    }
    if (command == "validate") {
        std::string error;
        if (!csc::cshard_file::validate(argv[2], &error)) {
            std::fprintf(stderr, "invalid: %s\n", error.c_str());
            return 1;
        }
        std::printf("valid\n");
        return 0;
    }
    if (command == "read-rows") {
        std::uint64_t start = 0u, count = 0u;
        const std::string start_text = require_option(argc - 2, argv + 2, "--start");
        const std::string count_text = require_option(argc - 2, argv + 2, "--count");
        if (!parse_u64(start_text.c_str(), &start) || !parse_u64(count_text.c_str(), &count)) {
            throw std::runtime_error("--start and --count must be unsigned integers");
        }
        csc::cshard_file file = csc::cshard_file::open(argv[2]);
        const auto csr = file.read_rows(start, count);
        using namespace ::cellerator::tensor::base;
        const CompressedView<std::int64_t, const float> view{
            {csr.rows, csr.cols, csr.data.size(), CompressedAxis::row, csr.indptr.data(),
             csr.indices.data()}, csr.data.data()};
        const auto &structure = view.structure;
        std::printf("rows: %llu\n", (unsigned long long) structure.rows);
        std::printf("cols: %llu\n", (unsigned long long) structure.cols);
        std::printf("nnz: %llu\n", (unsigned long long) structure.nnz);
        std::printf("indptr:");
        for (std::size_t i = 0; i < csr.indptr.size(); ++i)
            std::printf(" %lld", (long long) structure.major_ptr[i]);
        std::printf("\nindices:");
        for (std::size_t i = 0; i < structure.nnz; ++i)
            std::printf(" %lld", (long long) structure.minor_idx[i]);
        std::printf("\ndata:");
        for (std::size_t i = 0; i < structure.nnz; ++i)
            std::printf(" %.8g", (double) view.values[i]);
        std::printf("\n");
        return 0;
    }
    if (command == "convert") {
        std::string error;
        const std::string out = require_option(argc - 2, argv + 2, "--out");
        if (!csc::convert_csh5_to_cshard(argv[2], out, {}, &error)) {
            std::fprintf(stderr, "convert failed: %s\n", error.c_str());
            return 1;
        }
        return 0;
    }
    usage();
    return 2;
}

} // namespace

int main(int argc, char **argv) {
    try {
#if CELLSHARD_BUILD_INGEST_APP
        if (argc >= 3 && std::string(argv[1]) == "ingest" && std::string(argv[2]) == "mtx-series") {
            return cellshard_ingest_mtx_series_main(argc - 3, argv + 3);
        }
#endif
#if CELLSHARD_BUILD_SERVE_APP
        if (argc >= 2 && __builtin_strcmp(argv[1], "serve") == 0) {
#if CELLSHARD_BUILD_RDS_SERVE_APP
            for (int i = 2; i < argc; ++i)
                if (__builtin_strcmp(argv[i], "--manifest") == 0)
                    return cellshard_rds_main(argc - 2, argv + 2, false);
#endif
            return cellshard_serve_main(argc - 2, argv + 2);
        }
#endif
#if CELLSHARD_BUILD_RDS_SERVE_APP
        if (argc >= 2 && __builtin_strcmp(argv[1], "read-rds") == 0)
            return cellshard_rds_main(argc - 2, argv + 2, true);
#endif
#if CELLSHARD_BUILD_PRELOADED_SERVE_APP
        if (argc >= 2 && __builtin_strcmp(argv[1], "serve-preloaded") == 0)
            return cellshard_preloaded_main(argc - 2, argv + 2);
#endif
        if (argc >= 2 && std::string(argv[1]) == "cshard") return cshard_main(argc - 1, argv + 1);
        usage();
        return 2;
    } catch (const std::exception &exc) {
        std::fprintf(stderr, "cellshard: %s\n", exc.what());
        return 1;
    }
}
