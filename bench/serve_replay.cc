#include "../src/serve/archive_source.hh"
#include "../src/serve/extent_store.hh"

#include <CellShard/io/csh5/api.cuh>
#include <CellShard/runtime/host/sharded_host.cuh>
#include <CellShard/serve/client.hh>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#include <hdf5.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace cs = cellshard;
namespace service = cellshard::serve;
using namespace cellerator::execution::streaming;
using cellerator::memory::status;
using Clock = std::chrono::steady_clock;

constexpr uint64_t window_rows = 128, shift = 32;
using Panel = std::array<uint32_t, 32>;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

double milliseconds(Clock::time_point first, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - first).count();
}

struct Workspace {
    std::string root;

    explicit Workspace(const char *parent) : root(std::string(parent) + "/cellshard-replay-XXXXXX") {
        require(mkdtemp(root.data()) != nullptr, "create private replay workspace");
    }
    ~Workspace() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
    std::string path(const char *name) const { return root + "/" + name; }
};

struct Daemon {
    pid_t pid = -1;

    ~Daemon() {
        if (pid > 0) {
            kill(pid, SIGKILL);
            int result;
            while (waitpid(pid, &result, 0) < 0 && errno == EINTR) {}
        }
    }

    void start(const char *binary, const char *source, const std::string &extents,
               const std::string &socket) {
        require(pid < 0, "daemon already running");
        pid = fork();
        require(pid >= 0, "start daemon process");
        if (!pid) {
            execl(binary, binary, "serve", "--source", source, "--extent-file", extents.c_str(),
                  "--socket", socket.c_str(), static_cast<char *>(nullptr));
            _exit(127);
        }

        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (Clock::now() < deadline) {
            service::Description description;
            if (service::describe(socket.c_str(), &description) == status::success) return;
            int result;
            if (waitpid(pid, &result, WNOHANG) == pid) {
                pid = -1;
                throw std::runtime_error("daemon exited during startup");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        throw std::runtime_error("daemon readiness timed out");
    }

    void stop() {
        require(pid > 0 && kill(pid, SIGTERM) == 0, "signal daemon shutdown");
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (Clock::now() < deadline) {
            int result;
            const pid_t ended = waitpid(pid, &result, WNOHANG);
            if (ended == pid) {
                pid = -1;
                require(WIFEXITED(result) && WEXITSTATUS(result) == 0, "daemon did not shut down cleanly");
                return;
            }
            require(ended == 0 || errno == EINTR, "wait for daemon shutdown");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        throw std::runtime_error("daemon shutdown timed out");
    }
};

struct Csr {
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> values;

    bool operator==(const Csr&) const = default;

    SparseBuffers buffers() {
        return {values.data(), indices.data(), offsets.data(), values.size() * sizeof(uint16_t),
                indices.size() * sizeof(uint32_t), offsets.size() * sizeof(uint64_t)};
    }
};

struct Query {
    CellRange range{};
    Panel panel{};
    std::vector<int32_t> position;
    Csr exact;
};

struct Stage {
    double ms = 0;
    uint64_t source = 0, extent = 0, appended = 0, socket = 0, pack = 0, entries = 0;
};

void report(const char *name, const Stage &s) {
    std::printf("stage=%s elapsed_ms=%.3f source_bytes=%llu extent_bytes=%llu appended_bytes=%llu "
                "socket_reply_bytes=%llu legacy_pack_read_bytes=%llu entries=%llu\n",
                name, s.ms, (unsigned long long)s.source, (unsigned long long)s.extent,
                (unsigned long long)s.appended, (unsigned long long)s.socket,
                (unsigned long long)s.pack, (unsigned long long)s.entries);
}

uint16_t slot_value(const service::ArchiveRow &row, uint32_t j) {
    uint16_t bits;
    std::memcpy(&bits, static_cast<const unsigned char *>(row.values) + 2 * size_t(j), sizeof(bits));
    return bits;
}

template<class ReadRow>
Csr collect(const Query &q, uint64_t partition_first, ReadRow read) {
    Csr result;
    result.offsets.push_back(0);
    for (uint64_t row = q.range.first; row < q.range.first + q.range.count; ++row) {
        service::ArchiveRow stored{};
        require(read(uint32_t(row - partition_first), &stored), "read canonical archive row");
        std::array<uint16_t, Panel{}.size()> panel{};
        for (uint32_t j = 0; j < stored.slots; ++j) {
            const uint32_t feature = stored.indices[j];
            if (feature == UINT32_MAX) continue;
            require(feature < q.position.size(), "archive feature outside feature axis");
            const auto col = q.position[feature];
            if (col >= 0) panel[size_t(col)] = slot_value(stored, j);
        }
        for (uint32_t col = 0; col < panel.size(); ++col) {
            if (!(panel[col] & 0x7fffu)) continue;
            result.indices.push_back(col);
            result.values.push_back(panel[col]);
        }
        result.offsets.push_back(result.values.size());
    }
    return result;
}

void prepare_panels(const service::ArchiveSource &source, uint64_t partition_first,
                    Query *a, Query *b) {
    // Select expressed features once from the union of both windows. Each
    // panel has sixteen common genes and sixteen different expressed genes.
    std::vector<uint32_t> counts(source.partition_features());
    for (uint64_t r = a->range.first; r < b->range.first + b->range.count; ++r) {
        service::ArchiveRow row{};
        require(source.row(uint32_t(r - partition_first), &row), "inspect panel selection rows");
        for (uint32_t j = 0; j < row.slots; ++j)
            if (row.indices[j] < counts.size() && (slot_value(row, j) & 0x7fffu)) ++counts[row.indices[j]];
    }
    std::vector<uint32_t> expressed;
    for (uint32_t feature = 0; feature < counts.size(); ++feature)
        if (counts[feature]) expressed.push_back(feature);
    require(expressed.size() >= 48, "need at least 48 expressed genes for replay panels");
    std::sort(expressed.begin(), expressed.end(), [&](uint32_t x, uint32_t y) {
        return counts[x] != counts[y] ? counts[x] > counts[y] : x < y;
    });
    for (uint32_t i = 0; i < 16; ++i) {
        a->panel[i] = b->panel[i] = expressed[i];
        a->panel[16 + i] = expressed[16 + 2 * i];
        b->panel[16 + i] = expressed[17 + 2 * i];
    }
    std::reverse(b->panel.begin(), b->panel.end());
    for (Query *q : {a, b}) {
        q->position.assign(counts.size(), -1);
        for (uint32_t i = 0; i < q->panel.size(); ++i) q->position[q->panel[i]] = int32_t(i);
    }
}

struct ProcessReads {
    uint64_t rchar = 0, sample_bytes = 0;
};

ProcessReads process_reads() {
    const int fd = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "open process read counters");
    char buf[512]{};
    const auto n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    unsigned long long bytes = 0;
    require(n > 0 && std::sscanf(buf, "rchar: %llu", &bytes) == 1, "parse process read counters");
    return {uint64_t(bytes), uint64_t(n)};
}

struct Legacy {
    cs::sharded<cellerator::tensor::base::sliced_ell> view{};
    cs::shard_storage storage{};

    Legacy() { cs::init(&view); cs::init(&storage); }
    ~Legacy() { cs::clear(&view); cs::clear(&storage); }
};

void scope_legacy_partition(const char *archive, const char *scoped, uint32_t partition) {
    Legacy original;
    require(cs::load_dataset_sliced_ell_h5_header(archive, &original.view, &original.storage)
            && partition < original.view.num_partitions, "read legacy partition metadata");
    const uint64_t rows = original.view.partition_rows[partition];
    const uint64_t cols = original.view.cols;
    const uint64_t nnz = original.view.partition_nnz[partition];
    const uint64_t aux = original.view.partition_aux[partition];
    const uint64_t offsets[]{0, rows};
    const uint32_t zero = 0;
    const cs::dataset_codec_descriptor codec{
        0, cs::dataset_codec_family_sliced_ell, uint32_t(::real::storage_code), 0, 16, 0};
    const cs::dataset_layout_view layout{rows, cols, nnz, 1, 1, &rows, &nnz, &zero, &aux,
                                         offsets, &zero, &zero, offsets, &codec, 1};
    require(cs::create_dataset_sliced_ell_h5(scoped, &layout, nullptr, nullptr), "create private one-partition archive");
    const hid_t input = H5Fopen(archive, H5F_ACC_RDONLY, H5P_DEFAULT);
    const hid_t output = H5Fopen(scoped, H5F_ACC_RDWR, H5P_DEFAULT);
    char name[64];
    std::snprintf(name, sizeof(name), "/payload/sliced_ell/part.%u", partition);
    const bool copied = input >= 0 && output >= 0
        && H5Ocopy(input, name, output, "/payload/sliced_ell/part.0", H5P_DEFAULT, H5P_DEFAULT) >= 0;
    const bool closed = output >= 0 && H5Fclose(output) >= 0;
    if (input >= 0) H5Fclose(input);
    require(copied && closed, "copy exact partition payload into private archive");
}

Stage warm_pack_request(Legacy &legacy, uint32_t partition, uint64_t partition_first, const Query &q) {
    const auto reads = process_reads();
    const auto start = Clock::now();
    require(cs::fetch_dataset_sliced_ell_h5_partition(&legacy.view, &legacy.storage, partition),
            "read existing legacy pack");
    const auto *part = legacy.view.parts[partition];
    const auto actual = collect(q, partition_first, [=](uint32_t row, service::ArchiveRow *out) {
        const auto slice = find_slice(part, row);
        if (slice >= part->slice_count) return false;
        const uint32_t width = part->slice_widths[slice];
        const size_t slot = slice_slot_base(part, slice) + size_t(row - part->slice_row_offsets[slice]) * width;
        *out = width ? service::ArchiveRow{part->col_idx + slot, part->val + slot, width} : service::ArchiveRow{};
        return true;
    });
    require(cs::drop_partition(&legacy.view, partition), "release legacy pack partition");
    const double elapsed = milliseconds(start);
    const uint64_t after = process_reads().rchar;
    const uint64_t bytes = after > reads.rchar + reads.sample_bytes ? after - reads.rchar - reads.sample_bytes : 0;
    require(actual == q.exact, "legacy pack differs from direct archive");
    return {elapsed, 0, 0, 0, 0, bytes, actual.values.size()};
}

Stage daemon_request(service::Client &client, const Query &q, bool cold) {
    const auto start = Clock::now();
    service::WorkStats sizing{}, read{};
    uint64_t entries = 0;
    require(client.requirements(q.range, &entries, &sizing) == status::success, "size daemon request");
    require(entries == q.exact.values.size(), "daemon entry count differs from direct archive");
    Csr actual;
    actual.offsets.resize(q.range.count + 1);
    actual.indices.resize(entries);
    actual.values.resize(entries);
    require(client.read_into(q.range, actual.buffers(), &read) == status::success, "read daemon CSR");
    const double elapsed = milliseconds(start);
    require(actual == q.exact, "daemon differs from direct archive");
    const Stage s{elapsed, sizing.source_bytes + read.source_bytes, sizing.extent_bytes + read.extent_bytes,
                  sizing.appended_bytes + read.appended_bytes, sizing.response_bytes + read.response_bytes, 0, entries};
    require(cold ? s.source && s.appended : !s.source && !s.appended, "incorrect cold or warm physical reads");
    return s;
}

uint64_t retained_bytes(const std::string &root, const char *suffix) {
    uint64_t bytes = 0;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root))
        if (entry.is_regular_file() && entry.path().extension() == suffix) bytes += entry.file_size();
    return bytes;
}

double additional_replays(double first_ms, double reference_first_ms, double replay_ms, double reference_replay_ms) {
    const double saving = reference_replay_ms - replay_ms;
    const double premium = first_ms - reference_first_ms;
    return premium <= 0 ? 0 : saving > 0 ? std::ceil(premium / saving) : -1;
}

void run(const char *binary, const char *input, const char *scratch_parent) {
    Workspace files(scratch_parent);
    Workspace sockets("/tmp");
    const auto socket = sockets.path("replay.sock"), extents = files.path("replay.cshard");
    const auto cache = files.path("pack"), scoped = files.path("isolated.csh5");
    Query a, b;
    uint64_t first = 0, source_bytes = 0;
    uint32_t partition = 0;
    Stage direct_open{}, direct_a{}, direct_b{};
    {
        service::ArchiveSource source;
        auto start = Clock::now();
        require(source.open(input) && source.read_metadata(), "open optimized Sliced-ELL archive");
        direct_open.ms = milliseconds(start);
        const auto &m = source.metadata();
        uint32_t sample = 0;
        for (; sample < m.dataset_count; ++sample) {
            const auto off = m.dataset_ids.offsets[sample], end = m.dataset_ids.offsets[sample + 1];
            std::string_view id(m.dataset_ids.data + off, end - off);
            if (!id.empty() && id.back() == '\0') id.remove_suffix(1);
            if (id == "embryo_26") break;
        }
        require(sample < m.dataset_count, "embryo_26 missing from archive catalog");
        const uint64_t begin = m.dataset_begin[sample], end = m.dataset_end[sample];
        require(begin < end && end <= m.rows, "invalid embryo_26 archive range");
        const auto *offs = m.partition_rows;
        const auto *next = std::upper_bound(offs, offs + m.partition_count + 1, begin);
        require(next < offs + m.partition_count && *next < end, "need a second partition within embryo_26");
        partition = uint32_t(next - offs);
        first = offs[partition];
        source_bytes = m.partition_input_bytes[partition];
        const uint64_t window = first + 64;
        require(window + shift + window_rows <= std::min({first + service::tile_rows, offs[partition + 1], end}),
                "replay windows must fit within one tile in embryo_26");
        a.range = {window, window_rows}; b.range = {window + shift, window_rows};
        std::printf("dataset=embryo_26 range=[%llu,%llu) partition=%u tile_first=%llu archive_payload_bytes=%llu "
                    "window_rows=%llu window_shift=%llu panel_size=%zu panel_overlap=16 os_page_cache=unmanaged\n",
                    (unsigned long long)begin, (unsigned long long)end, partition, (unsigned long long)first,
                    (unsigned long long)source_bytes, (unsigned long long)window_rows, (unsigned long long)shift, a.panel.size());
        const auto &stamp = source.stamp();
        std::printf("source_device=%llu source_inode=%llu source_bytes=%llu source_generation=%llu "
                    "source_mtime=%llu.%09llu source_ctime=%llu.%09llu\n", (unsigned long long)stamp.device,
                    (unsigned long long)stamp.inode, (unsigned long long)stamp.bytes, (unsigned long long)stamp.generation,
                    (unsigned long long)stamp.mtime_sec, (unsigned long long)stamp.mtime_nsec,
                    (unsigned long long)stamp.ctime_sec, (unsigned long long)stamp.ctime_nsec);
        uint64_t bytes = 0;
        start = Clock::now();
        require(source.load_partition(partition, &bytes), "decode direct archive for panel A");
        const auto loaded = Clock::now();
        prepare_panels(source, first, &a, &b);
        report("panel_selection", {milliseconds(loaded)});
        const auto extraction = Clock::now();
        a.exact = collect(a, first, [&](uint32_t r, service::ArchiveRow *row) { return source.row(r, row); });
        source.release_partition();
        direct_a = {milliseconds(start, loaded) + milliseconds(extraction), bytes, 0, 0, 0, 0, a.exact.values.size()};
        start = Clock::now();
        require(source.load_partition(partition, &bytes), "decode direct archive for panel B");
        b.exact = collect(b, first, [&](uint32_t r, service::ArchiveRow *row) { return source.row(r, row); });
        source.release_partition();
        direct_b = {milliseconds(start), bytes, 0, 0, 0, 0, b.exact.values.size()};
    }
    report("direct_open", direct_open); report("direct_A", direct_a); report("direct_B", direct_b);

    auto start = Clock::now();
    scope_legacy_partition(input, scoped.c_str(), partition);
    const Stage pack_scope{milliseconds(start), source_bytes, 0, std::filesystem::file_size(scoped)};
    report("pack_scope_copy", pack_scope);
    Stage pack_prepare, pack_a, pack_b;
    {
        Legacy legacy;
        start = Clock::now();
        require(cs::load_dataset_sliced_ell_h5_header(scoped.c_str(), &legacy.view, &legacy.storage)
                && cs::bind_dataset_h5_cache(&legacy.storage, cache.c_str()), "bind legacy cache in private scratch");
        require(legacy.view.num_partitions == 1 && legacy.view.num_shards == 1,
                "expected exactly one isolated legacy partition");
        require(cs::prefetch_dataset_sliced_ell_h5_partition_cache(&legacy.view, &legacy.storage, 0)
                && cs::adopt_dataset_h5_executor_role(&legacy.storage), "prepare one legacy pack");
        pack_prepare = {milliseconds(start), source_bytes, 0, retained_bytes(cache, ".cspack")};
        pack_a = warm_pack_request(legacy, 0, first, a);
        pack_b = warm_pack_request(legacy, 0, first, b);
        require(pack_prepare.appended && pack_a.pack && pack_b.pack, "legacy pack byte counters are empty");
    }
    report("pack_prepare", pack_prepare); report("pack_warm_A", pack_a); report("pack_warm_B", pack_b);

    Daemon daemon;
    start = Clock::now();
    daemon.start(binary, input, extents, socket);
    service::Client client_a, client_b;
    require(client_a.open(socket.c_str(), a.panel.data(), a.panel.size(), 1) == status::success
            && client_b.open(socket.c_str(), b.panel.data(), b.panel.size(), 2) == status::success, "bind replay panels");
    const Stage startup{milliseconds(start), 0, 0, std::filesystem::file_size(extents)};
    const Stage cold_a = daemon_request(client_a, a, true);
    const Stage warm_b = daemon_request(client_b, b, false), warm_a = daemon_request(client_a, a, false);
    require(cold_a.source == source_bytes && warm_b.extent && warm_a.extent && warm_b.extent < pack_b.pack
            && warm_a.extent < pack_a.pack, "warm byte-read acceptance gate");
    daemon.stop();

    start = Clock::now();
    daemon.start(binary, input, extents, socket);
    const Stage startup_again{milliseconds(start)};
    const Stage after_restart_b = daemon_request(client_b, b, false);
    require(after_restart_b.extent == warm_b.extent, "retained extents changed across restart");
    daemon.stop();
    report("serve_startup", startup); report("serve_cold_A", cold_a); report("serve_warm_B", warm_b);
    report("serve_warm_A", warm_a); report("serve_restart", startup_again); report("serve_restart_B", after_restart_b);

    const double serving = (warm_b.ms + warm_a.ms) / 2;
    std::printf("exact=1 warm_no_source=1 extent_store_bytes=%llu legacy_pack_bytes=%llu "
                "additional_replays_vs_direct=%.0f additional_replays_vs_pack=%.0f\n",
                (unsigned long long)std::filesystem::file_size(extents), (unsigned long long)pack_prepare.appended,
                additional_replays(startup.ms + cold_a.ms, direct_open.ms + direct_a.ms, serving,
                                   (direct_a.ms + direct_b.ms) / 2),
                additional_replays(startup.ms + cold_a.ms, pack_prepare.ms + pack_a.ms, serving,
                                   (pack_a.ms + pack_b.ms) / 2));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: cellShardServeReplay CELL_SHARD EMBRYO_ARCHIVE [SCRATCH_PARENT]\n");
        return 2;
    }
    try {
        const char *scratch = std::getenv("TMPDIR");
        run(argv[1], argv[2], argc == 4 ? argv[3] : scratch && *scratch ? scratch : "/tmp");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "serve replay: %s\n", e.what());
        return 1;
    }
}
