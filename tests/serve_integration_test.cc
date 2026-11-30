#include "serve_archive_fixture.hh"

#include <CellShard/export/dataset_export.hh>
#include <CellShard/serve/catalog.hh>
#include <CellShard/serve/client.hh>
#include <Cellerator/common/real/fp16.hh>
#if CELLSHARD_TEST_FETCH_QUEUE
#include <Cellerator/execution/streaming/fetch.hh>
#endif

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace service = cellshard::serve;
namespace export_api = cellshard::exporting;
using namespace cellerator::execution::streaming;
#if CELLSHARD_TEST_FETCH_QUEUE
using cellerator::layout::SlicedEllRow;
#endif
using cellerator::memory::status;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

struct Workspace {
    char root[30] = "/tmp/cellshard-serve-XXXXXX";

    Workspace() { require(mkdtemp(root) != nullptr, "could not create fixture directory"); }
    ~Workspace() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
    std::string path(const char *name) const { return std::string(root) + "/" + name; }
};

struct Daemon {
    pid_t child = -1;

    ~Daemon() {
        if (child > 0) {
            kill(child, SIGKILL);
            int ignored = 0;
            while (waitpid(child, &ignored, 0) == -1 && errno == EINTR) {}
        }
    }

    void spawn(const char *binary, const std::string &source, const std::string &extents,
               const std::string &socket) {
        require(child == -1, "previous daemon remains active");
        child = fork();
        require(child >= 0, "fork failed");
        if (!child) {
            execl(binary, binary, "serve", "--source", source.c_str(), "--extent-file", extents.c_str(),
                  "--socket", socket.c_str(), static_cast<char *>(nullptr));
            _exit(127);
        }
    }

    int finish() {
        int result = 0;
        for (int i = 0; i < 1000; ++i) {
            const auto ended = waitpid(child, &result, WNOHANG);
            if (ended == child) {
                child = -1;
                return WIFEXITED(result) ? WEXITSTATUS(result) : -1;
            }
            require(ended == 0 || errno == EINTR, "waitpid failed");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        throw std::runtime_error("daemon did not exit");
    }

    service::Description ready(const std::string &socket) {
        service::Description result;
        for (int i = 0; i < 1000; ++i) {
            if (service::describe(socket.c_str(), &result) == status::success) return result;
            int exited = 0;
            if (waitpid(child, &exited, WNOHANG) == child) {
                child = -1;
                throw std::runtime_error("daemon exited before serving requests");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        throw std::runtime_error("daemon did not become ready");
    }

    void stop() {
        require(child > 0 && kill(child, SIGTERM) == 0, "daemon stop failed");
        require(finish() == 0, "daemon shutdown failed");
    }
};

struct Csr {
    std::vector<uint16_t> values;
    std::vector<uint32_t> indices;
    std::vector<uint64_t> offsets;

    Csr(size_t entries, size_t rows) : values(entries), indices(entries), offsets(rows+1) {}

    SparseBuffers buffers() {
        return {values.data(), indices.data(), offsets.data(), values.size()*sizeof(uint16_t),
                indices.size()*sizeof(uint32_t), offsets.size()*sizeof(uint64_t)};
    }
};

void verify(const std::string &source, const std::vector<uint64_t> &rows,
            const std::vector<uint32_t> &panel, const Csr &actual) {
    export_api::csr_matrix_export direct;
    std::string message;
    const bool loaded = export_api::load_dataset_rows_as_csr(source.c_str(), rows.data(), rows.size(),
                                                            &direct, &message);
    if (!loaded) throw std::runtime_error("legacy row export failed: " + message);
    require(direct.rows == rows.size() && direct.cols == service::serve_fixture_cols, "legacy shape");
    require(actual.offsets[0] == 0, "CSR starts at zero");
    size_t entry = 0;
    for (size_t row = 0; row < rows.size(); ++row) {
        for (uint32_t col = 0; col < panel.size(); ++col) {
            float expected = 0;
            for (int64_t i = direct.indptr[row]; i < direct.indptr[row+1]; ++i)
                if (direct.indices[i] == panel[col]) expected = direct.data[i];
            require(expected == service::serve_fixture_value(uint32_t(rows[row]), panel[col]),
                    "legacy values agree with fixture");
            if (!expected) continue;
            require(entry < actual.values.size() && actual.indices[entry] == col
                    && actual.values[entry] == cellerator::real::round_f16(expected),
                    "panel-local index and exact half bits");
            ++entry;
        }
        require(actual.offsets[row+1] == entry, "CSR ends row at expected entry");
    }
}

void run(const char *binary) {
    Workspace files;
    const auto archive = files.path("fixture.csh5"), other = files.path("other.csh5");
    const auto extents = files.path("working.cshard"), socket = files.path("daemon.sock");
    require(service::write_serve_archive_fixture(archive.c_str()), "create csh5 fixture");

    Daemon daemon;
    daemon.spawn(binary, archive, extents, socket);
    auto desc = daemon.ready(socket);
    require(desc.rows == service::serve_fixture_rows && desc.features == service::serve_fixture_cols
            && desc.source_generation && desc.catalog_bytes, "archive description");
    std::vector<uint64_t> blob((desc.catalog_bytes+7)/8);
    require(service::describe(socket.c_str(), &desc, blob.data(), blob.size()*sizeof(uint64_t))
            == status::success, "read catalog");
    service::Catalog catalog;
    require(service::bind_catalog(blob.data(), desc.catalog_bytes, &catalog)
            && catalog.partitions == 2 && catalog.datasets == 2
            && catalog.partition_offsets[1] == service::serve_fixture_partition_boundary,
            "bind catalog and verify partition offsets");

    constexpr uint64_t boundary = service::serve_fixture_partition_boundary;
    constexpr CellRange crossing{boundary-3, 5};
    const std::vector<uint32_t> panel{3, 5, 1, 0, 2};
    const std::vector<uint64_t> crossing_rows{boundary-3, boundary-2, boundary-1, boundary, boundary+1};
    service::Client client;
    require(client.open(socket.c_str(), panel.data(), panel.size(), 91) == status::success, "bind client");
    uint64_t entries = 0;
    service::WorkStats cold;
    require(client.requirements(crossing, &entries, &cold) == status::success && entries
            && cold.source_bytes && cold.appended_bytes, "cold cross-tile and cross-partition request");
    Csr cross(entries, crossing.count);
    service::WorkStats warm;
    require(client.read_into(crossing, cross.buffers(), &warm) == status::success
            && !warm.source_bytes && !warm.appended_bytes && warm.extent_bytes,
            "warm response uses committed extents");
    verify(archive, crossing_rows, panel, cross);

    auto smaller = cross.buffers();
    smaller.value_bytes = 0;
    require(client.read_into(crossing, smaller) == status::capacity_exceeded, "undersized destination");
    Csr empty(0, 0);
    const CellRange at_end{desc.rows, 0};
    service::WorkStats empty_work;
    require(client.requirements(at_end, &entries, &empty_work) == status::success && !entries
            && !empty_work.source_bytes && !empty_work.extent_bytes, "size an empty range at end");
    require(client.read_into(at_end, empty.buffers(), &empty_work) == status::success
            && !empty.offsets[0] && !empty_work.source_bytes && !empty_work.extent_bytes,
            "read canonical empty CSR");
    const uint32_t absent_feature = 5;
    service::Client absent;
    require(absent.open(socket.c_str(), &absent_feature, 1, 90) == status::success,
            "bind absent feature");
    Csr absent_values(0, crossing.count);
    require(absent.requirements(crossing, &entries) == status::success && !entries
            && absent.read_into(crossing, absent_values.buffers()) == status::success,
            "read sparse window with no selected entries");
    verify(archive, crossing_rows, {absent_feature}, absent_values);
    const uint32_t duplicate[]{0, 0};
    service::Client invalid;
    const auto opened = invalid.open(socket.c_str(), duplicate, 2, 99);
    require(opened == status::invalid_argument
            || (opened == status::success
                && invalid.requirements(crossing, &entries) == status::invalid_argument),
            "duplicate panel is rejected");

#if CELLSHARD_TEST_FETCH_QUEUE
    FetchQueue queue;
    FetchRun runs[3]{};
    SlicedEllRow map[5]{};
    const CellRange shuffled[]{{boundary+1, 2}, {boundary-3, 2}, {boundary+1, 1}};
    const std::vector<uint64_t> logical{boundary+1, boundary+2, boundary-3, boundary-2, boundary+1};
    Csr fetched(logical.size()*panel.size(), logical.size());
    const FetchSlotStorage slot{fetched.buffers()};
    const FetchWorker worker{nullptr, [](void *, FetchJob job, void *arg) noexcept { job(arg); return true; }};
    require(queue.prepare(client.source(), worker, {}, {}, {{}, runs, 3}, &slot, 1)
            == status::success, "prepare FetchQueue with caller storage");
    FetchTicket ticket;
    require(queue.fetch({shuffled, 3, 17, 41, map, 5}, &ticket) == status::success, "submit disordered ranges");
    const auto report = queue.poll(ticket);
    require(report.state == FetchState::ready && report.batch.batch == 17
            && report.batch.source.feature_axis == 91 && report.batch.source.value == ScalarType::f16
            && report.batch.source.index == ScalarType::u32 && report.batch.source.offset == ScalarType::u64
            && report.batch.required.entries == fetched.offsets.back(), "FetchQueue publishes typed CSR");
    for (size_t row = 0; row < logical.size(); ++row)
        require(map[row].logical_position == 41+row && map[row].source_cell == logical[row], "logical row map");
    daemon.stop();
    verify(archive, logical, panel, fetched);
    require(queue.release(ticket) == status::success && queue.drain(), "release and drain queue");
#else
    daemon.stop();
    verify(archive, crossing_rows, panel, cross);
#endif

    daemon.spawn(binary, archive, extents, socket);
    require(daemon.ready(socket).source_generation == desc.source_generation, "restart keeps source generation");
    const std::vector<uint32_t> changed{4, 0, 5};
    service::Client replay;
    require(replay.open(socket.c_str(), changed.data(), changed.size(), 92) == status::success, "bind changed panel");
    service::WorkStats replay_read;
    require(replay.requirements(crossing, &entries, &replay_read) == status::success
            && !replay_read.source_bytes && !replay_read.appended_bytes, "restart sizes a changed panel from extents");
    Csr reused(entries, crossing.count);
    require(replay.read_into(crossing, reused.buffers(), &replay_read) == status::success
            && !replay_read.source_bytes && !replay_read.appended_bytes, "restart reads a changed panel from extents");
    const auto original_write_time = std::filesystem::last_write_time(archive);
    std::filesystem::last_write_time(archive, original_write_time-std::chrono::seconds(2));
    require(replay.requirements(crossing, &entries, &replay_read) == status::generation_clear_required
            && !replay_read.source_bytes && !replay_read.appended_bytes,
            "live cache rejects changed archive stamp");
    daemon.stop();
    verify(archive, crossing_rows, changed, reused);

    require(service::write_serve_archive_fixture(other.c_str()), "create different source generation");
    daemon.spawn(binary, other, extents, socket);
    require(daemon.finish() == 1 && !std::filesystem::exists(socket), "startup rejects stale extent file");
}

} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 2, "expected cellshard binary path");
        run(argv[1]);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "CellShard serve integration: %s\n", error.what());
        return 1;
    }
    return 0;
}
