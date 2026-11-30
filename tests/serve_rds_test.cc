#include <CellShard/serve/rds_client.hh>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace cellshard::serve;

void check(bool good, const char *message) {
    if (!good) throw std::runtime_error(message);
}

struct Temp {
    Temp() {
        char name[] = "/tmp/cellshard-rds.XXXXXX";
        const char *dir = mkdtemp(name);
        check(dir != nullptr, "allocate test directory");
        root = dir;
    }
    ~Temp() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
    std::string root;
};

struct Server {
    ~Server() { stop(); }
    void start(const char *bin, const std::string &manifest, const std::string &cache,
               const std::string &socket) {
        pid = fork();
        check(pid >= 0, "launch server");
        if (!pid) {
            execl(bin, bin, "serve", "--manifest", manifest.c_str(), "--cache-dir", cache.c_str(),
                  "--socket", socket.c_str(), static_cast<char *>(nullptr));
            _exit(127);
        }
    }
    void stop() {
        if (pid <= 0) return;
        kill(pid, SIGTERM);
        int status;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        pid = -1;
    }
    pid_t pid = -1;
};

RdsReply ready(const RdsClient &client, uint64_t dataset, bool verified) {
    RdsRequest request{RdsOperation::describe, dataset};
    for (unsigned i = 0; i < 300; ++i) {
        const auto reply = client.request(request);
        if (reply.status == RdsStatus::ok && (!verified || reply.source_verified)) return reply;
        check(reply.status == RdsStatus::pending || reply.status == RdsStatus::timeout
              || reply.status == RdsStatus::unavailable || reply.status == RdsStatus::ok,
              "unexpected describe error");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("RDS dataset did not become ready");
}

void test(const char *exe, const char *fixture) {
    Temp temp;
    const auto a = temp.root + "/a.rds", b = temp.root + "/b.rds";
    const auto manifest = temp.root + "/inputs.tsv", cache = temp.root + "/cache";
    const auto socket = temp.root + "/srv.sock";
    std::filesystem::copy_file(fixture, a);
    std::filesystem::copy_file(fixture, b);
    std::ofstream(manifest) << "25\t" << a << "\n26\t" << b << "\n";

    Server server;
    server.start(exe, manifest, cache, socket);
    const RdsClient socket_only({socket.c_str(), nullptr, nullptr, nullptr, 1000, 100});
    const auto x = ready(socket_only, 25, true), y = ready(socket_only, 26, true);
    check(x.cells == 5 && x.features == 4 && y.cells == 5 && x.feature_axis == y.feature_axis,
          "stable source dimensions and matching feature axis");
    const RdsClient client({socket.c_str(), exe, manifest.c_str(), cache.c_str(), 5000, 100});

    const RdsCell cells[] = {{26, 3, y.generation}, {25, 0, x.generation}, {26, 2, y.generation},
                            {25, 0, x.generation}, {26, 4, y.generation}};
    const uint32_t panel[] = {3, 0, 1, 2};
    RdsRequest request;
    request.cells = cells; request.cell_count = 5;
    request.panel = panel; request.panel_count = 4;
    request.batch_id = 41; request.operation = RdsOperation::announce;
    check(client.request(request).status == RdsStatus::ok, "announce mixed pack");
    request.batch_id = 42;
    check(client.request(request).status == RdsStatus::ok, "announce second pack");
    RdsRequest cancel;
    cancel.operation = RdsOperation::cancel;
    cancel.batch_id = 42;
    check(client.request(cancel).status == RdsStatus::ok, "cancel second pack");

    request.batch_id = 41; request.operation = RdsOperation::requirements;
    auto reply = client.request(request);
    check(reply.status == RdsStatus::ok && reply.entries == 6, "size announced pack");
    std::array<uint64_t, 6> offsets{};
    std::array<uint32_t, 6> indices{};
    std::array<double, 6> values{};
    const streaming::SparseBuffers buffers{values.data(), indices.data(), offsets.data(),
                                           sizeof(values), sizeof(indices), sizeof(offsets)};
    const auto compare = [&] {
        check(offsets == std::array<uint64_t, 6>{0, 1, 3, 4, 6, 6}, "CSR offsets in logical order");
        check(indices == std::array<uint32_t, 6>{3, 0, 1, 2, 0, 1}, "panel-local indices in order");
        check(values == std::array<double, 6>{-7, 0, 1.25, 2.5, 0, 1.25},
              "FP64 values, stored zeros, and repeated cells");
    };
    request.operation = RdsOperation::read;
    reply = client.request(request, buffers);
    check(reply.status == RdsStatus::ok && reply.source_verified && !reply.via_subprocess,
          "read announced batch from daemon");
    compare();

    RdsRangeReader reader;
    check(reader.open(client, 25, panel, 4).status == RdsStatus::ok, "bind FetchSource");
    const auto bound = reader.source();
    uint64_t entries = 0;
    check(bound.info.value == streaming::ScalarType::f64
          && bound.requirements(bound.context, {0, 2}, &entries) == cellerator::memory::status::success
          && entries == 2, "size a range through FetchSource");

    const RdsCell entire[] = {{25, 0, x.generation}, {25, 1, x.generation}, {25, 2, x.generation},
                              {25, 3, x.generation}, {25, 4, x.generation}};
    RdsRequest tile{RdsOperation::read, 0, 0, entire, 5};
    std::array<uint64_t, 6> tile_offsets{};
    std::array<uint32_t, 4> tile_indices{};
    std::array<double, 4> tile_values{};
    const streaming::SparseBuffers tile_buffers{tile_values.data(), tile_indices.data(), tile_offsets.data(),
                                                sizeof(tile_values), sizeof(tile_indices), sizeof(tile_offsets)};
    check(client.request(tile, tile_buffers).status == RdsStatus::ok, "serve complete tile");
    tile.panel = panel; tile.panel_count = 4;
    bool persisted = false;
    for (unsigned i = 0; i < 100 && !persisted; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto warm = client.request(tile, tile_buffers);
        check(warm.status == RdsStatus::ok, "serve tile with reordered panel");
        persisted = warm.work.extent_bytes && !warm.work.source_bytes;
    }
    check(persisted, "publish tile from a demand read");

    server.stop();
    compare();
    server.start(exe, manifest, cache, socket);
    ready(socket_only, 25, true);
    const auto reopened = client.request(tile, tile_buffers);
    check(reopened.status == RdsStatus::ok && reopened.work.extent_bytes && !reopened.work.source_bytes
          && tile_indices == std::array<uint32_t, 4>{0, 1, 2, 3}
          && tile_values == std::array<double, 4>{0, 1.25, 2.5, -7},
          "reuse exact FP64 tile after restart");
    server.stop();
    request.batch_id = 0;
    offsets.fill(99); values.fill(99); indices.fill(99);
    reply = client.request(request, buffers);
    check(reply.status == RdsStatus::ok && reply.via_subprocess, "fallback on stopped daemon");
    compare();

    RdsCell stale = cells[0];
    stale.generation ^= 1;
    request.cells = &stale; request.cell_count = 1;
    check(client.request(request, buffers).status == RdsStatus::stale_source, "reject stale generation");

    const auto cold_cache = temp.root + "/cold";
    const RdsClient cold_fallback({socket.c_str(), exe, manifest.c_str(), cold_cache.c_str(), 5000, 100});
    const auto cold = ready(cold_fallback, 25, true);
    check(cold.via_subprocess && cold.generation == x.generation, "cold fallback publishes source index");
    RdsRangeReader cold_reader;
    check(cold_reader.open(cold_fallback, 25, panel, 4).status == RdsStatus::ok
          && cold_reader.requirements({0, 1}).entries == 2, "reuse published index in a new subprocess");

    const auto race_cache = temp.root + "/race";
    const RdsClient contenders({socket.c_str(), exe, manifest.c_str(), race_cache.c_str(), 5000, 100});
    const RdsRequest describe25{RdsOperation::describe, 25};
    RdsReply left, right;
    std::thread first([&] { left = contenders.request(describe25); });
    std::thread second([&] { right = contenders.request(describe25); });
    first.join();
    second.join();
    check(left.status == RdsStatus::ok && right.status == RdsStatus::ok
          && left.source_verified && right.source_verified && left.generation == right.generation,
          "two fallback readers share a cold index build");
    unsigned indexes = 0;
    for (const auto &file : std::filesystem::directory_iterator(race_cache))
        if (file.path().extension() == ".rdsidx") ++indexes;
    check(indexes == 1, "publish one index for competing fallback readers");

    std::filesystem::rename(a, a + ".old");
    std::filesystem::copy_file(fixture, a);
    request.cells = &entire[0]; request.cell_count = 1;
    check(client.request(request, buffers).status == RdsStatus::stale_source,
          "reject an old generation after replacing the source");
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    try {
        test(argv[1], argv[2]);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "RDS serving test: %s\n", error.what());
        return 1;
    }
}
