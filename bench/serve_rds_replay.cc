#include <CellShard/serve/rds_client.hh>
#include <Cellerator/memory/view.hh>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

import cellerator.io.rds;

namespace {

namespace fs = std::filesystem;
namespace cs = cellshard::serve;
namespace rds = cellerator::io::rds;
using Clock = std::chrono::steady_clock;
using cs::RdsOperation;
using cs::RdsStatus;

constexpr size_t pack_cells = 1024, narrow_features = 32;
constexpr uint64_t datasets[2] = {25, 26};
constexpr unsigned timeout_ms = 60000;
constexpr cellerator::memory::placement host{cellerator::memory::domain::host};

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cs::RdsReply reply, const char *operation) {
    if (reply.status == RdsStatus::ok) return;
    const auto status = static_cast<unsigned>(reply.status);
    throw std::runtime_error(std::string(operation) + " failed with RDS status " + std::to_string(status));
}

double ms(Clock::time_point begin, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end-begin).count();
}

uint64_t deadline_ns() {
    struct timespec time{};
    require(clock_gettime(CLOCK_MONOTONIC, &time) == 0, "read monotonic clock");
    return uint64_t(time.tv_sec)*1000000000+uint64_t(time.tv_nsec)+uint64_t(timeout_ms)*1000000;
}

struct Options {
    fs::path executable, input[2], scratch;
    unsigned lookahead = 2, spacing_mib = 8, packs = 6, compute_ms = 25, extent_mib = 0;
    bool full_index_first = false;
};

unsigned value(std::string_view text, unsigned limit) {
    unsigned out = 0;
    auto result = std::from_chars(text.data(), text.data()+text.size(), out);
    require(result.ec == std::errc{} && result.ptr == text.data()+text.size() && out <= limit,
            "invalid numeric replay option");
    return out;
}

Options options(int argc, char **argv) {
    require(argc >= 4, "expected daemon and two RDS input paths");
    Options o;
    o.executable = fs::canonical(argv[1]);
    o.input[0] = fs::canonical(argv[2]); o.input[1] = fs::canonical(argv[3]);
    const char *temp = std::getenv("TMPDIR");
    o.scratch = temp && *temp ? temp : "/tmp";
    for (int i = 4; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--full-index-first") {
            o.full_index_first = true;
            continue;
        }
        require(i+1 < argc, "missing replay option value");
        const std::string_view arg = argv[++i];
        if (key == "--scratch") o.scratch = arg;
        else if (key == "--lookahead") o.lookahead = value(arg, 4);
        else if (key == "--checkpoint-mib") o.spacing_mib = value(arg, 8);
        else if (key == "--packs") o.packs = value(arg, 32);
        else if (key == "--compute-ms") o.compute_ms = value(arg, 10000);
        else if (key == "--extent-cache-mib") o.extent_mib = value(arg, 1024);
        else throw std::runtime_error("unknown replay option");
    }
    require(o.spacing_mib == 2 || o.spacing_mib == 8, "checkpoint spacing must be 2 or 8 MiB");
    require(o.packs > 0, "request at least one replay pack");
    require(fs::is_directory(o.scratch), "scratch parent must exist");
    return o;
}

struct Workspace {
    fs::path root;

    Workspace(const fs::path &parent, const char *prefix) {
        auto name = (parent / (std::string(prefix)+"-XXXXXX")).string();
        require(mkdtemp(name.data()) != nullptr, "allocate private replay workspace");
        root = name;
    }

    ~Workspace() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
};

struct Daemon {
    pid_t pid = -1;
    uint64_t peak_rss_kib = 0;

    ~Daemon() {
        if (pid <= 0) return;
        pid_t ended;
        do ended = waitpid(pid, nullptr, WNOHANG); while (ended < 0 && errno == EINTR);
        if (ended != 0) return;
        kill(pid, SIGKILL);
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    }

    void start(const Options &o, const fs::path &manifest, const fs::path &cache, const fs::path &socket) {
        std::vector<std::string> args{o.executable, "serve", "--manifest", manifest,
                                      "--cache-dir", cache, "--socket", socket,
                                      "--lookahead", std::to_string(o.lookahead),
                                      "--checkpoint-mib", std::to_string(o.spacing_mib),
                                      "--extent-cache-mib", std::to_string(o.extent_mib)};
        if (o.full_index_first) args.push_back("--full-index-first");
        std::vector<char *> argv;
        for (auto &arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        const pid_t parent = getpid();
        pid = fork();
        require(pid >= 0, "fork daemon");
        if (pid == 0) {
            if (prctl(PR_SET_PDEATHSIG, SIGTERM) < 0 || getppid() != parent) _exit(126);
            execv(argv[0], argv.data());
            _exit(127);
        }
    }

    void assert_running() {
        int result;
        const pid_t ended = waitpid(pid, &result, WNOHANG);
        if (ended == pid || (ended < 0 && errno == ECHILD)) {
            pid = -1;
            throw std::runtime_error("daemon exited before the replay finished");
        }
        require(ended == 0 || errno == EINTR, "check replay daemon");
    }

    void stop() {
        require(pid > 0 && kill(pid, SIGTERM) == 0, "signal replay daemon shutdown");
        const auto deadline = Clock::now()+std::chrono::seconds(10);
        while (Clock::now() < deadline) {
            int result;
            struct rusage usage{};
            const pid_t ended = wait4(pid, &result, WNOHANG, &usage);
            if (ended == pid) {
                pid = -1;
                peak_rss_kib = uint64_t(usage.ru_maxrss);
                require(WIFEXITED(result) && WEXITSTATUS(result) == 0, "daemon failed during shutdown");
                return;
            }
            if (ended < 0 && errno == ECHILD) pid = -1;
            require(ended == 0 || errno == EINTR, "wait for replay daemon");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        throw std::runtime_error("daemon shutdown timed out");
    }
};

struct Csr {
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> indices;
    std::vector<double> values;

    bool exact(const Csr &other) const {
        if (offsets != other.offsets || indices != other.indices || values.size() != other.values.size())
            return false;
        for (size_t i = 0; i < values.size(); ++i)
            if (std::bit_cast<uint64_t>(values[i]) != std::bit_cast<uint64_t>(other.values[i]))
                return false;
        return true;
    }
};

struct Pack {
    uint64_t id = 0;
    std::vector<cs::RdsCell> cells;
    std::vector<uint32_t> panel;
    Csr result;

    cs::RdsRequest request(RdsOperation operation) const {
        cs::RdsRequest r;
        r.operation = operation;
        r.batch_id = id;
        r.cells = cells.data(); r.cell_count = cells.size();
        r.panel = panel.data(); r.panel_count = panel.size();
        return r;
    }
};

uint64_t sample(uint64_t &state) {
    uint64_t y = (state += 0x9e3779b97f4a7c15ull);
    y = (y^(y>>30))*0xbf58476d1ce4e5b9ull;
    y = (y^(y>>27))*0x94d049bb133111ebull;
    return y^(y>>31);
}

std::vector<uint32_t> panel(uint64_t features) {
    const size_t count = std::min<uint64_t>(features, narrow_features);
    require(count > 0, "empty feature axis");
    std::vector<uint32_t> out;
    for (size_t i = 0; i < count; ++i) out.push_back(uint32_t((count-1-i)*features/count));
    return out;
}

void sum(cs::RdsWork &out, const cs::RdsWork &add);

cs::RdsReply describe(const cs::RdsClient &client, Daemon &daemon, uint64_t dataset, bool fully_verified) {
    const auto deadline = Clock::now()+std::chrono::milliseconds(timeout_ms);
    cs::RdsRequest r;
    r.operation = RdsOperation::describe;
    r.dataset = dataset;
    r.deadline_ns = deadline_ns();
    cs::RdsWork measured{};
    while (Clock::now() < deadline) {
        auto reply = client.request(r);
        sum(measured, reply.work);
        if (reply.status == RdsStatus::ok && (!fully_verified || reply.source_verified)) {
            reply.work = measured;
            return reply;
        }
        if (reply.status != RdsStatus::ok && reply.status != RdsStatus::pending
            && reply.status != RdsStatus::unavailable) check(reply, "describe source");
        daemon.assert_running();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("timed out waiting for requested source metadata");
}

void sum(cs::RdsWork &out, const cs::RdsWork &add) {
    out.source_bytes += add.source_bytes;
    out.decoded_bytes += add.decoded_bytes;
    out.extent_bytes += add.extent_bytes;
    out.appended_bytes += add.appended_bytes;
    out.response_bytes += add.response_bytes;
    out.unused_bytes += add.unused_bytes;
}

void work(const cs::RdsWork &x) {
    std::printf(" source_bytes=%llu decoded_bytes=%llu extent_bytes=%llu appended_bytes=%llu"
                " response_bytes=%llu unused_bytes=%llu", (unsigned long long)x.source_bytes,
                (unsigned long long)x.decoded_bytes, (unsigned long long)x.extent_bytes,
                (unsigned long long)x.appended_bytes, (unsigned long long)x.response_bytes,
                (unsigned long long)x.unused_bytes);
}

cs::RdsReply fetch(const cs::RdsClient &client, Pack &pack, uint64_t features) {
    const size_t width = pack.panel.empty() ? features : pack.panel.size();
    const size_t rows = pack.cells.size(), offset_bytes = (rows+1)*sizeof(uint64_t);
    require(width && rows <= (cs::rds_max_reply_bytes-offset_bytes)/(width*12),
            "replay pack would exceed reply budget");
    auto &out = pack.result;
    out.offsets.resize(rows+1);
    out.indices.resize(width*rows);
    out.values.resize(width*rows);
    const cs::streaming::SparseBuffers buffers{
        out.values.data(), out.indices.data(), out.offsets.data(),
        out.values.size()*sizeof(double), out.indices.size()*sizeof(uint32_t), offset_bytes};
    auto request = pack.request(RdsOperation::read);
    request.deadline_ns = deadline_ns();
    const auto deadline = Clock::now()+std::chrono::milliseconds(timeout_ms);
    cs::RdsWork measured{};
    cs::RdsReply reply;
    do {
        reply = client.request(request, buffers);
        sum(measured, reply.work);
        if (reply.status != RdsStatus::pending) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (Clock::now() < deadline);
    reply.work = measured;
    check(reply, "read pack");
    require(reply.entries <= out.values.size() && out.offsets.back() == reply.entries,
            "unexpected replay result length");
    out.indices.resize(reply.entries);
    out.values.resize(reply.entries);
    return reply;
}

struct Oracle {
    struct Raw {
        std::vector<double> values;
        std::vector<int32_t> indices, offsets;
        std::vector<size_t> occurrence;
    };

    rds::RdsFile files[2];
    rds::ReadContext contexts[2];
    uint64_t index_bytes[2]{};

    void open(const Options &o, const fs::path &cache) {
        for (size_t i = 0; i < 2; ++i) {
            bool opened = false;
            for (const auto &file : fs::recursive_directory_iterator(cache)) {
                if (!file.is_regular_file()) continue;
                if (files[i].open(o.input[i].c_str(), file.path().c_str()) != rds::Status::ok) continue;
                index_bytes[i] = file.file_size();
                opened = true;
                break;
            }
            require(opened, "could not find the validated seek index written by the daemon");
            require(contexts[i].prepare_transfer(files[i], rds::TransferMode::numeric) == rds::Status::ok,
                    "prepare direct RDS oracle");
        }
    }

    Csr read(const Pack &pack, cs::RdsWork &stats) {
        Raw raw[2];
        std::vector<int32_t> rank;
        if (!pack.panel.empty()) {
            rank.assign(files[0].info().rows, -1);
            for (size_t f = 0; f < pack.panel.size(); ++f) rank.at(pack.panel[f]) = int32_t(f);
        }
        for (size_t i = 0; i < 2; ++i) {
            std::vector<rds::ColumnRange> ranges;
            for (size_t j = 0; j < pack.cells.size(); ++j) {
                if (pack.cells[j].dataset != datasets[i]) continue;
                require(pack.cells[j].row <= UINT32_MAX, "RDS columns out of range");
                ranges.push_back({uint32_t(pack.cells[j].row), 1});
                raw[i].occurrence.push_back(j);
            }
            if (ranges.empty()) continue;
            std::vector<rds::ReadRun> runs(ranges.size());
            rds::PreparedRead plan;
            require(files[i].prepare_read(ranges.data(), ranges.size(), {runs.data(), runs.size(), host},
                                          plan) == rds::Status::ok, "prepare indexed RDS read");
            const auto req = plan.requirements();
            require(req.entries <= (128u*1024u*1024u)/12, "raw oracle request exceeds scratch limit");
            auto &result = raw[i];
            result.values.resize(req.entries);
            result.indices.resize(req.entries);
            result.offsets.resize(req.offsets);
            rds::CscView view;
            const auto first = contexts[i].stats();
            require(contexts[i].read_into(plan, {result.values.data(), result.values.size(), host},
                {result.indices.data(), result.indices.size(), host},
                {result.offsets.data(), result.offsets.size(), host}, view) == rds::Status::ok,
                "execute indexed RDS read");
            const auto last = contexts[i].stats();
            stats.source_bytes += last.compressed_bytes-first.compressed_bytes;
            stats.decoded_bytes += last.decoded_bytes-first.decoded_bytes;
        }

        Csr out;
        size_t cursor[2]{};
        std::vector<std::pair<uint32_t, double>> row;
        out.offsets.push_back(0);
        for (size_t j = 0; j < pack.cells.size(); ++j) {
            const size_t i = pack.cells[j].dataset == datasets[0] ? 0 : 1;
            auto &r = raw[i];
            const size_t c = cursor[i]++;
            require(c < r.occurrence.size() && r.occurrence[c] == j, "restore direct oracle row order");
            row.clear();
            for (int32_t k = r.offsets[c]; k < r.offsets[c+1]; ++k) {
                const int32_t f = r.indices[k];
                const int32_t col = rank.empty() ? f : rank.at(size_t(f));
                if (col >= 0) row.push_back({uint32_t(col), r.values[k]});
            }
            std::sort(row.begin(), row.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            for (const auto &entry : row) {
                out.indices.push_back(entry.first);
                out.values.push_back(entry.second);
            }
            out.offsets.push_back(out.values.size());
        }
        return out;
    }
};

double quantile95(std::vector<double> samples) {
    require(!samples.empty(), "at least one latency sample");
    std::sort(samples.begin(), samples.end());
    return samples[size_t(std::ceil(0.95*samples.size()))-1];
}

void run(const Options &o) {
    Workspace storage(o.scratch, "cellshard-rds-replay");
    Workspace socket_space("/tmp", "cellshard-rds-socket");
    const fs::path manifest = storage.root/"inputs.tsv", cache = storage.root/"cache";
    const fs::path socket = socket_space.root/"daemon.sock";
    {
        std::ofstream output(manifest);
        for (size_t i = 0; i < 2; ++i) output << datasets[i] << '\t' << o.input[i].string() << '\n';
        output.close();
        require(output.good(), "write replay manifest");
    }
    fs::create_directory(cache);
    std::printf("lookahead=%u checkpoint_mib=%u packs=%u pack_cells=%zu compute_gap_ms=%u"
                " extent_cache_mib=%u full_index_first=%d os_page_cache=unmanaged source25_bytes=%llu"
                " source26_bytes=%llu\n", o.lookahead, o.spacing_mib, o.packs, pack_cells, o.compute_ms,
                o.extent_mib, o.full_index_first, (unsigned long long)fs::file_size(o.input[0]),
                (unsigned long long)fs::file_size(o.input[1]));

    Daemon daemon;
    cs::RdsClient client({socket.c_str(), nullptr, nullptr, nullptr, timeout_ms, timeout_ms});
    auto begin = Clock::now();
    daemon.start(o, manifest, cache, socket);
    const auto first = describe(client, daemon, datasets[1], false);
    const double describe_ms = ms(begin);
    Pack cold;
    cold.panel = panel(first.features);
    const size_t early_rows = std::min<uint64_t>(first.cells, 128);
    require(early_rows > 0, "empty first RDS dataset");
    for (size_t i = 0; i < early_rows; ++i) cold.cells.push_back({datasets[1], i, first.generation});
    const auto cold_reply = fetch(client, cold, first.features);
    std::printf("stage=first_slice elapsed_ms=%.3f describe_ms=%.3f source_verified=%d rows=%zu entries=%llu",
                ms(begin), describe_ms, cold_reply.source_verified, cold.cells.size(),
                (unsigned long long)cold_reply.entries);
    auto first_work = first.work;
    sum(first_work, cold_reply.work);
    work(first_work);
    std::putchar('\n');

    const auto index_start = Clock::now();
    const cs::RdsReply desc[2] = {describe(client, daemon, datasets[0], true),
                                  describe(client, daemon, datasets[1], true)};
    require(desc[0].cells && desc[1].cells && desc[0].features == desc[1].features
            && desc[0].feature_axis == desc[1].feature_axis && first.generation == desc[1].generation,
            "embryo replay requires a shared ordered feature axis and immutable files");
    cs::RdsWork describe_work;
    sum(describe_work, desc[0].work);
    sum(describe_work, desc[1].work);
    std::printf("stage=validated_sources elapsed_ms=%.3f since_start_ms=%.3f cells25=%llu cells26=%llu"
                " features=%llu", ms(index_start), ms(begin), (unsigned long long)desc[0].cells,
                (unsigned long long)desc[1].cells, (unsigned long long)desc[0].features);
    work(describe_work);
    std::putchar('\n');

    std::vector<Pack> packs(o.packs);
    uint64_t seed = 0x731486a921ca45d1ull;
    for (size_t p = 0; p < packs.size(); ++p) {
        auto &pack = packs[p];
        pack.id = p+1;
        pack.panel = cold.panel;
        if (p%2) std::rotate(pack.panel.begin(), pack.panel.begin()+pack.panel.size()/2, pack.panel.end());
        for (size_t i = 0; i < pack_cells; ++i) {
            const size_t dataset = sample(seed)%2;
            const uint64_t row = sample(seed)%desc[dataset].cells;
            pack.cells.push_back({datasets[dataset], row, desc[dataset].generation});
        }
        pack.cells[1] = pack.cells[0]; // Preserve repeated sampled occurrences.
    }

    std::vector<double> waits;
    cs::RdsWork reading, announcing;
    size_t announced = 0, backpressure = 0;
    auto announce_to = [&](size_t until) {
        for (; announced < std::min(packs.size(), until); ++announced) {
            const auto result = client.request(packs[announced].request(RdsOperation::announce));
            sum(announcing, result.work);
            if (result.status == RdsStatus::capacity) {
                ++backpressure;
                break;
            }
            check(result, "announce training pack");
        }
    };
    const auto replay_begin = Clock::now();
    double announce_ms = 0;
    for (size_t p = 0; p < packs.size(); ++p) {
        const auto t = Clock::now();
        announced = std::max(announced, p);
        if (o.lookahead) announce_to(p+o.lookahead);
        const auto demand = Clock::now();
        announce_ms += ms(t, demand);
        auto reply = fetch(client, packs[p], desc[0].features);
        const double wait = ms(demand);
        waits.push_back(wait);
        require(reply.source_verified && !reply.via_subprocess, "warm training should use the live daemon");
        sum(reading, reply.work);
        std::printf("stage=pack batch=%zu wait_ms=%.3f entries=%llu", p+1, wait, (unsigned long long)reply.entries);
        work(reply.work);
        std::putchar('\n');
        const auto next = Clock::now();
        announced = std::max(announced, p+1);
        if (o.lookahead) announce_to(p+1+o.lookahead);
        announce_ms += ms(next);
        if (p+1 < packs.size()) std::this_thread::sleep_for(std::chrono::milliseconds(o.compute_ms));
    }
    std::printf("stage=training elapsed_ms=%.3f wait_p95_ms=%.3f announce_ms=%.3f backpressure=%zu", ms(replay_begin),
                quantile95(waits), announce_ms, backpressure);
    sum(reading, announcing);
    work(reading);
    std::putchar('\n');

    auto tile_seed = cold;
    const auto seed_start = Clock::now();
    const auto seed_reply = fetch(client, tile_seed, desc[0].features);
    std::printf("stage=tile_seed elapsed_ms=%.3f entries=%llu", ms(seed_start), (unsigned long long)seed_reply.entries);
    work(seed_reply.work);
    std::putchar('\n');
    std::this_thread::sleep_for(std::chrono::milliseconds(o.compute_ms));

    auto tile_replay = cold;
    std::reverse(tile_replay.panel.begin(), tile_replay.panel.end());
    const auto tile_start = Clock::now();
    const auto tile_reply = fetch(client, tile_replay, desc[0].features);
    std::printf("stage=tile_replay elapsed_ms=%.3f entries=%llu", ms(tile_start), (unsigned long long)tile_reply.entries);
    work(tile_reply.work);
    std::putchar('\n');

    Pack broad;
    for (size_t i = 0; i < 8; ++i) broad.cells.push_back(packs.front().cells[i]);
    const auto broad_start = Clock::now();
    const auto broad_reply = fetch(client, broad, desc[0].features);
    std::printf("stage=broad_control elapsed_ms=%.3f entries=%llu", ms(broad_start),
                (unsigned long long)broad_reply.entries);
    work(broad_reply.work);
    std::putchar('\n');
    daemon.stop();

    const auto oracle_open = Clock::now();
    Oracle oracle;
    oracle.open(o, cache);
    std::printf("stage=index_reopen elapsed_ms=%.3f index25_bytes=%llu index26_bytes=%llu daemon_peak_rss_kib=%llu\n",
                ms(oracle_open), (unsigned long long)oracle.index_bytes[0],
                (unsigned long long)oracle.index_bytes[1], (unsigned long long)daemon.peak_rss_kib);
    cs::RdsWork direct, controls;
    std::vector<double> direct_waits;
    const auto first_expected = oracle.read(cold, controls);
    require(cold.result.exact(first_expected) && tile_seed.result.exact(first_expected)
            && tile_replay.result.exact(oracle.read(tile_replay, controls))
            && broad.result.exact(oracle.read(broad, controls)),
            "daemon control slices differ from exact indexed RDS oracle");
    for (const auto &pack : packs) {
        auto t = Clock::now();
        const auto expected = oracle.read(pack, direct);
        direct_waits.push_back(ms(t));
        require(pack.result.exact(expected), "daemon pack differs from exact indexed RDS oracle");
    }
    std::printf("stage=direct_indexed wait_p95_ms=%.3f", quantile95(direct_waits));
    work(direct);
    std::putchar('\n');

    cs::RdsClient fallback({socket.c_str(), o.executable.c_str(), manifest.c_str(), cache.c_str(),
                            timeout_ms, 250});
    const auto fallback_start = Clock::now();
    auto fallback_pack = cold;
    const auto fallback_reply = fetch(fallback, fallback_pack, desc[0].features);
    require(fallback_reply.via_subprocess && fallback_reply.source_verified
            && fallback_pack.result.exact(cold.result), "automatic subprocess fallback disagrees with daemon");
    std::printf("stage=fallback elapsed_ms=%.3f exact=1 via_subprocess=1", ms(fallback_start));
    work(fallback_reply.work);
    std::printf("\nexact=1\n");
}

} // namespace

int main(int argc, char **argv) {
    try {
        run(options(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "RDS serve replay: %s\n"
                     "usage: cellShardServeRdsReplay CELL_SHARD RDS25 RDS26 [--scratch DIR] "
                     "[--lookahead N] [--checkpoint-mib N] [--packs N] [--compute-ms N] "
                     "[--extent-cache-mib N] [--full-index-first]\n", error.what());
        return 1;
    }
}
