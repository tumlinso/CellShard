#include <CellShard/serve/preloaded_client.hh>
#include "../src/serve/preloaded_wire.hh"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

import cellerator.io;
import anndatapp;

namespace {

namespace io = cellerator::io;
namespace wire = cellshard::serve::preloaded_wire;
namespace socket_wire = cellshard::serve::wire;
using cellshard::serve::PreloadedClient;

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

struct Temp {
    Temp() {
        char name[] = "/tmp/cellshard-preloaded.XXXXXX";
        const char *dir = mkdtemp(name);
        check(dir != nullptr, "create test directory");
        root = dir;
    }
    ~Temp() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
    std::string root;
};

struct Process {
    ~Process() {
        if (pid <= 0) return;
        kill(pid, SIGTERM);
        for (unsigned i = 0; i < 50; ++i) {
            if (poll()) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    }

    bool poll() {
        if (pid <= 0) return true;
        pid_t done;
        do { done = waitpid(pid, &status, WNOHANG); } while (done < 0 && errno == EINTR);
        if (done != 0) pid = -1;
        if (done < 0) status = -1;
        return done != 0;
    }

    bool wait() {
        for (unsigned i = 0; i < 300; ++i) {
            if (poll()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    }

    pid_t pid = -1;
    int status = 0;
};

void start(Process &server, const char *exe, const char *kind, const std::string &source,
           const std::string &socket, const char *budget, const char *index = nullptr, bool grouped = true) {
    server.pid = fork();
    check(server.pid >= 0, "fork CellShard");
    if (server.pid) return;
    if (index) {
        execl(exe, exe, "serve-preloaded", kind, source.c_str(), "--socket", socket.c_str(),
              "--budget-mib", budget, "--index", index, static_cast<char *>(nullptr));
    } else if (grouped) {
        execl(exe, exe, "serve-preloaded", kind, source.c_str(), "--socket", socket.c_str(),
              "--budget-mib", budget, "--major", "columns", static_cast<char *>(nullptr));
    } else {
        execl(exe, exe, "serve-preloaded", kind, source.c_str(), "--socket", socket.c_str(),
              "--budget-mib", budget, static_cast<char *>(nullptr));
    }
    _exit(127);
}

void open_client(Process &server, const std::string &socket, PreloadedClient *client) {
    for (unsigned i = 0; i < 300; ++i) {
        check(!server.poll(), "CellShard exited while starting");
        if (client->open(socket.c_str()) == io::Status::ok) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("preloaded service did not become ready");
}

void write_text(const std::string &path, const char *text) {
    std::ofstream out(path);
    out << text;
    out.close();
    check(bool(out), "write fixture");
}

struct Arrays {
    struct Free {
        void operator()(void *p) const noexcept { std::free(p); }
    };

    explicit Arrays(const io::ReadPlan &plan)
        : values(std::malloc(plan.value_bytes)), indices(std::malloc(plan.index_bytes)),
          offsets(std::malloc(plan.offset_bytes)), sizes(plan) {
        check((!plan.value_bytes || values) && (!plan.index_bytes || indices)
            && (!plan.offset_bytes || offsets), "allocate matrix buffers");
    }

    io::Destination destination() noexcept {
        io::Destination out;
        out.buffers = {values.get(), indices.get(), offsets.get(),
                       sizes.value_bytes, sizes.index_bytes, sizes.offset_bytes};
        return out;
    }

    std::unique_ptr<void, Free> values, indices, offsets;
    io::ReadPlan sizes;
};

bool equal_bytes(const void *a, const void *b, size_t bytes) {
    return !bytes || std::memcmp(a, b, bytes) == 0;
}

struct AxisTable {
    AxisTable(const io::Source &source, io::Axis axis, io::Range range, io::ReadCounters *stats = nullptr) {
        check(source.axis_requirements && source.read_axis_into, "axis table callbacks");
        check(source.axis_requirements(source.context, axis, range, &info, nullptr) == io::Status::ok,
              "prepare axis table");
        row_offsets.resize(info.rows + 1);
        field_offsets.resize(info.fields + 1);
        text.resize(info.text_bytes);
        io::AxisRequirements read{};
        check(source.read_axis_into(source.context, axis, range,
                  {row_offsets.data(), row_offsets.size(), field_offsets.data(), field_offsets.size(),
                   text.data(), text.size()}, &read, stats) == io::Status::ok,
              "read axis table");
        check(read.rows == info.rows && read.fields == info.fields && read.text_bytes == info.text_bytes,
              "axis requirement and result sizes");
    }

    io::AxisRequirements info{};
    std::vector<uint64_t> row_offsets, field_offsets;
    std::vector<char> text;
};

void verify_axis(const io::Source &direct, const io::Source &remote, io::Axis axis, io::Range range) {
    const AxisTable expected(direct, axis, range);
    io::ReadCounters stats;
    const AxisTable actual(remote, axis, range, &stats);
    check(actual.row_offsets == expected.row_offsets && actual.field_offsets == expected.field_offsets
          && actual.text == expected.text, "remote axis parity");
    check((stats.valid & io::wire_bytes_valid) && stats.wire_bytes > actual.text.size(),
          "axis wire-byte counter");
}

void test_dense_service(const char *exe) {
    Temp temp;
    const auto path = temp.root + "/dense.h5ad";
    const auto socket = temp.root + "/dense.sock";
    const double values[] = {0, 1, 2, 3, 4, 10, 11, 12.25, -0.0, 14.25,
                             20, 21, 22.5, 23.5, 24.5, 30, 31, 32, 33, 34};
    auto data = anndatapp::AnnData::empty(4, 5);
    data.set_x(anndatapp::Array::borrow_dense(values, {4, 5}, {5, 1}));
    anndatapp::write_h5ad(path, data);

    io::Matrix file;
    const auto opened = io::open_matrix(path.c_str(), {}, &file);
    if (opened == io::Status::unsupported) {
        std::fprintf(stderr, "skipping dense test: Cellerator I/O AnnData provider unavailable\n");
        return;
    }
    check(opened == io::Status::ok, "open native dense AnnData");
    io::ReadContext context;
    check(context.prepare(file) == io::Status::ok, "prepare direct AnnData context");
    const auto direct = context.source();
    const io::Block block{{1, 2}, {2, 3}};
    io::ReadPlan plan{};
    check(direct.prepare && direct.read_into && direct.prepare(direct.context, block, &plan, nullptr) == io::Status::ok,
          "prepare direct dense subset");
    Arrays original(plan);
    io::MatrixView expected{};
    check(direct.read_into(direct.context, plan, original.destination(), &expected, nullptr) == io::Status::ok
          && expected.entries == 6 && plan.value_bytes == 6*sizeof(double)
          && expected.layout == io::Layout::dense && expected.value == io::ScalarType::f64,
          "read direct dense subset");
    const double known[] = {12.25, -0.0, 14.25, 22.5, 23.5, 24.5};
    check(equal_bytes(expected.values, known, sizeof(known)), "direct dense rectangle values");

    Process server;
    start(server, exe, "--source", path, socket, "32", nullptr, false);
    PreloadedClient client;
    open_client(server, socket, &client);
    const auto remote = client.source();
    check(remote.prepare && remote.read_into && !remote.major_lengths
          && remote.info.layout == io::Layout::dense && remote.info.rows == 4 && remote.info.columns == 5
          && remote.info.value == io::ScalarType::f64, "remote dense source descriptor");
    check(remote.prepare(remote.context, block, &plan, nullptr) == io::Status::ok
          && plan.entries == 6 && plan.value_bytes == sizeof(known), "prepare remote rectangle");

    double storage[12];
    for (double &item : storage) item = 715.25;
    io::Destination destination;
    destination.buffers.values = storage + 11;
    destination.row_stride_bytes = -6*ptrdiff_t(sizeof(double));
    destination.column_stride_bytes = -2*ptrdiff_t(sizeof(double));
    destination.backing = {storage, sizeof(storage), alignof(double), {cellerator::memory::domain::host}};
    io::MatrixView view{};
    check(remote.read_into(remote.context, plan, destination, &view, nullptr) == io::Status::ok
          && view.values == storage + 11 && view.row_stride_bytes == destination.row_stride_bytes
          && view.column_stride_bytes == destination.column_stride_bytes
          && view.validation == io::Validation::source_verified && view.entries == expected.entries,
          "remote dense subset into signed strides");
    const double want[] = {715.25, 24.5, 715.25, 23.5, 715.25, 22.5,
                           715.25, 14.25, 715.25, -0.0, 715.25, 12.25};
    check(equal_bytes(storage, want, sizeof(storage)), "dense signed strides preserve holes and bits");
}

int test_service(const char *exe) {
    Temp temp;
    const std::string path = temp.root + "/matrix.mtx";
    const std::string socket = temp.root + "/serve.sock";
    const std::string index = temp.root + "/matrix.index";
    write_text(path, "%%MatrixMarket matrix coordinate integer general\n"
                     "5 4 5\n"
                     "4 1 0\n2 1 9007199254740993\n2 1 -7\n"
                     "3 3 -5\n1 3 4\n");
    write_text(temp.root + "/features.tsv", "f1\nf2\t\tGene Expression\n"
                "f3\tThird\tPeaks\tchr1\t10\t20\nf4\tFourth\nf5\tFinal\t\n");
    write_text(temp.root + "/barcodes.tsv", "a-1\nb-1\nc-1\nd-1\n");

    io::Matrix file;
    io::OpenOptions options;
    options.allow_provisional = true;
    auto opened = io::open_mex(temp.root.c_str(), options, &file);
    if (opened == io::Status::unsupported) return 77;
    check(opened == io::Status::ok, "open native MEX forward reader");
    io::ReadContext context;
    check(context.prepare(file) == io::Status::ok, "prepare direct MEX reader");
    const auto direct = context.source();
    const io::Block block{{0, 5}, {0, 4}};
    io::ReadPlan full{};
    check(io::plan_block(direct.info, block, 5, &full) == io::Status::ok, "size direct MEX destination");
    Arrays original(full);
    io::MatrixView expected{};
    check(direct.read_next_into && direct.read_next_into(direct.context, 4, original.destination(),
          &expected, nullptr) == io::Status::ok, "read direct MEX matrix");
    check(expected.block.rows.count == 5 && expected.block.columns.count == 4 && expected.entries == 5,
          "direct shape and entries");
    check(expected.layout == io::Layout::csc && expected.value == io::ScalarType::i64
          && static_cast<const int64_t *>(expected.values)[1] == 9007199254740993ll,
          "lossless integer layout");

    PreloadedClient client;
    io::Source remote;
    io::ReadPlan slice{};
    {
        Process server;
        start(server, exe, "--mex", temp.root, socket, "32");
        open_client(server, socket, &client);
        remote = client.source();
        check(remote.prepare && remote.read_into && remote.major_lengths && remote.info.generation,
              "preloaded random access capabilities");
        check(remote.info.rows == direct.info.rows && remote.info.columns == direct.info.columns
              && remote.info.layout == direct.info.layout && remote.info.value == direct.info.value
              && remote.info.index == direct.info.index && remote.info.offset == direct.info.offset
              && remote.info.row_axis.role == direct.info.row_axis.role
              && remote.info.column_axis.role == direct.info.column_axis.role, "remote source descriptor");
        const auto service = client.service_info();
        check(service.startup_ns && service.retained_bytes >= full.value_bytes + full.index_bytes + full.offset_bytes
              && service.retained_bytes <= service.budget_bytes, "preload metric bounds");

        io::ReadPlan whole{};
        io::ReadCounters stats{};
        check(remote.prepare(remote.context, block, &whole, &stats) == io::Status::ok
              && (stats.valid & io::wire_bytes_valid) && stats.wire_bytes, "remote prepare metrics");
        Arrays received(whole);
        io::MatrixView actual{};
        check(remote.read_into(remote.context, whole, received.destination(), &actual, &stats) == io::Status::ok
              && actual.validation == io::Validation::source_verified && actual.entries == expected.entries,
              "read verified full remote matrix");
        check(whole.value_bytes == full.value_bytes && whole.index_bytes == full.index_bytes
              && whole.offset_bytes == full.offset_bytes
              && equal_bytes(actual.values, expected.values, whole.value_bytes)
              && equal_bytes(actual.indices, expected.indices, whole.index_bytes)
              && equal_bytes(actual.offsets, expected.offsets, whole.offset_bytes), "remote payload parity");
        check((stats.valid & io::wire_bytes_valid) && (stats.valid & io::provider_ns_valid)
              && stats.wire_bytes > whole.value_bytes + whole.index_bytes + whole.offset_bytes
              && client.last_round_trip_ns() > 0, "remote read counters");

        check(remote.prepare(remote.context, {{0, 5}, {1, 3}}, &slice, nullptr) == io::Status::ok
              && slice.entries == 2, "size slice with empty groups");
        Arrays part(slice);
        check(remote.read_into(remote.context, slice, part.destination(), &actual, nullptr) == io::Status::ok
              && actual.block.columns.first == 1 && actual.block.columns.count == 3
              && static_cast<const int64_t *>(actual.values)[0] == -5,
              "read rebased remote slice");
        const uint64_t offsets[] = {0, 0, 2, 2};
        for (size_t i = 0; i < 4; ++i)
            check(wire::index_at(actual.offsets, actual.offset, i) == offsets[i], "rebased sparse offsets");
        uint64_t lengths[3]{};
        check(remote.major_lengths(remote.context, {1, 3}, lengths, 3, nullptr) == io::Status::ok
              && lengths[0] == 0 && lengths[1] == 2 && lengths[2] == 0, "remote major lengths");
        io::MatrixView failure{};
        check(remote.read_into(remote.context, slice, {}, &failure, nullptr) == io::Status::capacity
              && !failure.values && !failure.indices && !failure.offsets, "short buffer publishes no view");
        verify_axis(direct, remote, io::Axis::row, {1, 4});
        verify_axis(direct, remote, io::Axis::column, {1, 3});
    }

    Arrays part(slice);
    io::MatrixView failure{};
    check(remote.read_into(remote.context, slice, part.destination(), &failure, nullptr) != io::Status::ok
          && !failure.values, "disconnected service publishes no view");

    io::IndexOptions index_options;
    index_options.grouped_axis = io::Axis::column;
    check(io::build_matrix_market_index(path.c_str(), index.c_str(), index_options) == io::Status::ok,
          "build exact MEX index");
    {
        Process server;
        start(server, exe, "--mex", temp.root, socket, "32", index.c_str());
        PreloadedClient restarted;
        open_client(server, socket, &restarted);
        const auto source = restarted.source();
        check(source.info.generation != remote.info.generation, "restart publishes a fresh generation");
        check(remote.read_into(remote.context, slice, part.destination(), &failure, nullptr) == io::Status::stale
              && !failure.values, "old generation rejected by restarted daemon");
    }

    const auto large = temp.root + "/over-budget.mtx";
    write_text(large, "%%MatrixMarket matrix coordinate integer general\n6000000 4 6000000\n");
    Process over_budget;
    start(over_budget, exe, "--source", large, socket, "32");
    check(over_budget.wait() && WIFEXITED(over_budget.status) && WEXITSTATUS(over_budget.status) == 1
          && !std::filesystem::exists(socket), "oversized source refused before service publication");
    return 0;
}

enum class Fake { wrong_length, short_read, dense };

bool fake_reply(int fd, wire::Operation op, Fake variant) {
    wire::Request request{};
    if (!socket_wire::receive_bytes(fd, &request, sizeof(request)) || request.operation != op) return false;
    wire::Reply reply{};
    reply.generation = 42;
    const bool dense = variant == Fake::dense;
    if (op == wire::Operation::describe) {
        wire::Description description{};
        description.rows = dense ? 2 : 3;
        description.columns = dense ? 3 : 2;
        description.layout = uint64_t(dense ? io::Layout::dense : io::Layout::csc);
        description.value = uint64_t(io::ScalarType::f64);
        description.index = uint64_t(dense ? io::ScalarType::invalid : io::ScalarType::i32);
        description.offset = uint64_t(dense ? io::ScalarType::invalid : io::ScalarType::i32);
        description.entries = dense ? 6 : 1;
        description.retained_bytes = dense ? 48 : 24;
        description.budget_bytes = 4096;
        reply.body_bytes = sizeof(description);
        return socket_wire::send_bytes(fd, &reply, sizeof(reply))
            && socket_wire::send_bytes(fd, &description, sizeof(description));
    }
    if (request.generation != 42) return false;
    reply.count = dense ? 6 : 1;
    reply.bytes = dense ? wire::Segments{6*sizeof(double), 0, 0}
                        : wire::Segments{sizeof(double), sizeof(int32_t), 2*sizeof(int32_t)};
    if (op == wire::Operation::prepare) return socket_wire::send_bytes(fd, &reply, sizeof(reply));
    reply.body_bytes = reply.bytes.first + reply.bytes.second + reply.bytes.third
        + (variant == Fake::wrong_length);
    if (!socket_wire::send_bytes(fd, &reply, sizeof(reply))) return false;
    const double values[] = {12.5, 2.5, 3.5, 4.5, 5.5, 6.5};
    if (dense) return socket_wire::send_bytes(fd, values, sizeof(values));
    return variant != Fake::short_read || socket_wire::send_bytes(fd, values, sizeof(double));
}

void test_protocol(Fake variant) {
    Temp temp;
    const auto path = temp.root + "/fake.sock";
    sockaddr_un address{};
    socklen_t bytes = 0;
    check(socket_wire::socket_address(path.c_str(), &address, &bytes), "fake socket address");
    const int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    check(listener >= 0, "fake socket");
    if (bind(listener, reinterpret_cast<const sockaddr *>(&address), bytes) != 0
        || listen(listener, 3) != 0) {
        close(listener);
        throw std::runtime_error("listen on fake socket");
    }

    Process child;
    child.pid = fork();
    if (child.pid == 0) {
        bool passed = true;
        for (const auto op : {wire::Operation::describe, wire::Operation::prepare, wire::Operation::read}) {
            const int fd = accept(listener, nullptr, nullptr);
            if (fd < 0) _exit(1);
            passed = fake_reply(fd, op, variant);
            close(fd);
            if (!passed) break;
        }
        _exit(passed ? 0 : 1);
    }
    close(listener);
    check(child.pid > 0, "fork fake service");

    PreloadedClient client;
    check(client.open(path.c_str()) == io::Status::ok, "describe fake service");
    const auto source = client.source();
    const bool dense = variant == Fake::dense;
    const io::Block block = dense ? io::Block{{0, 2}, {0, 3}} : io::Block{{0, 3}, {1, 1}};
    io::ReadPlan plan{};
    check(source.prepare(source.context, block, &plan, nullptr) == io::Status::ok,
          "size fake block");
    io::MatrixView view{};
    if (dense) {
        double storage[12]{};
        io::Destination destination;
        destination.buffers.values = storage + 11;
        destination.row_stride_bytes = -6*ptrdiff_t(sizeof(double));
        destination.column_stride_bytes = -2*ptrdiff_t(sizeof(double));
        destination.backing = {storage, sizeof(storage), alignof(double), {cellerator::memory::domain::host}};
        check(source.read_into(source.context, plan, destination, &view, nullptr) == io::Status::ok
              && view.values == storage + 11 && storage[11] == 12.5 && storage[9] == 2.5
              && storage[7] == 3.5 && storage[5] == 4.5 && storage[3] == 5.5 && storage[1] == 6.5
              && storage[0] == 0 && storage[10] == 0, "dense signed strides");
    } else {
        Arrays output(plan);
        const uint64_t marker = UINT64_MAX;
        std::memcpy(output.values.get(), &marker, sizeof(marker));
        check(source.read_into(source.context, plan, output.destination(), &view, nullptr) != io::Status::ok
              && !view.values && !view.indices && !view.offsets, "invalid frame publishes no view");
        if (variant == Fake::wrong_length)
            check(equal_bytes(output.values.get(), &marker, sizeof(marker)), "invalid lengths rejected before writing");
    }
    check(child.wait() && WIFEXITED(child.status) && WEXITSTATUS(child.status) == 0,
          "fake service completed all requests");
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    try {
        test_protocol(Fake::wrong_length);
        test_protocol(Fake::short_read);
        test_protocol(Fake::dense);
        test_dense_service(argv[1]);
        return test_service(argv[1]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "preloaded test: %s\n", e.what());
        return 1;
    }
}
