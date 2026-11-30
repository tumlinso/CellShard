#include "preloaded_server.hh"
#include "preloaded_wire.hh"
#include "socket_server.hh"

#include <stdio.h>
#include <stdlib.h>
#include <sys/random.h>

import cellerator.io;

namespace cellshard::serve {
namespace {

namespace pw = preloaded_wire;
namespace io = cellerator::io;
using io::Axis;
using io::Layout;
using io::Status;

const void *at(const void *bytes, size_t position) noexcept {
    return position ? static_cast<const unsigned char *>(bytes)+position : bytes;
}

void *at(void *bytes, size_t position) noexcept {
    return const_cast<void *>(at(static_cast<const void *>(bytes), position));
}

bool selected_axis(Axis axis) noexcept { return axis == Axis::row || axis == Axis::column; }

io::Range axis_range(const io::Block &block, Axis axis) noexcept {
    return axis == Axis::row ? block.rows : block.columns;
}

bool same_range(io::Range a, io::Range b) noexcept { return a.first == b.first && a.count == b.count; }

bool empty(pw::Segments b) noexcept { return !b.first && !b.second && !b.third; }

bool read_generation(uint64_t *generation) noexcept {
    for (;;) {
        const auto bytes = getrandom(generation, sizeof(*generation), 0);
        if (bytes < 0 && errno == EINTR) continue;
        if (bytes != ssize_t(sizeof(*generation))) return false;
        if (*generation) return true;
    }
}

struct AxisTable {
    uint64_t *rows = nullptr, *fields = nullptr;
    char *text = nullptr;
    ~AxisTable() {
        free(text);
        free(fields);
        free(rows);
    }
};

class Resident {
public:
    explicit Resident(size_t budget) noexcept : budget_(budget) {}
    Resident(const Resident &) = delete;
    Resident &operator=(const Resident &) = delete;
    ~Resident() {
        free(matrix_.offsets);
        free(matrix_.indices);
        free(matrix_.values);
    }

    Status load(const char *input, bool mex, io::OpenOptions options) noexcept;
    void serve(int fd) const noexcept;
    size_t retained_bytes() const noexcept { return retained_; }
    uint64_t startup_ns() const noexcept { return startup_ns_; }
    void finish_startup(uint64_t started) noexcept { startup_ns_ = pw::now()-started; }

private:
    void *allocate(size_t bytes) noexcept {
        if (!bytes || bytes > budget_-scratch_-retained_) return nullptr;
        void *data = malloc(bytes);
        if (data) retained_ += bytes;
        return data;
    }
    Status allocate_matrix(const io::ReadPlan &plan) noexcept;
    Status load_forward(const io::Source &source, const io::ReadPlan &plan) noexcept;
    Status load_axis(const io::Source &source, Axis axis, AxisTable &table) noexcept;

    void matrix_request(int fd, const pw::Request &, uint64_t started, bool size_only) const noexcept;
    void axis_request(int fd, const pw::Request &, uint64_t started, bool size_only) const noexcept;
    void lengths_request(int fd, const pw::Request &, uint64_t started) const noexcept;

    io::MatrixInfo info_{};
    io::Buffers matrix_{};
    AxisTable row_table_, column_table_;
    size_t budget_, retained_ = 0, scratch_ = 0;
    uint64_t entries_ = 0, startup_ns_ = 0;
};

Status Resident::allocate_matrix(const io::ReadPlan &plan) noexcept {
    size_t bytes = 0;
    if (__builtin_add_overflow(plan.value_bytes, plan.index_bytes, &bytes)
        || __builtin_add_overflow(bytes, plan.offset_bytes, &bytes)
        || bytes > budget_-scratch_) return Status::capacity;
    matrix_ = {allocate(plan.value_bytes), allocate(plan.index_bytes), allocate(plan.offset_bytes),
               plan.value_bytes, plan.index_bytes, plan.offset_bytes};
    if ((plan.value_bytes && !matrix_.values) || (plan.index_bytes && !matrix_.indices)
        || (plan.offset_bytes && !matrix_.offsets)) return Status::capacity;
    return Status::ok;
}

Status Resident::load_forward(const io::Source &source, const io::ReadPlan &plan) noexcept {
    // The provider reports the file's declared entry count at open. Each
    // batch writes once to the resident arrays, with offsets adjusted in place.
    const Axis major = io::major_axis(info_.layout);
    const Axis minor = major == Axis::row ? Axis::column : Axis::row;
    const uint64_t majors = axis_range(plan.block, major).count;
    const auto minor_range = axis_range(plan.block, minor);
    const size_t value_width = io::scalar_bytes(info_.value);
    const size_t index_width = io::scalar_bytes(info_.index);
    const size_t offset_width = io::scalar_bytes(info_.offset);
    uint64_t next = 0, used = 0;
    while (next < majors) {
        const size_t value_pos = size_t(used)*value_width;
        const size_t index_pos = size_t(used)*index_width;
        const size_t offset_pos = size_t(next)*offset_width;
        const io::Destination into{{at(matrix_.values, value_pos), at(matrix_.indices, index_pos),
                                    at(matrix_.offsets, offset_pos), plan.value_bytes-value_pos,
                                    plan.index_bytes-index_pos, plan.offset_bytes-offset_pos}};
        io::MatrixView view{};
        Status status = source.read_next_into(source.context, majors-next, into, &view, nullptr);
        if (status == Status::end) return Status::invalid_data;
        if (status != Status::ok) return status;
        const io::Range actual = axis_range(view.block, major);
        if (!actual.count || actual.first != next || actual.count > majors-next
            || !same_range(axis_range(view.block, minor), minor_range) || view.entries > plan.entries-used
            || view.layout != info_.layout || view.value != info_.value || view.index != info_.index
            || view.offset != info_.offset || view.values != into.buffers.values
            || view.indices != into.buffers.indices || view.offsets != into.buffers.offsets)
            return Status::invalid_data;
        const bool rebased = pw::with_integer(info_.offset, [&]<class Offset>() noexcept {
            auto *offsets = static_cast<Offset *>(into.buffers.offsets);
            if (offsets[0] || uint64_t(offsets[actual.count]) != view.entries) return false;
            for (uint64_t i = 0; i < actual.count; ++i)
                if (offsets[i] > offsets[i+1]) return false;
            for (uint64_t i = 0; i <= actual.count; ++i)
                offsets[i] = Offset(used+uint64_t(offsets[i]));
            return true;
        });
        if (!rebased) return Status::invalid_data;
        next += actual.count;
        used += view.entries;
    }
    if (!majors) __builtin_memset(matrix_.offsets, 0, offset_width);
    if (used != plan.entries) return Status::invalid_data;
    // Allow the provider to confirm the trailer even if the last group fit
    // exactly into the preceding destination.
    uint64_t terminal = 0;
    io::MatrixView end{};
    const io::Destination empty{{nullptr, nullptr, &terminal, 0, 0, offset_width}};
    const Status status = source.read_next_into(source.context, 1, empty, &end, nullptr);
    if (status == Status::end)
        return end.validation == io::Validation::source_verified ? Status::ok : Status::invalid_data;
    return status == Status::ok ? Status::invalid_data : status;
}

Status Resident::load_axis(const io::Source &source, Axis axis, AxisTable &table) noexcept {
    const uint64_t extent = axis == Axis::row ? info_.rows : info_.columns;
    io::AxisRequirements need{};
    Status status = source.axis_requirements(source.context, axis, {0, extent}, &need, nullptr);
    if (status == Status::unsupported) return Status::ok;
    if (status != Status::ok) return status;
    if (need.rows != extent || need.rows >= SIZE_MAX/sizeof(uint64_t)
        || need.fields >= SIZE_MAX/sizeof(uint64_t)) return Status::invalid_data;
    table.rows = static_cast<uint64_t *>(allocate((need.rows+1)*sizeof(uint64_t)));
    table.fields = static_cast<uint64_t *>(allocate((need.fields+1)*sizeof(uint64_t)));
    table.text = static_cast<char *>(allocate(need.text_bytes));
    if (!table.rows || !table.fields || (need.text_bytes && !table.text)) return Status::capacity;
    const io::AxisBuffers output{table.rows, need.rows+1, table.fields, need.fields+1,
                                 table.text, need.text_bytes};
    io::AxisRequirements loaded{};
    status = source.read_axis_into(source.context, axis, {0, extent}, output, &loaded, nullptr);
    if (status != Status::ok) return status;
    if (loaded.rows != need.rows || loaded.fields != need.fields || loaded.text_bytes != need.text_bytes
        || !pw::offsets_valid(table.rows, need.rows, need.fields)
        || !pw::offsets_valid(table.fields, need.fields, need.text_bytes)) return Status::invalid_data;
    return Status::ok;
}

Status Resident::load(const char *input, bool mex, io::OpenOptions options) noexcept {
    io::Matrix file;
    io::ReadContext worker;
    Status status = mex ? io::open_mex(input, options, &file) : io::open_matrix(input, options, &file);
    if (status != Status::ok) return status;
    io::WorkerOptions provision{};
    if (provision.scratch_bytes > budget_/4) provision.scratch_bytes = budget_/4;
    if (provision.group_entries > budget_/64) provision.group_entries = budget_/64;
    status = worker.prepare(file, provision);
    if (status != Status::ok) return status;
    const io::Source source = worker.source();
    info_ = source.info;
    scratch_ = source.capabilities.retained_scratch_bytes;
    if (scratch_ < provision.scratch_bytes) scratch_ = provision.scratch_bytes;
    if (scratch_ > budget_) return Status::capacity;
    const io::Block whole{{0, info_.rows}, {0, info_.columns}};
    io::ReadPlan plan{};
    const bool seekable = source.prepare && source.read_into;
    if (seekable) status = source.prepare(source.context, whole, &plan, nullptr);
    else if (source.read_next_into && info_.layout != Layout::dense && info_.stored_entries_known)
        status = io::plan_block(info_, whole, info_.stored_entries, &plan);
    else status = Status::unsupported;
    if (status != Status::ok) return status;
    io::ReadPlan exact{};
    status = io::plan_block(info_, whole, plan.entries, &exact);
    if (status != Status::ok) return status;
    if (exact.generation != plan.generation || exact.entries != plan.entries
        || exact.value_bytes != plan.value_bytes || exact.index_bytes != plan.index_bytes
        || exact.offset_bytes != plan.offset_bytes || !same_range(plan.block.rows, whole.rows)
        || !same_range(plan.block.columns, whole.columns)) return Status::invalid_data;
    if ((status = allocate_matrix(plan)) != Status::ok) return status;
    entries_ = plan.entries;
    if (seekable) {
        io::MatrixView view{};
        const io::Destination output{matrix_};
        status = source.read_into(source.context, plan, output, &view, nullptr);
        if (status != Status::ok) return status;
        const auto native = io::make_view(info_, plan, output);
        if (view.validation != native.validation || view.layout != native.layout
            || view.value != native.value || view.index != native.index || view.offset != native.offset
            || !same_range(view.block.rows, whole.rows) || !same_range(view.block.columns, whole.columns)
            || view.entries != native.entries || view.values != native.values
            || view.indices != native.indices || view.offsets != native.offsets
            || view.row_stride_bytes != native.row_stride_bytes || view.column_stride_bytes != native.column_stride_bytes)
            return Status::invalid_data;
    } else if ((status = load_forward(source, plan)) != Status::ok) return status;
    if (info_.layout != Layout::dense && !pw::sparse_payload_valid(info_, plan, matrix_))
        return Status::invalid_data;
    if (source.axis_requirements && source.read_axis_into) {
        if ((status = load_axis(source, Axis::row, row_table_)) != Status::ok) return status;
        if ((status = load_axis(source, Axis::column, column_table_)) != Status::ok) return status;
    }
    if (!read_generation(&info_.generation)) return Status::io_error;
    return Status::ok;
}

bool send_header(int fd, pw::Reply reply, uint64_t started, Status status) noexcept {
    if (status != Status::ok) {
        reply.count = 0;
        reply.bytes = {};
        reply.body_bytes = 0;
    }
    reply.status = uint64_t(status);
    reply.service_ns = pw::now()-started;
    return wire::send_bytes(fd, &reply, sizeof(reply));
}

template<class Offset>
bool send_rebased(int fd, const Offset *offsets, size_t n) noexcept {
    const Offset start = offsets[0];
    if (!start) return wire::send_bytes(fd, offsets, n*sizeof(Offset));
    Offset buffer[4096/sizeof(Offset)];
    constexpr size_t capacity = sizeof(buffer)/sizeof(Offset);
    while (n) {
        const size_t count = n < capacity ? n : capacity;
        for (size_t i = 0; i < count; ++i) buffer[i] = Offset(offsets[i]-start);
        if (!wire::send_bytes(fd, buffer, count*sizeof(Offset))) return false;
        offsets += count;
        n -= count;
    }
    return true;
}

void Resident::matrix_request(int fd, const pw::Request &request, uint64_t started, bool size_only) const noexcept {
    const io::Block block = pw::block(request);
    pw::Reply reply{};
    reply.generation = info_.generation;
    if (request.axis || (size_only && !empty(request.capacity)) || !io::block_fits(info_, block)) {
        send_header(fd, reply, started, Status::invalid_argument);
        return;
    }
    const Axis major = io::major_axis(info_.layout);
    const auto range = axis_range(block, major);
    uint64_t first = 0, entries = 0;
    if (selected_axis(major)) {
        first = pw::index_at(matrix_.offsets, info_.offset, range.first);
        entries = pw::index_at(matrix_.offsets, info_.offset, range.first+range.count)-first;
    }
    io::ReadPlan plan{};
    Status status = io::plan_block(info_, block, entries, &plan);
    reply.count = plan.entries;
    reply.bytes = pw::numeric_segments(plan);
    size_t bytes = 0;
    if (status == Status::ok && (!pw::segment_size(reply.bytes, &bytes)
        || (!size_only && !pw::capacity_fits(reply.bytes, request.capacity)))) status = Status::capacity;
    if (status != Status::ok || size_only) {
        send_header(fd, reply, started, status);
        return;
    }
    reply.body_bytes = bytes;
    if (!send_header(fd, reply, started, Status::ok) || !bytes) return;

    const size_t width = io::scalar_bytes(info_.value);
    if (info_.layout == Layout::dense) {
        const size_t full_row = size_t(info_.columns)*width;
        const size_t row_bytes = size_t(block.columns.count)*width;
        const auto *data = static_cast<const unsigned char *>(matrix_.values)
            + size_t(block.rows.first)*full_row + size_t(block.columns.first)*width;
        if (row_bytes == full_row) {
            wire::send_bytes(fd, data, bytes);
            return;
        }
        for (uint64_t i = 0; i < block.rows.count; ++i)
            if (!wire::send_bytes(fd, data+size_t(i)*full_row, row_bytes)) return;
        return;
    }

    if (wire::send_bytes(fd, at(matrix_.values, size_t(first)*width), plan.value_bytes)
        && wire::send_bytes(fd, at(matrix_.indices, size_t(first)*io::scalar_bytes(info_.index)), plan.index_bytes)) {
        pw::with_integer(info_.offset, [&]<class Offset>() noexcept {
            return send_rebased(fd, static_cast<const Offset *>(matrix_.offsets)+range.first,
                                size_t(range.count)+1);
        });
    }
}

void Resident::axis_request(int fd, const pw::Request &request, uint64_t started, bool size_only) const noexcept {
    pw::Reply reply{};
    reply.generation = info_.generation;
    const Axis axis = Axis(request.axis);
    const auto block = pw::block(request);
    const auto range = axis_range(block, axis);
    const auto other = axis_range(block, axis == Axis::row ? Axis::column : Axis::row);
    if (request.axis > uint64_t(Axis::column) || !selected_axis(axis) || other.first || other.count
        || (size_only && !empty(request.capacity))
        || !io::range_fits(range, axis == Axis::row ? info_.rows : info_.columns)) {
        send_header(fd, reply, started, Status::invalid_argument);
        return;
    }
    const auto &table = axis == Axis::row ? row_table_ : column_table_;
    if (!table.rows) {
        send_header(fd, reply, started, Status::unsupported);
        return;
    }
    const auto first = table.rows[range.first];
    const auto last = table.rows[range.first+range.count];
    const auto text_first = table.fields[first];
    const io::AxisRequirements needs{size_t(range.count), size_t(last-first),
                                    size_t(table.fields[last]-text_first)};
    reply.count = needs.fields;
    size_t bytes = 0;
    const bool fits = pw::axis_segments(needs, &reply.bytes) && pw::segment_size(reply.bytes, &bytes)
        && (size_only || pw::capacity_fits(reply.bytes, request.capacity));
    if (!fits || size_only) {
        send_header(fd, reply, started, fits ? Status::ok : Status::capacity);
        return;
    }
    reply.body_bytes = bytes;
    if (send_header(fd, reply, started, Status::ok)
        && send_rebased(fd, table.rows+range.first, needs.rows+1)
        && send_rebased(fd, table.fields+first, needs.fields+1))
        wire::send_bytes(fd, at(table.text, size_t(text_first)), needs.text_bytes);
}

void Resident::lengths_request(int fd, const pw::Request &request, uint64_t started) const noexcept {
    pw::Reply reply{};
    reply.generation = info_.generation;
    const Axis axis = io::major_axis(info_.layout);
    if (!selected_axis(axis)) {
        send_header(fd, reply, started, Status::unsupported);
        return;
    }
    const auto block = pw::block(request);
    const auto range = axis_range(block, axis);
    const auto other = axis_range(block, axis == Axis::row ? Axis::column : Axis::row);
    if (request.axis || other.first || other.count || request.capacity.second || request.capacity.third
        || !io::range_fits(range, axis == Axis::row ? info_.rows : info_.columns)) {
        send_header(fd, reply, started, Status::invalid_argument);
        return;
    }
    if (range.count > pw::max_body_bytes/sizeof(uint64_t)
        || range.count > request.capacity.first/sizeof(uint64_t)) {
        send_header(fd, reply, started, Status::capacity);
        return;
    }
    reply.count = range.count;
    reply.bytes.first = reply.body_bytes = range.count*sizeof(uint64_t);
    if (!send_header(fd, reply, started, Status::ok)) return;
    pw::with_integer(info_.offset, [&]<class Offset>() noexcept {
        const auto *offsets = static_cast<const Offset *>(matrix_.offsets)+range.first;
        uint64_t lengths[512];
        for (uint64_t start = 0; start < range.count;) {
            const size_t count = range.count-start < 512 ? size_t(range.count-start) : 512;
            for (size_t i = 0; i < count; ++i)
                lengths[i] = uint64_t(offsets[start+i+1]-offsets[start+i]);
            if (!wire::send_bytes(fd, lengths, count*sizeof(uint64_t))) return false;
            start += count;
        }
        return true;
    });
}

void Resident::serve(int fd) const noexcept {
    pw::Request request{};
    if (!wire::receive_bytes(fd, &request, sizeof(request)) || request.protocol != pw::version) return;
    const uint64_t started = pw::now();
    pw::Reply reply{};
    reply.generation = info_.generation;
    if (request.operation == pw::Operation::describe) {
        if (request.generation || request.axis || request.row_first || request.row_count
            || request.column_first || request.column_count || !empty(request.capacity)) {
            send_header(fd, reply, started, Status::invalid_argument);
            return;
        }
        const uint64_t axes = (row_table_.rows ? 1u : 0u) | (column_table_.rows ? 2u : 0u);
        const pw::Description description{info_.rows, info_.columns, info_.row_axis.id, info_.column_axis.id,
            uint64_t(info_.row_axis.role), uint64_t(info_.column_axis.role), uint64_t(info_.layout),
            uint64_t(info_.value), uint64_t(info_.index), uint64_t(info_.offset), entries_, axes,
            startup_ns_, retained_, budget_};
        reply.body_bytes = sizeof(description);
        if (send_header(fd, reply, started, Status::ok))
            wire::send_bytes(fd, &description, sizeof(description));
        return;
    }
    if (request.generation != info_.generation) {
        send_header(fd, reply, started, Status::stale);
        return;
    }
    switch (request.operation) {
        case pw::Operation::prepare: matrix_request(fd, request, started, true); return;
        case pw::Operation::read: matrix_request(fd, request, started, false); return;
        case pw::Operation::axis_requirements: axis_request(fd, request, started, true); return;
        case pw::Operation::read_axis: axis_request(fd, request, started, false); return;
        case pw::Operation::major_lengths: lengths_request(fd, request, started); return;
        default: send_header(fd, reply, started, Status::invalid_argument);
    }
}

bool budget_bytes(const char *text, size_t *bytes) noexcept {
    if (text[0] < '0' || text[0] > '9') return false;
    char *end = nullptr;
    errno = 0;
    const unsigned long long amount = strtoull(text, &end, 10);
    constexpr size_t mib = 1024u*1024u;
    if (errno || *end || !amount || amount > SIZE_MAX/mib) return false;
    *bytes = size_t(amount)*mib;
    return true;
}

} // namespace

int preloaded_main(int argc, char **argv) noexcept {
    const char *input = nullptr, *socket_path = nullptr;
    bool mex = false;
    size_t budget = 0;
    io::OpenOptions options{};
    for (int i = 0; i < argc; i += 2) {
        if (i+1 == argc) return 2;
        const char *arg = argv[i], *value = argv[i+1];
        if (!__builtin_strcmp(arg, "--source") || !__builtin_strcmp(arg, "--mex")) {
            if (input) return 2;
            input = value;
            mex = !__builtin_strcmp(arg, "--mex");
        } else if (!__builtin_strcmp(arg, "--socket")) socket_path = value;
        else if (!__builtin_strcmp(arg, "--budget-mib")) {
            if (!budget_bytes(value, &budget)) return 2;
        } else if (!__builtin_strcmp(arg, "--index")) options.index_path = value;
        else if (!__builtin_strcmp(arg, "--matrix")) options.array = value;
        else if (!__builtin_strcmp(arg, "--major")) {
            if (!__builtin_strcmp(value, "rows")) options.grouped_axis = Axis::row;
            else if (!__builtin_strcmp(value, "columns")) options.grouped_axis = Axis::column;
            else return 2;
        } else return 2;
    }
    if (!input || !socket_path || !budget) return 2;
    // A grouped text source may be read before EOF during startup, while
    // the resident generation is still private.
    options.allow_provisional = !options.index_path && (mex || selected_axis(options.grouped_axis));
    const uint64_t start = pw::now();
    Resident resident(budget);
    const Status status = resident.load(input, mex, options);
    if (status != Status::ok) {
        fprintf(stderr, "cellshard serve-preloaded: preload failed (I/O status %u)\n", unsigned(status));
        return 1;
    }
    resident.finish_startup(start);
    fprintf(stderr, "cellshard serve-preloaded: startup_ns=%llu retained_bytes=%zu budget_bytes=%zu\n",
            static_cast<unsigned long long>(resident.startup_ns()), resident.retained_bytes(), budget);
    return serve_connections(socket_path, [](int fd, void *context) noexcept {
        static_cast<const Resident *>(context)->serve(fd);
    }, &resident);
}

} // namespace cellshard::serve

int cellshard_preloaded_main(int argc, char **argv) noexcept {
    return cellshard::serve::preloaded_main(argc, argv);
}
