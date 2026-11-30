#include <CellShard/serve/preloaded_client.hh>

#include "preloaded_wire.hh"
#include <unistd.h>

namespace cellshard::serve {
namespace {

namespace io = cellerator::io;
namespace pw = preloaded_wire;
using io::Status;
using pw::Operation;
using pw::Reply;
using pw::Request;
using pw::Segments;

bool same_segments(Segments a, Segments b) noexcept {
    return a.first == b.first && a.second == b.second && a.third == b.third;
}

struct Exchange {
    uint64_t &elapsed;
    uint64_t start = pw::now();
    int fd = -1;
    Reply reply{};

    ~Exchange() {
        if (fd >= 0) close(fd);
        const uint64_t end = pw::now();
        elapsed = start && end >= start ? end-start : 0;
    }

    void account(io::ReadCounters *counters) const noexcept {
        if (counters) {
            counters->wire_bytes = sizeof(Request) + sizeof(Reply) + reply.body_bytes;
            counters->provider_ns = reply.service_ns;
            counters->valid = io::wire_bytes_valid
                | (reply.service_ns ? uint32_t(io::provider_ns_valid) : 0u);
        }
    }

    Status run(const char *path, const Request &request, io::ReadCounters *counters) noexcept {
        sockaddr_un address{};
        socklen_t bytes = 0;
        if (!wire::socket_address(path, &address, &bytes)) return Status::invalid_argument;
        fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0 || !wire::set_timeout(fd, 5)
            || connect(fd, reinterpret_cast<const sockaddr *>(&address), bytes) != 0
            || !wire::same_user(fd, geteuid())
            || !wire::send_bytes(fd, &request, sizeof(request))
            || !wire::receive_bytes(fd, &reply, sizeof(reply))) return Status::io_error;
        size_t payload = 0;
        if (reply.protocol != pw::version || reply.status > uint64_t(Status::io_error)
            || reply.body_bytes > pw::max_body_bytes || !pw::segment_size(reply.bytes, &payload))
            return Status::invalid_data;
        if (reply.status) {
            if (reply.body_bytes || reply.count || payload) return Status::invalid_data;
            account(counters);
            return Status(reply.status);
        }
        if (!reply.generation || (request.generation && reply.generation != request.generation))
            return Status::stale;
        return Status::ok;
    }
};

Request numeric_request(Operation op, uint64_t generation, io::Block block, Segments capacity = {}) noexcept {
    return {pw::version, op, generation, block.rows.first, block.rows.count,
            block.columns.first, block.columns.count, 0, capacity};
}

Request axis_request(Operation op, uint64_t generation, io::Axis axis, io::Range range,
                     Segments capacity = {}) noexcept {
    const io::Block block = axis == io::Axis::row ? io::Block{range, {}} : io::Block{{}, range};
    return {pw::version, op, generation, block.rows.first, block.rows.count,
            block.columns.first, block.columns.count, uint64_t(axis), capacity};
}

Status check_axis(const io::MatrixInfo &info, unsigned mask, io::Axis axis, io::Range range) noexcept {
    if (axis != io::Axis::row && axis != io::Axis::column) return Status::invalid_argument;
    const bool is_row = axis == io::Axis::row;
    if (!(mask & (is_row ? 1u : 2u))) return Status::unsupported;
    return io::range_fits(range, is_row ? info.rows : info.columns) ? Status::ok : Status::invalid_argument;
}

bool axis_reply(const Reply &reply, io::Range range, io::AxisRequirements *requirements,
                size_t *payload) noexcept {
    if (range.count >= pw::max_body_bytes/sizeof(uint64_t)
        || reply.count >= pw::max_body_bytes/sizeof(uint64_t)
        || (!range.count && reply.count) || (!reply.count && reply.bytes.third)) return false;
    const io::AxisRequirements req{size_t(range.count), size_t(reply.count), size_t(reply.bytes.third)};
    Segments expected{};
    if (!pw::axis_segments(req, &expected) || !same_segments(reply.bytes, expected)
        || !pw::segment_size(expected, payload)) return false;
    *requirements = req;
    return true;
}

bool receive_dense(int fd, const io::ReadPlan &plan, const io::MatrixView &view,
                   void *destination) noexcept {
    if (!plan.value_bytes) return true;
    const size_t item = io::scalar_bytes(view.value);
    const size_t rows = size_t(plan.block.rows.count), columns = size_t(plan.block.columns.count);
    const size_t row_bytes = columns*item;
    const ptrdiff_t row_stride = view.row_stride_bytes, column_stride = view.column_stride_bytes;
    if (column_stride == ptrdiff_t(item)) {
        if (row_stride == ptrdiff_t(row_bytes))
            return wire::receive_bytes(fd, destination, plan.value_bytes);
        auto *values = static_cast<unsigned char *>(destination);
        for (size_t row = 0; row < rows; ++row)
            if (!wire::receive_bytes(fd, values+ptrdiff_t(row)*row_stride, row_bytes)) return false;
        return true;
    }

    unsigned char scratch[16u*1024u];
    const size_t chunk = sizeof(scratch)/item;
    auto *values = static_cast<unsigned char *>(destination);
    for (size_t row = 0; row < rows; ++row) {
        auto *row_start = values+ptrdiff_t(row)*row_stride;
        size_t column = 0;
        while (column < columns) {
            const size_t n = columns-column < chunk ? columns-column : chunk;
            if (!wire::receive_bytes(fd, scratch, n*item)) return false;
            for (size_t j = 0; j < n; ++j)
                __builtin_memcpy(row_start+ptrdiff_t(column+j)*column_stride, scratch+j*item, item);
            column += n;
        }
    }
    return true;
}

} // namespace

io::Status PreloadedClient::open(const char *socket_path) noexcept {
    Exchange exchange{round_trip_ns_};
    const auto status = exchange.run(socket_path, Request{pw::version, Operation::describe}, nullptr);
    if (status != Status::ok) return status;
    const auto &reply = exchange.reply;
    pw::Description d{};
    if (reply.count || reply.body_bytes != sizeof(d) || !same_segments(reply.bytes, {}))
        return Status::invalid_data;
    if (!wire::receive_bytes(exchange.fd, &d, sizeof(d))) return Status::io_error;
    if (d.layout > uint64_t(io::Layout::csc) || !d.value || d.value > uint64_t(io::ScalarType::f64)
        || d.index > uint64_t(io::ScalarType::f64) || d.offset > uint64_t(io::ScalarType::f64)
        || d.row_role > uint64_t(io::AxisRole::features) || d.column_role > uint64_t(io::AxisRole::features)
        || d.axes > 3 || d.retained_bytes > d.budget_bytes) return Status::invalid_data;
    const io::MatrixInfo info{d.rows, d.columns, reply.generation,
        {d.row_axis, io::AxisRole(d.row_role)}, {d.column_axis, io::AxisRole(d.column_role)},
        io::Layout(d.layout), io::ScalarType(d.value), io::ScalarType(d.index), io::ScalarType(d.offset),
        d.entries, true};
    if (info.layout == io::Layout::dense ? d.index || d.offset
                                       : !pw::integer_type(info.index) || !pw::integer_type(info.offset))
        return Status::invalid_data;
    io::ReadPlan full{};
    if (io::plan_block(info, {{0, info.rows}, {0, info.columns}}, d.entries, &full) != Status::ok
        || full.entries != d.entries || full.value_bytes > d.retained_bytes
        || full.index_bytes > d.retained_bytes-full.value_bytes
        || full.offset_bytes > d.retained_bytes-full.value_bytes-full.index_bytes)
        return Status::invalid_data;

    socket_path_ = socket_path;
    info_ = info;
    service_ = {d.startup_ns, d.retained_bytes, d.budget_bytes};
    axes_ = unsigned(d.axes);
    return Status::ok;
}

io::Source PreloadedClient::source() noexcept {
    if (!socket_path_) return {};
    return {this, info_, {}, prepare_fn, read_fn, nullptr,
            info_.layout != io::Layout::dense ? lengths_fn : nullptr,
            axes_ ? axis_requirements_fn : nullptr, axes_ ? read_axis_fn : nullptr};
}

io::Status PreloadedClient::prepare_fn(void *context, io::Block block, io::ReadPlan *plan,
                                       io::ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &self = *static_cast<PreloadedClient *>(context);
    if (!plan) return Status::invalid_argument;
    io::ReadPlan found{};
    auto status = io::plan_block(self.info_, block, 0, &found);
    if (status != Status::ok) return status;
    const auto request = numeric_request(Operation::prepare, self.info_.generation, block);
    Exchange exchange{self.round_trip_ns_};
    status = exchange.run(self.socket_path_, request, counters);
    if (status != Status::ok) return status;
    const auto &reply = exchange.reply;
    if (reply.body_bytes || reply.count > self.info_.stored_entries
        || io::plan_block(self.info_, block, reply.count, &found) != Status::ok
        || reply.count != found.entries || !same_segments(reply.bytes, pw::numeric_segments(found)))
        return Status::invalid_data;
    exchange.account(counters);
    *plan = found;
    return Status::ok;
}

io::Status PreloadedClient::read_fn(void *context, const io::ReadPlan &plan, io::Destination dest,
                                    io::MatrixView *out, io::ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &self = *static_cast<PreloadedClient *>(context);
    if (!out) return Status::invalid_argument;
    if (plan.generation != self.info_.generation) return Status::stale;
    if (plan.entries > self.info_.stored_entries) return Status::invalid_argument;
    io::ReadPlan expected{};
    auto status = io::plan_block(self.info_, plan.block, plan.entries, &expected);
    if (status != Status::ok) return status;
    const Segments segments = pw::numeric_segments(expected);
    if (expected.entries != plan.entries || !same_segments(segments, pw::numeric_segments(plan)))
        return Status::invalid_argument;
    size_t payload = 0;
    if (!pw::segment_size(segments, &payload)) return Status::capacity;
    status = io::check_destination(self.info_, expected, dest);
    if (status != Status::ok) return status;
    const auto b = dest.buffers;
    const auto request = numeric_request(Operation::read, plan.generation, plan.block, segments);
    Exchange exchange{self.round_trip_ns_};
    status = exchange.run(self.socket_path_, request, counters);
    if (status != Status::ok) return status;
    const auto &reply = exchange.reply;
    if (reply.count != expected.entries || reply.body_bytes != payload || !same_segments(reply.bytes, segments))
        return Status::invalid_data;

    const auto view = io::make_view(self.info_, expected, dest);
    if (view.layout == io::Layout::dense) {
        if (!receive_dense(exchange.fd, expected, view, b.values)) return Status::io_error;
    } else {
        if (!wire::receive_bytes(exchange.fd, b.values, expected.value_bytes)
            || !wire::receive_bytes(exchange.fd, b.indices, expected.index_bytes)
            || !wire::receive_bytes(exchange.fd, b.offsets, expected.offset_bytes)) return Status::io_error;
        if (!pw::sparse_payload_valid(self.info_, expected, b)) return Status::invalid_data;
    }
    exchange.account(counters);
    *out = view;
    return Status::ok;
}

io::Status PreloadedClient::lengths_fn(void *context, io::Range range, uint64_t *out,
                                       size_t capacity, io::ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &self = *static_cast<PreloadedClient *>(context);
    const auto &info = self.info_;
    const bool csr = info.layout == io::Layout::csr;
    if (!io::range_fits(range, csr ? info.rows : info.columns)
        || (range.count && (!out || reinterpret_cast<uintptr_t>(out)%alignof(uint64_t))))
        return Status::invalid_argument;
    if (range.count > capacity || range.count > pw::max_body_bytes/sizeof(uint64_t)) return Status::capacity;
    const size_t bytes = size_t(range.count)*sizeof(uint64_t);
    const io::Block block = csr ? io::Block{range, {}} : io::Block{{}, range};
    const auto request = numeric_request(Operation::major_lengths, info.generation, block, {bytes});
    Exchange exchange{self.round_trip_ns_};
    const auto status = exchange.run(self.socket_path_, request, counters);
    if (status != Status::ok) return status;
    const auto &reply = exchange.reply;
    if (reply.count != range.count || reply.body_bytes != bytes || !same_segments(reply.bytes, {bytes}))
        return Status::invalid_data;
    if (!wire::receive_bytes(exchange.fd, out, bytes)) return Status::io_error;
    uint64_t remaining = info.stored_entries;
    for (uint64_t i = 0; i < range.count; ++i) {
        if (out[i] > remaining) return Status::invalid_data;
        remaining -= out[i];
    }
    exchange.account(counters);
    return Status::ok;
}

io::Status PreloadedClient::axis_requirements_fn(void *context, io::Axis axis, io::Range range,
                                                io::AxisRequirements *out, io::ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &self = *static_cast<PreloadedClient *>(context);
    if (!out) return Status::invalid_argument;
    auto status = check_axis(self.info_, self.axes_, axis, range);
    if (status != Status::ok) return status;
    const auto request = axis_request(Operation::axis_requirements, self.info_.generation, axis, range);
    Exchange exchange{self.round_trip_ns_};
    status = exchange.run(self.socket_path_, request, counters);
    if (status != Status::ok) return status;
    io::AxisRequirements req{};
    size_t payload = 0;
    if (exchange.reply.body_bytes || !axis_reply(exchange.reply, range, &req, &payload))
        return Status::invalid_data;
    exchange.account(counters);
    *out = req;
    return Status::ok;
}

io::Status PreloadedClient::read_axis_fn(void *context, io::Axis axis, io::Range range, io::AxisBuffers buffers,
                                        io::AxisRequirements *out, io::ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &self = *static_cast<PreloadedClient *>(context);
    if (!out) return Status::invalid_argument;
    auto status = check_axis(self.info_, self.axes_, axis, range);
    if (status != Status::ok) return status;
    const size_t max_offsets = pw::max_body_bytes/sizeof(uint64_t);
    const Segments capacity{
        buffers.row_capacity < max_offsets ? buffers.row_capacity*sizeof(uint64_t) : pw::max_body_bytes,
        buffers.field_capacity < max_offsets ? buffers.field_capacity*sizeof(uint64_t) : pw::max_body_bytes,
        buffers.text_capacity < pw::max_body_bytes ? buffers.text_capacity : pw::max_body_bytes};
    const auto request = axis_request(Operation::read_axis, self.info_.generation, axis, range, capacity);
    Exchange exchange{self.round_trip_ns_};
    status = exchange.run(self.socket_path_, request, counters);
    if (status != Status::ok) return status;
    const auto &reply = exchange.reply;
    io::AxisRequirements req{};
    size_t payload = 0;
    if (!axis_reply(reply, range, &req, &payload) || reply.body_bytes != payload
        || !pw::capacity_fits(reply.bytes, capacity)) return Status::invalid_data;
    status = io::check_axis_buffers(req, buffers);
    if (status != Status::ok) return status;
    if (!wire::receive_bytes(exchange.fd, buffers.row_offsets, size_t(reply.bytes.first))
        || !wire::receive_bytes(exchange.fd, buffers.field_offsets, size_t(reply.bytes.second))
        || !wire::receive_bytes(exchange.fd, buffers.text, size_t(reply.bytes.third))) return Status::io_error;
    if (!pw::offsets_valid(buffers.row_offsets, req.rows, req.fields)
        || !pw::offsets_valid(buffers.field_offsets, req.fields, req.text_bytes)) return Status::invalid_data;
    exchange.account(counters);
    *out = req;
    return Status::ok;
}

} // namespace cellshard::serve
