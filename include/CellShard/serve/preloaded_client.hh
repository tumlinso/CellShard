#pragma once

#include <Cellerator/io/source.hh>

namespace cellshard::serve {

struct PreloadedServiceInfo {
    uint64_t startup_ns = 0, retained_bytes = 0, budget_bytes = 0;
};

// A client context borrows the socket pathname and keeps the described
// generation. Keep both at stable addresses until all source calls finish.
// Each worker uses a separate context. No result is published on failure.
class PreloadedClient {
public:
    cellerator::io::Status open(const char *socket_path) noexcept;
    cellerator::io::Source source() noexcept;
    PreloadedServiceInfo service_info() const noexcept { return service_; }
    uint64_t last_round_trip_ns() const noexcept { return round_trip_ns_; }

private:
    static cellerator::io::Status prepare_fn(void *, cellerator::io::Block,
        cellerator::io::ReadPlan *, cellerator::io::ReadCounters *) noexcept;
    static cellerator::io::Status read_fn(void *, const cellerator::io::ReadPlan &,
        cellerator::io::Destination, cellerator::io::MatrixView *, cellerator::io::ReadCounters *) noexcept;
    static cellerator::io::Status lengths_fn(void *, cellerator::io::Range, uint64_t *,
        size_t, cellerator::io::ReadCounters *) noexcept;
    static cellerator::io::Status axis_requirements_fn(void *, cellerator::io::Axis,
        cellerator::io::Range, cellerator::io::AxisRequirements *, cellerator::io::ReadCounters *) noexcept;
    static cellerator::io::Status read_axis_fn(void *, cellerator::io::Axis, cellerator::io::Range,
        cellerator::io::AxisBuffers, cellerator::io::AxisRequirements *, cellerator::io::ReadCounters *) noexcept;

    const char *socket_path_ = nullptr;
    cellerator::io::MatrixInfo info_{};
    PreloadedServiceInfo service_{};
    unsigned axes_ = 0;
    uint64_t round_trip_ns_ = 0;
};

} // namespace cellshard::serve
