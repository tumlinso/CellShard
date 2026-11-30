#pragma once

#include <stdint.h>

namespace cellshard::serve {

inline constexpr uint32_t serve_fixture_rows = 2053, serve_fixture_cols = 6;
inline constexpr uint32_t serve_fixture_partition_boundary = 2050;

bool write_serve_archive_fixture(const char *path);
float serve_fixture_value(uint32_t row, uint32_t feature) noexcept;

} // namespace cellshard::serve
