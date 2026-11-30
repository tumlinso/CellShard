#pragma once

namespace cellshard::serve {

class RdsEngine;

int run_rds_daemon(const char *socket_path, RdsEngine &) noexcept;
int run_rds_subprocess(RdsEngine &) noexcept;

} // namespace cellshard::serve
