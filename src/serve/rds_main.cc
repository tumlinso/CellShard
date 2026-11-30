#include "rds_main.hh"

#include "rds_engine.hh"
#include "rds_rpc.hh"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

namespace {

bool integer(const char *text, uint64_t limit, uint64_t *out) noexcept {
    if (*text < '0' || *text > '9') return false;
    errno = 0;
    char *end = nullptr;
    const uint64_t n = strtoull(text, &end, 10);
    if (errno || *end || n > limit) return false;
    *out = n;
    return true;
}

} // namespace

int cellshard_rds_main(int argc, char **argv, bool one_shot) noexcept {
    using namespace cellshard::serve;
    constexpr uint64_t mib = 1024ull*1024;
    const char *manifest = nullptr, *cache = nullptr, *socket = nullptr;
    RdsOptions options;
    options.background = !one_shot;
    // A one-shot sizing request may be followed by a different process.
    options.early = !one_shot;
    if (one_shot) {
        options.lookahead = 0;
        options.cache_bytes = 0;
    }
    bool valid = true;
    for (int i = 0; valid && i < argc;) {
        const char *flag = argv[i++];
        if (!__builtin_strcmp(flag, "--full-index-first")) {
            options.early = false;
            continue;
        }
        if (i == argc) { valid = false; break; }
        const char *arg = argv[i++];
        uint64_t n = 0;
        if (!__builtin_strcmp(flag, "--manifest") && !manifest) manifest = arg;
        else if (!__builtin_strcmp(flag, "--cache-dir") && !cache) cache = arg;
        else if (!__builtin_strcmp(flag, "--socket") && !socket && !one_shot) socket = arg;
        else if (!__builtin_strcmp(flag, "--lookahead") && integer(arg, 4, &n))
            options.lookahead = uint32_t(n);
        else if (!__builtin_strcmp(flag, "--extent-cache-mib") && integer(arg, 1024, &n))
            options.cache_bytes = n*mib;
        else if (!__builtin_strcmp(flag, "--checkpoint-mib") && integer(arg, 1024, &n) && n)
            options.checkpoint_spacing = n*mib;
        else valid = false;
    }
    if (!valid || !manifest || !*manifest || !cache || !*cache || (!one_shot && (!socket || !*socket))) {
        fprintf(stderr, "cellshard: expected --manifest FILE --cache-dir DIR%s\n",
                one_shot ? "" : " --socket PATH");
        return 2;
    }
    RdsEngine engine;
    const auto opened = engine.open(manifest, cache, options);
    if (opened != RdsStatus::ok) {
        fprintf(stderr, "cellshard: could not open RDS manifest or cache (status %u)\n", unsigned(opened));
        return 1;
    }
    return one_shot ? run_rds_subprocess(engine) : run_rds_daemon(socket, engine);
}
