#include "rds_engine.hh"
#include "archive_source.hh"
#include "rds_tiles.hh"

#include <Cellerator/memory/view.hh>
#include <Cellerator/tensor/base/compressed.hh>

#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <new>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

import cellerator.io.rds;

namespace cellshard::serve {
namespace {

namespace rds = cellerator::io::rds;
namespace mem = cellerator::memory;
constexpr mem::placement host{mem::domain::host};
constexpr size_t max_sources = 256, max_lookahead = 4;
constexpr size_t decode_entries = rds_max_reply_bytes/(sizeof(double)+sizeof(int32_t));
constexpr size_t first_poll_ns = 2000000;
constexpr size_t max_axis_bytes = 16u<<20;
constexpr uint32_t staged_entries = (8u<<20)/(sizeof(double)+sizeof(int32_t));
constexpr uint32_t extent_max_tiles = 65536;

enum class Phase : uint8_t { unopened, waiting, scanning, indexed, failed };
enum class Pack : uint8_t { empty, queued, preparing, ready, cancelled };

struct Axis {
    rds::AxisName *names = nullptr;
    char *text = nullptr;
    uint32_t count = 0;
    uint64_t hash = 0;
    bool loaded = false;
    ~Axis() { free(names); free(text); }
};

struct Source {
    RdsEngine::State *owner = nullptr;
    char path[PATH_MAX]{}, index[PATH_MAX]{}, lock[PATH_MAX]{}, extent[PATH_MAX]{};
    uint64_t id = 0, generation = 0;
    SourceStamp stamp{};
    rds::LiveFile live;
    rds::RdsFile indexed;
    ExtentStore store;
    Axis axis;
    pthread_t thread{};
    bool started = false;
    Phase phase = Phase::unopened;
    RdsStatus error = RdsStatus::io_error;
    bool foreground = false, announced = false, inflating = false;
    bool extent_open = false;
    uint64_t reported_compressed = 0, reported_decoded = 0;
};

struct Row {
    uint32_t source, row, logical;
    bool cached = false;
};

struct Match {
    uint32_t panel_col;
    uint32_t input;
};

struct Output {
    uint64_t *offsets = nullptr;
    uint32_t *indices = nullptr;
    double *values = nullptr;
    size_t capacity = 0;
    bool allocate(size_t rows, size_t entries) noexcept {
        capacity = entries;
        offsets = static_cast<uint64_t *>(malloc((rows+1)*sizeof(*offsets)));
        indices = static_cast<uint32_t *>(malloc(entries*sizeof(*indices)));
        values = static_cast<double *>(malloc(entries*sizeof(*values)));
        return offsets && indices && values;
    }
    ~Output() { free(offsets); free(indices); free(values); }
};

struct Workspace {
    Row rows[rds_max_cells];
    rds::ColumnRange ranges[rds_max_cells];
    rds::ReadRun runs[rds_max_cells];
    int32_t offsets[rds_max_cells+1];
    size_t begins[rds_max_cells];
    uint32_t lengths[rds_max_cells];
    double *values = nullptr;
    int32_t *indices = nullptr;
    uint32_t *selection = nullptr;
    Match *matches = nullptr;
    ExtentPosting *directory = nullptr;
    uint16_t posting_rows[rds_tile_rows];
    uint64_t posting_values[rds_tile_rows], row_heads[rds_tile_rows], cache_offsets[rds_tile_rows+1];
    Output physical;
    rds::ReadContext indexed;
    rds::LiveReadContext live;
    ~Workspace() { free(values); free(indices); free(selection); free(matches); free(directory); }
    bool allocate(bool caching) noexcept {
        values = static_cast<double *>(malloc(decode_entries*sizeof(*values)));
        indices = static_cast<int32_t *>(malloc(decode_entries*sizeof(*indices)));
        selection = static_cast<uint32_t *>(malloc(rds_max_panel*sizeof(*selection)));
        matches = static_cast<Match *>(malloc(rds_max_panel*sizeof(*matches)));
        if (caching) directory = static_cast<ExtentPosting *>(malloc(rds_max_panel*sizeof(*directory)));
        return values && indices && selection && matches && (directory || !caching) &&
            physical.allocate(rds_max_cells, decode_entries);
    }
};

struct StagedTile {
    Source *source = nullptr;
    uint32_t first = 0, rows = 0, features = 0, entries = 0;
    int32_t offsets[rds_tile_rows+1];
    int32_t *indices = nullptr;
    double *values = nullptr;
    uint32_t *feature_cursors = nullptr;
    ExtentPosting *postings = nullptr;
    uint16_t *rows_out = nullptr;
    uint64_t *values_out = nullptr;
    bool allocate() noexcept {
        indices = static_cast<int32_t *>(malloc(staged_entries*sizeof(*indices)));
        values = static_cast<double *>(malloc(staged_entries*sizeof(*values)));
        feature_cursors = static_cast<uint32_t *>(malloc(rds_max_panel*sizeof(*feature_cursors)));
        postings = static_cast<ExtentPosting *>(malloc(rds_max_panel*sizeof(*postings)));
        rows_out = static_cast<uint16_t *>(malloc(staged_entries*sizeof(*rows_out)));
        values_out = static_cast<uint64_t *>(malloc(staged_entries*sizeof(*values_out)));
        return indices && values && feature_cursors && postings && rows_out && values_out;
    }
    ~StagedTile() {
        free(indices); free(values); free(feature_cursors);
        free(postings); free(rows_out); free(values_out);
    }
};

struct Slot {
    Pack pack = Pack::empty;
    RdsRequest request{};
    RdsCell cells[rds_max_pack_cells];
    uint32_t *panel = nullptr;
    Output output;
    RdsReply reply{};
    uint64_t serial = 0;
    ~Slot() { free(panel); }
};

uint64_t now() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}

bool expired(uint64_t deadline) noexcept { return deadline && now() >= deadline; }

bool stamp(const char *path, SourceStamp &s) noexcept {
    struct stat v{};
    if (stat(path, &v) || !S_ISREG(v.st_mode) || v.st_size < 0) return false;
    s = {uint64_t(v.st_dev), uint64_t(v.st_ino), uint64_t(v.st_size),
         uint64_t(v.st_mtim.tv_sec), uint64_t(v.st_mtim.tv_nsec),
         uint64_t(v.st_ctim.tv_sec), uint64_t(v.st_ctim.tv_nsec), 0};
    return true;
}

bool unchanged(const Source &s) noexcept {
    SourceStamp v{};
    return stamp(s.path, v) && !__builtin_memcmp(&v, &s.stamp, sizeof(v));
}

uint64_t hash_bytes(uint64_t x, const void *data, size_t n) noexcept {
    const auto *b = static_cast<const unsigned char *>(data);
    for (size_t j = 0; j < n; ++j) x = (x ^ b[j])*1099511628211ull;
    return x;
}

constexpr uint64_t hash_init = 14695981039346656037ull;

void add_work(RdsWork &a, const RdsWork &b) noexcept {
    a.source_bytes += b.source_bytes; a.decoded_bytes += b.decoded_bytes;
    a.extent_bytes += b.extent_bytes; a.appended_bytes += b.appended_bytes;
    a.response_bytes += b.response_bytes; a.unused_bytes += b.unused_bytes;
}

RdsStatus translate(rds::Status status) noexcept {
    switch (status) {
    case rds::Status::ok: return RdsStatus::ok;
    case rds::Status::invalid_argument: return RdsStatus::invalid_argument;
    case rds::Status::insufficient_capacity: return RdsStatus::capacity;
    case rds::Status::stale_index: return RdsStatus::stale_source;
    case rds::Status::invalid_index:
    case rds::Status::invalid_format:
    case rds::Status::unsupported: return RdsStatus::invalid_data;
    case rds::Status::not_ready: return RdsStatus::pending;
    case rds::Status::cancelled: return RdsStatus::unavailable;
    default: return RdsStatus::io_error;
    }
}

template<class T, class Before>
void sort(T *a, size_t n, Before before) noexcept {
    auto down = [&](size_t root, size_t end) noexcept {
        for (size_t child = 2*root+1; child < end; child = 2*root+1) {
            if (child+1 < end && before(a[child], a[child+1])) ++child;
            if (!before(a[root], a[child])) break;
            const auto x = a[root]; a[root] = a[child]; a[child] = x;
            root = child;
        }
    };
    for (size_t j = n/2; j; --j) down(j-1, n);
    for (size_t j = n; j > 1; --j) {
        const auto x = a[0]; a[0] = a[j-1]; a[j-1] = x;
        down(0, j-1);
    }
}

bool same_axis(const Axis &a, const Axis &b) noexcept {
    if (&a == &b) return true;
    if (!a.hash || a.hash != b.hash || a.count != b.count) return false;
    for (uint32_t i = 0; i < a.count; ++i) {
        const auto &x = a.names[i], &y = b.names[i];
        if (x.size != y.size || x.encoding != y.encoding ||
            !x.text || !y.text || __builtin_memcmp(x.text, y.text, x.size))
            return false;
    }
    return true;
}

bool same_requests(const RdsRequest &a, const RdsRequest &b) noexcept {
    if (a.cell_count != b.cell_count || a.panel_count != b.panel_count) return false;
    if (a.cell_count && __builtin_memcmp(a.cells, b.cells, a.cell_count*sizeof(RdsCell))) return false;
    return !a.panel_count || !__builtin_memcmp(a.panel, b.panel, a.panel_count*sizeof(uint32_t));
}

bool fits_reply(uint64_t entries, size_t rows) noexcept {
    return entries <= (rds_max_reply_bytes - (rows+1)*sizeof(uint64_t))/
        (sizeof(double)+sizeof(uint32_t));
}

RdsStatus copy_reply(const Output &output, size_t rows, uint64_t entries,
                     streaming::SparseBuffers b) noexcept {
    const size_t ob = (rows+1)*sizeof(*output.offsets), ib = entries*sizeof(*output.indices),
                 vb = entries*sizeof(*output.values);
    if (!b.offsets || b.offset_bytes < ob || b.index_bytes < ib || b.value_bytes < vb ||
        (entries && (!b.indices || !b.values))) return RdsStatus::capacity;
    __builtin_memcpy(b.offsets, output.offsets, ob);
    if (entries) {
        __builtin_memcpy(b.indices, output.indices, ib);
        __builtin_memcpy(b.values, output.values, vb);
    }
    return RdsStatus::ok;
}

} // namespace

struct RdsEngine::State {
    RdsOptions options{};
    Source *sources = nullptr;
    size_t count = 0;
    Workspace front, prep;
    Output preview, combined;
    RdsCell combined_cells[2*rds_max_pack_cells];
    RdsCell preview_cells[rds_max_cells];
    uint32_t *preview_panel = nullptr;
    RdsRequest preview_request{};
    RdsReply preview_reply{};
    bool preview_ready = false;
    Slot slots[max_lookahead];
    uint64_t serial = 0, unused = 0;
    uint64_t cache_total = 0, appended = 0;
    RdsWork discarded{};
    StagedTile tile;
    pthread_t scheduler{};
    pthread_mutex_t state_lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t axis_lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t extent_lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t changed;
    bool stopping = false, scheduler_started = false, changed_ready = false;
    unsigned demand = 0;

    ~State() {
        for (size_t i = 0; i < count; ++i) sources[i].~Source();
        free(sources);
        free(preview_panel);
        if (changed_ready) pthread_cond_destroy(&changed);
        pthread_mutex_destroy(&axis_lock);
        pthread_mutex_destroy(&extent_lock);
        pthread_mutex_destroy(&state_lock);
    }

    size_t source(uint64_t id) const noexcept {
        for (size_t j = 0; j < count; ++j)
            if (sources[j].id == id) return j;
        return count;
    }

    void phase(Source &s, Phase value, RdsStatus err = RdsStatus::ok) noexcept {
        pthread_mutex_lock(&state_lock);
        s.phase = value; s.error = err;
        if (value != Phase::scanning) s.inflating = false;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&state_lock);
    }

    bool stop_requested() noexcept {
        pthread_mutex_lock(&state_lock);
        const bool stop = stopping;
        pthread_mutex_unlock(&state_lock);
        return stop;
    }

    void start(Source &s) noexcept;
    bool prepare_wait() noexcept;
    RdsStatus join(Slot &, uint64_t deadline) noexcept;
    void schedule() noexcept;
    RdsStatus await(Source &, Workspace &, const RdsRequest &, rds::FileInfo &,
                    bool &verified, bool names, RdsWork &) noexcept;
    RdsReply materialize(const RdsRequest &, Workspace &, Output &, bool foreground) noexcept;
    RdsReply describe(const RdsRequest &) noexcept;
    void clear_slot(Slot &, bool unused_pack) noexcept;
    void report_scan(Source &, RdsWork &) noexcept;
    RdsStatus prepare_axis(Source &, Workspace &, rds::FileInfo, bool from_index,
                           RdsWork &) noexcept;
    RdsStatus check_sources(const RdsRequest &, bool &verified) noexcept;
    bool combine(Slot &, Slot &, RdsWork &attempt) noexcept;
    ExtentStatus open_extent(Source &, bool create) noexcept;
    RdsStatus cached_rows(Source &, const RdsRequest &, Workspace &, size_t lo,
                          size_t hi, size_t &physical_count, RdsWork &) noexcept;
    void stage_tile(Source &, Workspace &, size_t ranges, rds::FileInfo) noexcept;
    void write_tile() noexcept;
};

namespace {

void pause_poll() noexcept {
    const timespec t{0, first_poll_ns};
    nanosleep(&t, nullptr);
}

bool open_alternate_index(Source &s) noexcept {
    // The daemon may have built the same generation with different spacing.
    const char *base = s.index + __builtin_strlen(s.index);
    while (base != s.index && base[-1] != '/') --base;
    const size_t dir_bytes = size_t(base-s.index);
    if (!dir_bytes) return false;
    char path[PATH_MAX];
    __builtin_memcpy(path, s.index, dir_bytes);
    path[dir_bytes] = 0;
    DIR *directory = opendir(path);
    if (!directory) return false;
    bool opened = false;
    while (const auto *entry = readdir(directory)) {
        const auto *name = entry->d_name;
        const size_t n = __builtin_strlen(name);
        if (n < 25 || dir_bytes+n >= sizeof(path) ||
            __builtin_memcmp(name, base, 17) ||
            __builtin_memcmp(name+n-7, ".rdsidx", 7) ||
            !__builtin_strcmp(name, base)) continue;
        __builtin_memcpy(path+dir_bytes, name, n+1);
        if (s.indexed.open(s.path, path) == rds::Status::ok) { opened = true; break; }
    }
    closedir(directory);
    return opened;
}

int priority(const Source &s) noexcept {
    return s.foreground ? 2 : s.announced ? 1 : 0;
}

bool continue_scan(void *context) noexcept {
    auto &s = *static_cast<Source *>(context);
    auto &owner = *s.owner;
    pthread_mutex_lock(&owner.state_lock);
    // At a scanner gate the previous inflate chunk is finished. Keep one
    // permit per backing device so a demanded scan takes over at this boundary.
    s.inflating = false;
    pthread_cond_broadcast(&owner.changed);
    while (!owner.stopping) {
        bool run = true;
        for (size_t j = 0; j < owner.count; ++j) {
            const auto &other = owner.sources[j];
            if (&other == &s || other.stamp.device != s.stamp.device ||
                (other.phase != Phase::waiting && other.phase != Phase::scanning)) continue;
            if (other.inflating || priority(other) > priority(s) ||
                (priority(other) == priority(s) && &other < &s)) {
                run = false;
                break;
            }
        }
        if (run) break;
        pthread_cond_wait(&owner.changed, &owner.state_lock);
    }
    const bool run = !owner.stopping;
    s.inflating = run;
    pthread_mutex_unlock(&owner.state_lock);
    return run;
}

void *scan_source(void *context) noexcept {
    auto &s = *static_cast<Source *>(context);
    auto &owner = *s.owner;
    if (!unchanged(s)) {
        owner.phase(s, Phase::failed, RdsStatus::stale_source);
        return nullptr;
    }
    // One process publishes this source's index, including fallback processes.
    const int l = open(s.lock, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (l < 0) {
        owner.phase(s, Phase::failed, RdsStatus::io_error);
        return nullptr;
    }
    bool held = false;
    while (!owner.stop_requested()) {
        if (access(s.index, F_OK) == 0) {
            const auto result = s.indexed.open(s.path, s.index);
            if (result == rds::Status::ok) owner.phase(s, Phase::indexed);
            else owner.phase(s, Phase::failed, translate(result));
            break;
        }
        if (errno != ENOENT) {
            owner.phase(s, Phase::failed, RdsStatus::io_error);
            break;
        }
        if (!owner.options.background && open_alternate_index(s)) {
            owner.phase(s, Phase::indexed);
            break;
        }
        if (!held) {
            if (flock(l, LOCK_EX | LOCK_NB) == 0) held = true;
            else if (errno != EWOULDBLOCK && errno != EINTR) {
                owner.phase(s, Phase::failed, RdsStatus::io_error);
                break;
            }
            // The previous owner may have published between the probe and lock.
            if (held) continue;
            pause_poll();
            continue;
        }
        auto result = s.live.open(s.path);
        if (result != rds::Status::ok) {
            owner.phase(s, Phase::failed, translate(result));
            break;
        }
        owner.phase(s, Phase::scanning);
        rds::IoStats work{};
        result = s.live.scan(s.index, owner.options.checkpoint_spacing, work, continue_scan, &s);
        if (result != rds::Status::ok) {
            owner.phase(s, Phase::failed, translate(result));
            break;
        }
    }
    close(l);
    return nullptr;
}

void *scheduler_main(void *context) noexcept {
    static_cast<RdsEngine::State *>(context)->schedule();
    return nullptr;
}

void destroy_state(RdsEngine::State *state) noexcept {
    state->~State();
    free(state);
}

} // namespace

void RdsEngine::State::start(Source &s) noexcept {
    // state_lock is held by the caller. A started source stays address-stable.
    if (s.phase != Phase::unopened) return;
    s.phase = Phase::waiting;
    s.started = pthread_create(&s.thread, nullptr, scan_source, &s) == 0;
    if (!s.started) { s.phase = Phase::failed; s.error = RdsStatus::io_error; }
}

void RdsEngine::State::report_scan(Source &s, RdsWork &work) noexcept {
    pthread_mutex_lock(&state_lock);
    if (s.phase != Phase::unopened && s.phase != Phase::waiting) {
        const auto scanned = s.live.stats();
        work.source_bytes += scanned.compressed_bytes-s.reported_compressed;
        work.decoded_bytes += scanned.decoded_bytes-s.reported_decoded;
        s.reported_compressed = scanned.compressed_bytes;
        s.reported_decoded = scanned.decoded_bytes;
    }
    pthread_mutex_unlock(&state_lock);
}

RdsStatus RdsEngine::State::prepare_axis(Source &s, Workspace &w, rds::FileInfo info,
                                        bool from_index, RdsWork &work) noexcept {
    pthread_mutex_lock(&axis_lock);
    const auto result = [&]() noexcept {
        auto &a = s.axis;
        if (a.loaded) return RdsStatus::ok;
        if (from_index && !info.has_names[0]) { a.loaded = true; return RdsStatus::ok; }
        if (info.rows > rds_max_panel) return RdsStatus::capacity;
        auto names_into = [&](mem::array_view<rds::AxisName> names, mem::array_view<char> bytes,
                              size_t &required) noexcept {
            return from_index
                ? w.indexed.read_names_into(rds::Axis::features, {0, info.rows}, names, bytes, required)
                : w.live.read_names_into(rds::Axis::features, {0, info.rows}, names, bytes, required);
        };
        const auto before = from_index ? w.indexed.stats() : w.live.stats();
        size_t bytes = 0;
        auto status = names_into({}, {}, bytes);
        if (status == rds::Status::unsupported) { a.loaded = true; return RdsStatus::ok; }
        if (status != rds::Status::ok) return translate(status);
        if (bytes > max_axis_bytes) return RdsStatus::capacity;
        auto *names = static_cast<rds::AxisName *>(malloc(size_t(info.rows)*sizeof(rds::AxisName)));
        auto *text = static_cast<char *>(malloc(bytes ? bytes : 1));
        if (!names || !text) { free(names); free(text); return RdsStatus::capacity; }
        status = names_into({names, info.rows, host}, {text, bytes, host}, bytes);
        if (status != rds::Status::ok) { free(names); free(text); return translate(status); }
        const auto after = from_index ? w.indexed.stats() : w.live.stats();
        work.source_bytes += after.compressed_bytes-before.compressed_bytes;
        work.decoded_bytes += after.decoded_bytes-before.decoded_bytes;
        uint64_t hash = hash_init;
        for (size_t i = 0; i < info.rows; ++i) {
            const auto &g = names[i];
            if (!g.text || !g.size) { hash = 0; break; }
            hash = hash_bytes(hash, &g.size, sizeof(g.size));
            hash = hash_bytes(hash, &g.encoding, sizeof(g.encoding));
            hash = hash_bytes(hash, g.text, g.size);
        }
        a.names = names; a.text = text; a.count = info.rows; a.hash = hash; a.loaded = true;
        return RdsStatus::ok;
    }();
    pthread_mutex_unlock(&axis_lock);
    return result;
}

RdsStatus RdsEngine::State::await(Source &s, Workspace &w, const RdsRequest &r, rds::FileInfo &info,
                                 bool &verified, bool names, RdsWork &work) noexcept {
    while (!expired(r.deadline_ns)) {
        pthread_mutex_lock(&state_lock);
        const auto phase_value = s.phase;
        const auto source_error = s.error;
        const bool stop = stopping;
        pthread_mutex_unlock(&state_lock);
        if (stop) return RdsStatus::unavailable;
        if (!unchanged(s)) return RdsStatus::stale_source;
        if (phase_value == Phase::failed) return source_error;
        rds::Status status = rds::Status::not_ready;
        verified = phase_value == Phase::indexed;
        if (phase_value == Phase::indexed) {
            info = s.indexed.info();
            status = w.indexed.prepare_transfer(s.indexed,
                names ? rds::TransferMode::numeric_and_names : rds::TransferMode::numeric);
        } else if (options.early && phase_value == Phase::scanning) {
            rds::Validation validation{};
            status = s.live.info(info, validation);
            if (status == rds::Status::ok) {
                status = w.live.prepare_transfer(s.live,
                    names ? rds::TransferMode::numeric_and_names : rds::TransferMode::numeric);
            }
        }
        if (status == rds::Status::ok) {
            const auto axis = names ? prepare_axis(s, w, info, verified, work) : RdsStatus::ok;
            if (axis != RdsStatus::pending) return axis;
        } else if (status != rds::Status::not_ready) return translate(status);
        // Prefetch yields while a demanded request is active. Its caller can retry.
        if (r.operation == RdsOperation::announce) return RdsStatus::pending;
        pause_poll();
    }
    return RdsStatus::timeout;
}

RdsReply RdsEngine::State::describe(const RdsRequest &r) noexcept {
    const size_t j = source(r.dataset);
    if (j == count) return {};
    auto &s = sources[j];
    pthread_mutex_lock(&state_lock);
    s.foreground = true;
    start(s);
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&state_lock);
    RdsReply reply{};
    rds::FileInfo info{};
    bool verified = false;
    reply.status = await(s, front, r, info, verified, true, reply.work);
    if (reply.status == RdsStatus::ok) {
        reply.cells = info.columns;
        reply.features = info.rows;
        reply.generation = s.generation;
        reply.feature_axis = s.axis.hash;
        reply.source_verified = verified;
    }
    report_scan(s, reply.work);
    pthread_mutex_lock(&state_lock);
    s.foreground = false;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&state_lock);
    return reply;
}

ExtentStatus RdsEngine::State::open_extent(Source &s, bool create) noexcept {
    if (s.extent_open) return ExtentStatus::ok;
    auto status = s.store.open(s.extent, s.stamp, options.cache_bytes, extent_max_tiles,
                               ExtentEncoding::binary64);
    if (status == ExtentStatus::not_found && create) {
        if (cache_total >= options.cache_bytes || options.cache_bytes-cache_total < (16u<<10))
            return ExtentStatus::capacity;
        status = s.store.create(s.extent, s.stamp, options.cache_bytes, extent_max_tiles,
                                nullptr, 0, ExtentEncoding::binary64);
        if (status == ExtentStatus::ok) cache_total += s.store.committed_bytes();
    }
    s.extent_open = status == ExtentStatus::ok;
    return status;
}

RdsStatus RdsEngine::State::cached_rows(Source &s, const RdsRequest &r, Workspace &w,
                                        size_t lo, size_t hi, size_t &used, RdsWork &work) noexcept {
    // Broad reads use the direct source-ordered path. Skip the cache while a
    // background commit is in progress so disk admission cannot hold a reply.
    if (!options.cache_bytes || !r.panel_count || pthread_mutex_trylock(&extent_lock))
        return RdsStatus::ok;
    const auto result = [&]() noexcept {
        const auto opened = open_extent(s, false);
        if (opened == ExtentStatus::busy || opened == ExtentStatus::not_found) return RdsStatus::ok;
        if (opened != ExtentStatus::ok) return RdsStatus::invalid_data;
        for (size_t i = lo; i < hi;) {
            const uint32_t first = w.rows[i].row, block = first/rds_tile_rows*rds_tile_rows;
            size_t end = i+1;
            while (end < hi && w.rows[end].row-block < rds_tile_rows) ++end;
            ExtentRef ref{};
            if (s.store.find(block, &ref)) {
                uint32_t entries = 0;
                const uint32_t rows = w.rows[end-1].row-first+1;
                const RdsTileReadScratch scratch{w.directory, uint32_t(rds_max_panel), w.posting_rows,
                    w.posting_values, w.row_heads, rds_tile_rows};
                const auto read = read_tile64_panel(s.store, ref, first-block, rows, r.panel,
                    uint32_t(r.panel_count), scratch, w.cache_offsets, w.physical.indices+used,
                    w.physical.values+used, uint32_t(w.physical.capacity-used), &entries, &work.extent_bytes);
                if (read == ExtentStatus::capacity) { i = end; continue; }
                if (read != ExtentStatus::ok) return RdsStatus::invalid_data;
                for (size_t k = i; k < end; ++k) {
                    const size_t row = w.rows[k].row-first, dst = w.rows[k].logical;
                    w.rows[k].cached = true;
                    w.begins[dst] = used+w.cache_offsets[row];
                    w.lengths[dst] = uint32_t(w.cache_offsets[row+1]-w.cache_offsets[row]);
                }
                used += entries;
            }
            i = end;
        }
        return RdsStatus::ok;
    }();
    pthread_mutex_unlock(&extent_lock);
    return result;
}

void RdsEngine::State::stage_tile(Source &s, Workspace &w, size_t ranges, rds::FileInfo info) noexcept {
    if (!options.cache_bytes || !scheduler_started) return;
    // Stage one complete tile already covered by this useful read. The
    // optional writer reuses this allocation and never expands the RDS read.
    pthread_mutex_lock(&state_lock);
    if (!tile.source) {
        size_t column = 0;
        for (size_t i = 0; i < ranges && !tile.source; ++i) {
            const auto range = w.ranges[i];
            const uint32_t first = (range.start+rds_tile_rows-1)/rds_tile_rows*rds_tile_rows;
            if (first >= info.columns) break;
            const uint32_t available = info.columns-first;
            const uint32_t rows = available < rds_tile_rows ? available : rds_tile_rows;
            if (uint64_t(first)+rows <= uint64_t(range.start)+range.count) {
                const size_t c = column+first-range.start;
                const uint32_t begin = uint32_t(w.offsets[c]),
                    entries = uint32_t(w.offsets[c+rows])-begin;
                if (entries <= staged_entries) {
                    for (uint32_t j = 0; j <= rows; ++j) tile.offsets[j] = w.offsets[c+j]-int32_t(begin);
                    __builtin_memcpy(tile.indices, w.indices+begin, entries*sizeof(*tile.indices));
                    __builtin_memcpy(tile.values, w.values+begin, entries*sizeof(*tile.values));
                    tile.first = first; tile.rows = rows; tile.features = info.rows; tile.entries = entries;
                    tile.source = &s;
                }
            }
            column += range.count;
        }
    }
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&state_lock);
}

void RdsEngine::State::write_tile() noexcept {
    auto &s = *tile.source;
    const RdsTilePackScratch scratch{tile.feature_cursors, uint32_t(rds_max_panel),
        tile.postings, uint32_t(rds_max_panel), tile.rows_out, tile.values_out, staged_entries};
    ExtentTile64 packed{};
    if (!unchanged(s) || pack_rds_tile(tile.first, tile.rows, tile.features, tile.offsets,
        tile.indices, tile.values, tile.entries, scratch, &packed) != ExtentStatus::ok) return;

    pthread_mutex_lock(&extent_lock);
    const auto result = [&]() noexcept -> uint64_t {
        if (open_extent(s, true) != ExtentStatus::ok) return 0;
        ExtentRef old{};
        if (s.store.find(tile.first, &old)) return 0;
        // Bound a transaction by its payload, alignment and the largest
        // manifest-supported directory. The store enforces its own quota too.
        const uint64_t upper = uint64_t(packed.entry_count)*10 +
            uint64_t(packed.feature_count)*sizeof(ExtentPosting) +
            uint64_t(extent_max_tiles)*sizeof(ExtentRef) + 128;
        if (cache_total > options.cache_bytes || upper > options.cache_bytes-cache_total ||
            s.store.begin() != ExtentStatus::ok) return 0;
        const uint64_t before = s.store.committed_bytes();
        uint64_t written = 0;
        if (s.store.append64(packed, &written) != ExtentStatus::ok || !unchanged(s) ||
            s.store.commit(&written) != ExtentStatus::ok) {
            s.store.abort();
            return written;
        }
        cache_total += s.store.committed_bytes()-before;
        return written;
    }();
    pthread_mutex_unlock(&extent_lock);
    pthread_mutex_lock(&state_lock);
    appended += result;
    pthread_mutex_unlock(&state_lock);
}

RdsReply RdsEngine::State::materialize(const RdsRequest &r, Workspace &w, Output &out,
                                       bool foreground) noexcept {
    RdsReply reply{};
    if (!r.cell_count || r.cell_count > rds_max_cells || !r.cells ||
        r.panel_count > rds_max_panel || (r.panel_count && !r.panel)) return reply;
    for (size_t i = 0; i < r.cell_count; ++i) {
        const auto &cell = r.cells[i];
        const size_t j = source(cell.dataset);
        if (j == count || cell.row > UINT32_MAX) return reply;
        if (cell.generation != sources[j].generation) {
            reply.status = RdsStatus::stale_source;
            return reply;
        }
        w.rows[i] = {uint32_t(j), uint32_t(cell.row), uint32_t(i)};
    }
    sort(w.rows, r.cell_count, [](const Row &a, const Row &b) noexcept {
        return a.source < b.source || (a.source == b.source && a.row < b.row);
    });
    const bool across = w.rows[0].source != w.rows[r.cell_count-1].source;
    const Axis *axis = nullptr;
    uint32_t features = 0;
    size_t physical_count = 0;
    bool all_verified = true;
    for (size_t lo = 0; lo < r.cell_count;) {
        const uint32_t j = w.rows[lo].source;
        size_t hi = lo+1;
        while (hi < r.cell_count && w.rows[hi].source == j) ++hi;
        auto &s = sources[j];
        pthread_mutex_lock(&state_lock);
        if (foreground) s.foreground = true;
        else s.announced = true;
        start(s);
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&state_lock);
        const auto result = [&]() noexcept {
            rds::FileInfo info{};
            bool verified = false;
            auto ready = await(s, w, r, info, verified, across, reply.work);
            if (ready != RdsStatus::ok) return ready;
            if (info.rows > rds_max_panel) return RdsStatus::capacity;
            if (w.rows[hi-1].row >= info.columns) return RdsStatus::invalid_argument;
            if (across && axis && !same_axis(*axis, s.axis)) return RdsStatus::invalid_data;
            if (!lo) {
                axis = across ? &s.axis : nullptr;
                features = info.rows;
                if (r.panel_count) {
                    if (features > rds_max_panel) return RdsStatus::capacity;
                    __builtin_memset(w.selection, 0xff, features*sizeof(*w.selection));
                    for (size_t p = 0; p < r.panel_count; ++p) {
                        const uint32_t f = r.panel[p];
                        if (f >= features || w.selection[f] != UINT32_MAX)
                            return RdsStatus::invalid_argument;
                        w.selection[f] = uint32_t(p);
                    }
                }
            }
            if (verified) {
                const auto cached = cached_rows(s, r, w, lo, hi, physical_count, reply.work);
                if (cached != RdsStatus::ok) return cached;
            }
            size_t ranges = 0;
            uint32_t previous = UINT32_MAX;
            for (size_t i = lo; i < hi; ++i) {
                if (w.rows[i].cached) continue;
                const uint32_t row = w.rows[i].row;
                if (row == previous) continue;
                if (ranges && row == previous+1) ++w.ranges[ranges-1].count;
                else w.ranges[ranges++] = {row, 1};
                previous = row;
            }
            if (!ranges) return unchanged(s) ? RdsStatus::ok : RdsStatus::stale_source;
            rds::CscView view{};
            rds::PreparedRead prepared;
            rds::Validation validation{};
            auto val = mem::array_view<double>{w.values, decode_entries, host};
            auto idx = mem::array_view<int32_t>{w.indices, decode_entries, host};
            auto off = mem::array_view<int32_t>{w.offsets, rds_max_cells+1, host};
            const bool from_index = verified;
            const auto before = from_index ? w.indexed.stats() : w.live.stats();
            rds::Status status = rds::Status::not_ready;
            if (verified) {
                status = s.indexed.prepare_read(w.ranges, ranges, {w.runs, ranges, host}, prepared);
                if (status == rds::Status::ok) status = w.indexed.read_into(prepared, val, idx, off, view);
            } else {
                do {
                    status = w.live.read_into(w.ranges, ranges, val, idx, off, view, validation);
                    if (status != rds::Status::not_ready || !foreground) break;
                    if (expired(r.deadline_ns) || stop_requested()) return RdsStatus::timeout;
                    pause_poll();
                } while (true);
                verified = validation == rds::Validation::source_verified;
            }
            const auto after = from_index ? w.indexed.stats() : w.live.stats();
            reply.work.source_bytes += after.compressed_bytes-before.compressed_bytes;
            reply.work.decoded_bytes += after.decoded_bytes-before.decoded_bytes;
            if (status != rds::Status::ok) return translate(status);
            if (!unchanged(s)) return RdsStatus::stale_source;
            all_verified &= verified;
            if (foreground) stage_tile(s, w, ranges, info);
            size_t column = 0;
            for (size_t i = lo; i < hi;) {
                if (w.rows[i].cached) { ++i; continue; }
                const auto first = w.offsets[column], end = w.offsets[column+1];
                size_t n = 0;
                for (int32_t k = first; k < end; ++k) {
                    const uint32_t f = uint32_t(w.indices[k]);
                    if (f >= features) return RdsStatus::invalid_data;
                    const uint32_t selected = r.panel_count ? w.selection[f] : f;
                    if (selected != UINT32_MAX) w.matches[n++] = {selected, uint32_t(k)};
                }
                if (r.panel_count)
                    sort(w.matches, n, [](const Match &a, const Match &b) noexcept {
                        return a.panel_col < b.panel_col;
                    });
                if (n > w.physical.capacity-physical_count) return RdsStatus::capacity;
                for (size_t k = 0; k < n; ++k) {
                    w.physical.indices[physical_count+k] = w.matches[k].panel_col;
                    __builtin_memcpy(w.physical.values+physical_count+k,
                                     w.values+w.matches[k].input, sizeof(double));
                }
                const uint32_t row = w.rows[i].row;
                do {
                    const size_t dst = w.rows[i++].logical;
                    w.begins[dst] = physical_count;
                    w.lengths[dst] = uint32_t(n);
                } while (i < hi && w.rows[i].row == row);
                physical_count += n; ++column;
            }
            return RdsStatus::ok;
        }();
        report_scan(s, reply.work);
        pthread_mutex_lock(&state_lock);
        if (foreground) s.foreground = false;
        else s.announced = false;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&state_lock);
        if (result != RdsStatus::ok) { reply.status = result; return reply; }
        lo = hi;
    }
    uint64_t entries = 0;
    for (size_t i = 0; i < r.cell_count; ++i) entries += w.lengths[i];
    if (entries > out.capacity || !fits_reply(entries, r.cell_count)) {
        reply.status = RdsStatus::capacity; return reply;
    }
    out.offsets[0] = 0;
    for (size_t i = 0; i < r.cell_count; ++i) {
        const size_t pos = out.offsets[i], start = w.begins[i], n = w.lengths[i];
        __builtin_memcpy(out.indices+pos, w.physical.indices+start, n*sizeof(uint32_t));
        __builtin_memcpy(out.values+pos, w.physical.values+start, n*sizeof(double));
        out.offsets[i+1] = pos+n;
    }
    reply.entries = entries; reply.cells = r.cell_count;
    reply.features = r.panel_count ? r.panel_count : features;
    reply.feature_axis = axis ? axis->hash : 0;
    reply.source_verified = all_verified;
    reply.status = check_sources(r, reply.source_verified);
    return reply;
}

RdsStatus RdsEngine::State::check_sources(const RdsRequest &r, bool &verified) noexcept {
    bool seen[max_sources]{};
    bool fully = true;
    pthread_mutex_lock(&state_lock);
    const auto result = [&]() noexcept {
        for (size_t i = 0; i < r.cell_count; ++i) {
            const auto &cell = r.cells[i];
            const auto j = source(cell.dataset);
            if (j == count) return RdsStatus::invalid_argument;
            const auto &s = sources[j];
            if (cell.generation != s.generation) return RdsStatus::stale_source;
            if (seen[j]) continue;
            if (s.phase == Phase::failed) return s.error;
            if (!unchanged(s)) return RdsStatus::stale_source;
            seen[j] = true;
            fully &= s.phase == Phase::indexed;
        }
        return RdsStatus::ok;
    }();
    pthread_mutex_unlock(&state_lock);
    if (result == RdsStatus::ok) verified = fully;
    return result;
}

bool RdsEngine::State::combine(Slot &a, Slot &b, RdsWork &attempt) noexcept {
    auto r = a.request;
    __builtin_memcpy(combined_cells, r.cells, r.cell_count*sizeof(RdsCell));
    __builtin_memcpy(combined_cells+r.cell_count, b.request.cells, b.request.cell_count*sizeof(RdsCell));
    r.cells = combined_cells; r.cell_count += b.request.cell_count;
    const bool same_panel = r.panel_count == b.request.panel_count &&
        (!r.panel_count || !__builtin_memcmp(r.panel, b.request.panel, r.panel_count*sizeof(uint32_t)));
    if (!same_panel) { r.panel = nullptr; r.panel_count = 0; }
    const auto both = materialize(r, prep, combined, false);
    attempt = both.work;
    if (both.status != RdsStatus::ok) return false;
    auto split = [&](Slot &slot, size_t start) noexcept {
        auto &out = slot.output;
        const auto &request = slot.request;
        if (!same_panel && request.panel_count) {
            __builtin_memset(prep.selection, 0xff, both.features*sizeof(uint32_t));
            for (size_t p = 0; p < request.panel_count; ++p) {
                const auto f = request.panel[p];
                if (f >= both.features || prep.selection[f] != UINT32_MAX) return false;
                prep.selection[f] = uint32_t(p);
            }
        }
        size_t entries = 0;
        out.offsets[0] = 0;
        for (size_t row = 0; row < request.cell_count; ++row) {
            const auto first = combined.offsets[start+row], end = combined.offsets[start+row+1];
            if (same_panel || !request.panel_count) {
                const auto n = end-first;
                if (n > out.capacity-entries) return false;
                __builtin_memcpy(out.indices+entries, combined.indices+first, n*sizeof(uint32_t));
                __builtin_memcpy(out.values+entries, combined.values+first, n*sizeof(double));
                entries += n;
            } else {
                size_t n = 0;
                for (size_t k = first; k < end; ++k) {
                    const auto selected = prep.selection[combined.indices[k]];
                    if (selected != UINT32_MAX) prep.matches[n++] = {selected, uint32_t(k)};
                }
                if (n > out.capacity-entries) return false;
                sort(prep.matches, n, [](const Match &x, const Match &y) noexcept {
                    return x.panel_col < y.panel_col;
                });
                for (size_t k = 0; k < n; ++k, ++entries) {
                    out.indices[entries] = prep.matches[k].panel_col;
                    __builtin_memcpy(out.values+entries, combined.values+prep.matches[k].input, sizeof(double));
                }
            }
            out.offsets[row+1] = entries;
        }
        slot.reply = both;
        slot.reply.work = {};
        slot.reply.entries = entries; slot.reply.cells = request.cell_count;
        slot.reply.features = request.panel_count ? request.panel_count : both.features;
        return true;
    };
    if (!split(a, 0) || !split(b, a.request.cell_count)) return false;
    a.reply.work = both.work;
    return true;
}

void RdsEngine::State::clear_slot(Slot &slot, bool unused_pack) noexcept {
    if (slot.pack == Pack::ready && unused_pack) {
        unused += slot.reply.entries*(sizeof(double)+sizeof(uint32_t)) +
            (slot.request.cell_count+1)*sizeof(uint64_t);
        add_work(discarded, slot.reply.work);
    }
    slot.pack = slot.pack == Pack::preparing ? Pack::cancelled : Pack::empty;
}

bool RdsEngine::State::prepare_wait() noexcept {
    pthread_condattr_t attrs;
    if (pthread_condattr_init(&attrs)) return false;
    changed_ready = !pthread_condattr_setclock(&attrs, CLOCK_MONOTONIC) &&
        !pthread_cond_init(&changed, &attrs);
    pthread_condattr_destroy(&attrs);
    return changed_ready;
}

RdsStatus RdsEngine::State::join(Slot &slot, uint64_t deadline) noexcept {
    // The scheduler already owns the slot. A demanding frontend may wait for
    // this indexed work while its demand count prevents new speculative work.
    constexpr uint64_t second = 1000000000;
    const timespec due{time_t(deadline/second), long(deadline%second)};
    while (slot.pack == Pack::preparing && !stopping) {
        const int rc = pthread_cond_timedwait(&changed, &state_lock, &due);
        if (rc == ETIMEDOUT) return RdsStatus::timeout;
        if (rc) return RdsStatus::io_error;
    }
    if (stopping) return RdsStatus::unavailable;
    return expired(deadline) ? RdsStatus::timeout : RdsStatus::ok;
}

void RdsEngine::State::schedule() noexcept {
    pthread_mutex_lock(&state_lock);
    while (!stopping) {
        Slot *next = nullptr;
        if (!demand) {
            for (uint32_t j = 0; j < options.lookahead; ++j) {
                auto &slot = slots[j];
                if (slot.pack == Pack::queued && (!next || slot.serial < next->serial)) next = &slot;
            }
        }
        if (next) {
            next->pack = Pack::preparing;
            Slot *also = nullptr;
            auto indexed = [&](const Slot &candidate) noexcept {
                for (size_t j = 0; j < candidate.request.cell_count; ++j) {
                    const auto s = source(candidate.request.cells[j].dataset);
                    if (s == count || sources[s].phase != Phase::indexed) return false;
                }
                return true;
            };
            if (options.lookahead > 1 && indexed(*next)) {
                for (size_t j = 0; j < options.lookahead; ++j) {
                    auto &slot = slots[j];
                    if (slot.pack == Pack::queued && (!also || slot.serial < also->serial) && indexed(slot))
                        also = &slot;
                }
                if (also) also->pack = Pack::preparing;
            }
            pthread_mutex_unlock(&state_lock);
            RdsWork attempt{};
            const bool merged = also && combine(*next, *also, attempt);
            if (!merged) next->reply = materialize(next->request, prep, next->output, false);
            pthread_mutex_lock(&state_lock);
            if (!merged) add_work(discarded, attempt);
            if (also) {
                if (also->pack == Pack::cancelled) also->pack = Pack::empty;
                else also->pack = merged ? Pack::ready : Pack::queued;
                if (merged && next->pack == Pack::cancelled && also->pack == Pack::ready) {
                    also->reply.work = next->reply.work;
                    next->reply.work = {};
                }
            }
            if (next->pack == Pack::cancelled) {
                add_work(discarded, next->reply.work);
                if (next->reply.status == RdsStatus::ok)
                    unused += next->reply.entries*(sizeof(double)+sizeof(uint32_t)) +
                        (next->request.cell_count+1)*sizeof(uint64_t);
                next->pack = Pack::empty;
            }
            else if (next->reply.status == RdsStatus::ok) next->pack = Pack::ready;
            else if (next->reply.status == RdsStatus::pending) {
                add_work(discarded, next->reply.work);
                next->pack = Pack::queued;
                pthread_cond_broadcast(&changed);
                pthread_mutex_unlock(&state_lock);
                pause_poll();
                pthread_mutex_lock(&state_lock);
            } else {
                add_work(discarded, next->reply.work);
                next->pack = Pack::empty;
            }
            pthread_cond_broadcast(&changed);
            continue;
        }
        if (!demand && options.background) {
            for (size_t i = 0; i < count; ++i) {
                auto &s = sources[i];
                if (s.phase != Phase::unopened) continue;
                bool active = false;
                for (size_t j = 0; j < count; ++j) {
                    const auto &other = sources[j];
                    if (other.stamp.device == s.stamp.device &&
                        (other.phase == Phase::scanning || other.phase == Phase::waiting)) {
                        active = true; break;
                    }
                }
                if (!active) start(s);
            }
        }
        if (tile.source && tile.source->phase == Phase::failed) tile.source = nullptr;
        if (!demand && tile.source && tile.source->phase == Phase::indexed) {
            pthread_mutex_unlock(&state_lock);
            write_tile();
            pthread_mutex_lock(&state_lock);
            tile.source = nullptr;
            continue;
        }
        pthread_cond_wait(&changed, &state_lock);
    }
    pthread_mutex_unlock(&state_lock);
}

RdsEngine::~RdsEngine() { close(); }

RdsStatus RdsEngine::open(const char *manifest, const char *cache_dir,
                          const RdsOptions &options) noexcept {
    if (state_ || !manifest || !cache_dir || !options.checkpoint_spacing ||
        options.lookahead > max_lookahead) return RdsStatus::invalid_argument;
    if (mkdir(cache_dir, 0700) && errno != EEXIST) return RdsStatus::io_error;
    struct stat dir{};
    if (stat(cache_dir, &dir) || !S_ISDIR(dir.st_mode)) return RdsStatus::io_error;
    FILE *input = fopen(manifest, "r");
    if (!input) return RdsStatus::io_error;
    void *storage = malloc(sizeof(State));
    if (!storage) { fclose(input); return RdsStatus::capacity; }
    auto *state = new(storage) State;
    if (!state->prepare_wait()) {
        fclose(input); destroy_state(state); return RdsStatus::io_error;
    }
    state->options = options;
    state->sources = static_cast<Source *>(malloc(max_sources*sizeof(Source)));
    bool valid = state->sources != nullptr;
    char line[PATH_MAX+32];
    while (valid && fgets(line, sizeof(line), input)) {
        size_t n = __builtin_strlen(line);
        if (!n || line[0] == '#' || line[0] == '\n') continue;
        if (line[n-1] == '\n') line[--n] = 0;
        else if (!feof(input)) { valid = false; break; }
        if (n && line[n-1] == '\r') line[--n] = 0;
        char *end = nullptr;
        errno = 0;
        const uint64_t id = strtoull(line, &end, 10);
        if (line[0] < '0' || line[0] > '9' || errno || *end != '\t' || end[1] != '/' ||
            state->count == max_sources || state->source(id) != state->count) {
            valid = false; break;
        }
        const char *path = end+1;
        if (__builtin_strlen(path) >= PATH_MAX) { valid = false; break; }
        auto &s = *new(state->sources + state->count++) Source;
        s.owner = state; s.id = id;
        __builtin_memcpy(s.path, path, __builtin_strlen(path)+1);
        if (!stamp(path, s.stamp)) { valid = false; break; }
        for (size_t i = 0; i+1 < state->count; ++i) {
            const auto &other = state->sources[i].stamp;
            if (other.device == s.stamp.device && other.inode == s.stamp.inode) valid = false;
        }
        if (!valid) break;
        s.generation = hash_bytes(hash_init, &s.stamp, sizeof(s.stamp));
        if (!s.generation) s.generation = 1;
        const auto generation = static_cast<unsigned long long>(s.generation);
        const auto spacing = static_cast<unsigned long long>(options.checkpoint_spacing);
        valid = snprintf(s.index, sizeof(s.index), "%s/%016llx-%llu.rdsidx", cache_dir, generation, spacing)
                    < int(sizeof(s.index)) &&
                snprintf(s.lock, sizeof(s.lock), "%s/%016llx.lock", cache_dir, generation)
                    < int(sizeof(s.lock)) &&
                snprintf(s.extent, sizeof(s.extent), "%s/%016llx.cshard", cache_dir, generation)
                    < int(sizeof(s.extent));
        struct stat extent_file{};
        if (valid && stat(s.extent, &extent_file) == 0 && extent_file.st_size > 0) {
            const auto bytes = uint64_t(extent_file.st_size);
            state->cache_total = bytes <= UINT64_MAX-state->cache_total
                ? state->cache_total+bytes : UINT64_MAX;
        }
    }
    valid = valid && !ferror(input) && state->count;
    fclose(input);
    if (!valid) { destroy_state(state); return RdsStatus::invalid_argument; }
    state->preview_panel = static_cast<uint32_t *>(malloc(rds_max_panel*sizeof(uint32_t)));
    const bool caching = options.cache_bytes != 0;
    if (!state->preview_panel || !state->front.allocate(caching) ||
        !state->preview.allocate(rds_max_cells, decode_entries) ||
        (options.lookahead && !state->prep.allocate(caching)) ||
        (options.lookahead > 1 && !state->combined.allocate(2*rds_max_pack_cells, decode_entries)) ||
        (caching && (options.background || options.lookahead) && !state->tile.allocate())) {
        destroy_state(state);
        return RdsStatus::capacity;
    }
    for (size_t i = 0; i < options.lookahead; ++i) {
        auto &slot = state->slots[i];
        // Include request arrays, offsets and sparse payload in the lookahead budget.
        const size_t metadata = sizeof(slot.cells)+(rds_max_pack_cells+1)*sizeof(uint64_t)
            + rds_max_panel*sizeof(uint32_t);
        const size_t bytes = rds_max_reply_bytes/options.lookahead;
        slot.panel = static_cast<uint32_t *>(malloc(rds_max_panel*sizeof(uint32_t)));
        if (!slot.panel || !slot.output.allocate(rds_max_pack_cells,
             (bytes-metadata)/(sizeof(double)+sizeof(uint32_t)))) {
            destroy_state(state); return RdsStatus::capacity;
        }
    }
    state_ = state;
    if (options.background || options.lookahead) {
        state->scheduler_started = pthread_create(&state->scheduler, nullptr, scheduler_main, state) == 0;
        if (!state->scheduler_started) { close(); return RdsStatus::io_error; }
    }
    return RdsStatus::ok;
}

void RdsEngine::close() noexcept {
    auto *state = state_;
    if (!state) return;
    pthread_mutex_lock(&state->state_lock);
    state->stopping = true;
    pthread_cond_broadcast(&state->changed);
    pthread_mutex_unlock(&state->state_lock);
    if (state->scheduler_started) pthread_join(state->scheduler, nullptr);
    for (size_t i = 0; i < state->count; ++i)
        if (state->sources[i].started) pthread_join(state->sources[i].thread, nullptr);
    destroy_state(state); state_ = nullptr;
}

RdsReply RdsEngine::process(const RdsRequest &input, streaming::SparseBuffers buffers) noexcept {
    if (!state_) return {.status=RdsStatus::unavailable};
    auto &state = *state_;
    auto r = input;
    if (!r.deadline_ns) r.deadline_ns = now()+30ull*1000000000;
    if (expired(r.deadline_ns)) return {.status=RdsStatus::timeout};
    if (r.operation == RdsOperation::announce || r.operation == RdsOperation::cancel) {
        if (!r.batch_id) return {};
        pthread_mutex_lock(&state.state_lock);
        Slot *empty = nullptr;
        RdsReply reply{.status=RdsStatus::ok};
        for (size_t j = 0; j < state.options.lookahead; ++j) {
            auto &slot = state.slots[j];
            if (slot.pack != Pack::empty && slot.request.batch_id == r.batch_id)
                state.clear_slot(slot, true);
            if (!empty && slot.pack == Pack::empty) empty = &slot;
        }
        if (r.operation == RdsOperation::announce) {
            if (!r.cell_count || r.cell_count > rds_max_pack_cells || !r.cells ||
                r.panel_count > rds_max_panel || (r.panel_count && !r.panel))
                reply.status = RdsStatus::invalid_argument;
            else if (!empty) reply.status = RdsStatus::capacity;
            else {
                __builtin_memcpy(empty->cells, r.cells, r.cell_count*sizeof(RdsCell));
                if (r.panel_count) __builtin_memcpy(empty->panel, r.panel, r.panel_count*sizeof(uint32_t));
                empty->request = r; empty->request.cells = empty->cells;
                empty->request.panel = empty->panel; empty->serial = ++state.serial;
                empty->pack = Pack::queued;
            }
        }
        pthread_cond_broadcast(&state.changed);
        pthread_mutex_unlock(&state.state_lock);
        return reply;
    }
    if (r.operation != RdsOperation::read && r.operation != RdsOperation::requirements &&
        r.operation != RdsOperation::describe) return {};
    if (r.operation != RdsOperation::describe &&
        (!r.cell_count || r.cell_count > rds_max_cells || !r.cells ||
         r.panel_count > rds_max_panel || (r.panel_count && !r.panel))) return {};

    pthread_mutex_lock(&state.state_lock);
    ++state.demand;
    pthread_cond_broadcast(&state.changed);
    Slot *match = nullptr;
    Slot *announced = nullptr;
    bool invalidated = false, indexed = true, seen[max_sources]{};
    auto joined = RdsStatus::ok;
    // Prepared data is tied to this manifest generation, including early slices.
    if (r.operation != RdsOperation::describe) {
        for (size_t i = 0; i < r.cell_count; ++i) {
            const auto j = state.source(r.cells[i].dataset);
            if (j == state.count) { invalidated = true; break; }
            const auto &s = state.sources[j];
            if (s.generation != r.cells[i].generation || s.phase == Phase::failed ||
                (!seen[j] && !unchanged(s))) {
                invalidated = true; break;
            }
            indexed &= s.phase == Phase::indexed;
            seen[j] = true;
        }
        if (r.batch_id && !invalidated) {
            for (size_t j = 0; j < state.options.lookahead; ++j) {
                auto &slot = state.slots[j];
                if (slot.pack != Pack::empty && slot.pack != Pack::cancelled &&
                    slot.request.batch_id == r.batch_id && same_requests(slot.request, r)) {
                    announced = &slot;
                    if (indexed && slot.pack == Pack::preparing &&
                        !(state.preview_ready && same_requests(state.preview_request, r)))
                        joined = state.join(slot, r.deadline_ns);
                    if (joined == RdsStatus::ok && slot.pack == Pack::ready) match = &slot;
                    break;
                }
            }
        }
    }
    pthread_mutex_unlock(&state.state_lock);

    RdsReply reply{};
    if (joined != RdsStatus::ok) reply.status = joined;
    else if (r.operation == RdsOperation::describe) reply = state.describe(r);
    else if (match) {
        reply = match->reply;
        if (r.operation == RdsOperation::read)
            reply.status = copy_reply(match->output, r.cell_count, reply.entries, buffers);
    } else if (!invalidated && state.preview_ready && same_requests(state.preview_request, r)) {
        reply = state.preview_reply;
        reply.work = {};
        if (r.operation == RdsOperation::read)
            reply.status = copy_reply(state.preview, r.cell_count, reply.entries, buffers);
    } else {
        state.preview_ready = false;
        reply = state.materialize(r, state.front, state.preview, true);
        if (reply.status == RdsStatus::ok && r.operation == RdsOperation::requirements) {
            __builtin_memcpy(state.preview_cells, r.cells, r.cell_count*sizeof(RdsCell));
            if (r.panel_count) __builtin_memcpy(state.preview_panel, r.panel, r.panel_count*sizeof(uint32_t));
            state.preview_request = r; state.preview_request.cells = state.preview_cells;
            state.preview_request.panel = state.preview_panel;
            state.preview_reply = reply; state.preview_ready = true;
        } else if (reply.status == RdsStatus::ok) {
            reply.status = copy_reply(state.preview, r.cell_count, reply.entries, buffers);
        }
    }
    if (reply.status == RdsStatus::ok && r.operation != RdsOperation::describe)
        reply.status = state.check_sources(r, reply.source_verified);

    pthread_mutex_lock(&state.state_lock);
    if (match && reply.status == RdsStatus::ok) {
        match->reply.work = {};
        if (r.operation == RdsOperation::read) state.clear_slot(*match, false);
    }
    if (!match && announced && r.operation == RdsOperation::read && reply.status == RdsStatus::ok)
        state.clear_slot(*announced, true);
    if (r.operation == RdsOperation::read && reply.status == RdsStatus::ok)
        state.preview_ready = false;
    reply.work.unused_bytes += state.unused;
    reply.work.appended_bytes += state.appended;
    add_work(reply.work, state.discarded);
    state.unused = 0;
    state.appended = 0;
    state.discarded = {};
    --state.demand;
    pthread_cond_broadcast(&state.changed);
    pthread_mutex_unlock(&state.state_lock);
    return reply;
}

} // namespace cellshard::serve
