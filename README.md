# CellShard

CellShard is a performance-first, biology-informed scientific runtime library
for the physical realization of large biological numerical workloads. It is
currently integrated most deeply with Cellerator, but its storage, delivery,
residency, and execution-artifact contracts are intended to serve Baseplane,
GlassHelix, and other biological compute producers without owning their model
or kernel semantics.

CS-FOUND provides the identity, artifact, source, snapshot, and residency
foundation described in [docs/CS_FOUND_CONTRACT.md](docs/CS_FOUND_CONTRACT.md).
It does not yet provide the eventual topology-aware streaming or distributed
runtime optimizer.

Its scope is narrow:

- represent assays as cell/feature partitions and shards
- persist biological annotation, feature metadata, observation metadata, and
  payload references in CellShard container formats
- load metadata without materializing full payloads
- fetch and drop host-side partitions
- stage partitions and shards to GPU
- build and serve CSPACK generations from the canonical container
- serialize, load, cache, and stage caller-owned matrix layouts through a
  header-only C++ adapter contract
- ship packed dense and compressed sparse fallback/interchange payloads
- optionally stream source matrices and metadata into canonical CellShard containers

CellShard is the storage, pack-delivery, and distributed execution base layer.
It is not the preprocessing workflow, biomath library, model layer, or Torch
integration layer. Conventional preprocessing lives in BioPrep; biomath,
accelerator execution, models, and Torch integration live in Cellerator.

CellShard is independently buildable and packageable. It interoperates with
[Cellerator](https://github.com/tumlinso/Cellerator) and may transport payloads
that use [Baseplane](https://github.com/tumlinso/Baseplane) primitives, but it
does not require the former CellStack wrapper or either sibling checkout for
its normal standalone build.

Optional headers under `CellShard/interop/cellerator/` compose path-backed
selected-row export or execution-payload residency with Cellerator's
storage-neutral sampling and CPE2 APIs. They do not add a mandatory Cellerator
dependency to CellShard core targets.

## What CellShard Owns

- biological annotation and metadata formatting for cells, features, assays,
  pairing, processing state, and generated runtime metadata
- persisted matrix payloads that may contain caller-owned sparse layouts
- CellShard-local fallback/interchange payloads: packed row-major `dense` and
  compressed sparse
- sharded assay metadata, cell/feature indexing, and delivery planning helpers
- on-disk matrix and dataset container persistence
- CSPACK generation and delivery from canonical dataset containers
- host fetch and drop operations
- device upload and staging helpers
- sparse row/feature masking and grouped row reductions for adapter-supplied
  runtime-ready views and compressed fallback views
- owner-hosted runtime metadata and distributed shard/CSPACK delivery
- host-only sparse H5AD reading through the always-built `CellShard::anndata_ingest` target
- optional bounded source-to-`.csh5` ingest when configured with `CELLSHARD_BUILD_INGEST=ON`
- optional export helpers and optional Python bindings

CellShard does not own:

- compute-oriented sparse layout definitions such as Blocked-ELL, Sliced-ELL, or quantized Blocked-ELL
- optimized archive-to-pack layout policy for third-party matrix types
- biological preprocessing, normalization, and analytical row/column selection workflows
- clustering, embedding, or neighbor analysis APIs
- model training or inference
- Torch or libtorch integration

## Serve local slices

The Linux build with `CELLSHARD_BUILD_SERVE=ON` provides a foreground daemon
and the native `CellShard::client` target. Start the daemon with a new extent
path in a writable directory and use that same path after a restart.

```sh
cellshard serve --source dataset.csh5 --extent-file prepared.cshard --socket cellshard.sock
```

The daemon reads an optimized bucketed Sliced-ELL `.csh5`. A client uses
`describe` and `bind_catalog` to inspect the archive axes and select feature
ordinals. `Client::open` binds an ordered, unique panel and can check the
description used to make the selection. Use `Client::requirements` and
`Client::read_into` directly or pass `Client::source()` to Cellerator's
`FetchQueue`. Each result is CSR with archive row order, panel-local column
indices, and the archived FP16 values. The caller owns the result buffers.

The first use of a row tile decodes its source partition and persists reusable
feature postings for that tile. Later windows and panels use those postings,
including after the daemon restarts. The default extent quota is 1 GiB and
`--extent-budget-mib` sets a different quota. Requests can cover up to 16,384
rows, and the reply cap is 64 MiB. Stop the foreground process with SIGINT or
SIGTERM. Use a socket path inside a private directory. After an abrupt exit,
remove the stopped daemon's stale socket or choose a new path.

For complete I/O accounting, collect `WorkStats` from both
`Client::requirements` and `Client::read_into`. `FetchQueue` contributes
read statistics from its read callback, while a cold sizing call can prepare
new extents.

See the [appendable extent contract](docs/SPEC_CSHARD_EXTENTS_V2.md) for source
binding, recovery, and byte accounting.

### RDS inputs and training packs

Build Cellerator with `CELLERATOR_ENABLE_IO=ON` and
`CELLERATOR_IO_ENABLE_RDS=ON`, then configure CellShard with
`CELLSHARD_BUILD_RDS_SERVE=ON`. CellShard links the installed `Cellerator::io`
target. To use a compatible host producer build directly, set
`CELLSHARD_CELLERATOR_BUILD_DIR` to its build directory.

Write one source per line in a TSV manifest. Each line contains a numeric
dataset ID and an absolute path to a gzip `Matrix::dgCMatrix` RDS file.

```sh
cellshard serve --manifest inputs.tsv --cache-dir ./cellshard-cache --socket ./cellshard.sock
```

`RdsClient` describes a dataset and its source generation, sizes and reads
multi-file packs into caller-owned FP64 CSR storage, and accepts the upcoming
packs already sampled by Cellerator. Cells use dataset IDs and file-local row
numbers. The daemon can reorder physical reads and returns packs in their
requested order. Multi-file packs require matching ordered feature IDs.
`RdsRangeReader` binds a single dataset and panel to a
Cellerator `FetchSource`.

The default lookahead is two packs. Use `--lookahead 0` for demand-only reads,
`--extent-cache-mib 0` for seek-index-only serving, or `--full-index-first` to
wait for whole-file validation before serving. An early reply verifies the
requested slice while the remaining file validation is pending. The reply
reports that distinction. Published indexes and FP64 caches depend on the
source generation.

Supply the client with the absolute CellShard executable path, manifest, and
cache directory to enable native subprocess fallback. A one-shot reader
finishes the index for a cold source so separate sizing and reading calls can
reuse it. Transport and overall request deadlines are client options.

### Preloaded matrices

Configure the Linux host build with `CELLSHARD_BUILD_PRELOADED_SERVE=ON`
and point CMake at a Cellerator installation with the `io` component. Select
the input providers when building Cellerator.

```sh
cellshard serve-preloaded --mex ./filtered_feature_bc_matrix \
    --socket ./preloaded.sock --budget-mib 1024
```

Use `--source FILE` for a matrix file. `--index FILE` selects an existing
source index where supported, `--matrix NAME` selects a named matrix, and
`--major rows|columns` declares the grouped axis for Matrix Market. The
foreground process validates and preloads one selected matrix before accepting
requests. The budget covers matrix data, axis tables, and the provisioned
reader workspace. Retained bytes report the matrix and axis tables after the
reader is closed. It serves native dense or compressed sparse blocks and the
available axis tables. Stop the process with SIGINT or SIGTERM.

The preloaded client is in `<CellShard/serve/preloaded_client.hh>` and links
through `CellShard::client`. It exposes a borrowed `cellerator::io::Source`
and reads replies into caller-owned host buffers. The client and server each
own their local storage. `last_round_trip_ns()` covers the completed exchange,
and I/O counters record wire bytes and time spent preparing the reply header.

## Source Layout

CellShard is mainly a header-first C++/CUDA library. Public reusable surfaces live under `include/CellShard/`, while implementation files live under `src/`, `export/`, and `python/`.

Common file roles:

- `.cuh`: CUDA-aware headers for reusable library surfaces
- `.cu`: CUDA translation units
- `.cc`: C++ translation units
- `.hh`: used rarely here compared with `.cuh`; most public interfaces are CUDA-aware

Naming is mostly `snake_case` for files, functions, variables, and structs.

Main source areas:

- `include/CellShard/CellShard.hh`: thin umbrella include for the main public surface
- `include/CellShard/access/`: header-only adapter contract for archive access,
  cell-span copy, pack payload description, and caller-overridable
  archive-to-pack conversion
- `include/CellShard/core/`: core types, spans, compatibility, and scalar helpers
- `include/CellShard/formats/`: CellShard fallback payload aliases plus
  temporary compatibility shims; optimized project layouts should integrate
  through `include/CellShard/access/`
- `include/CellShard/runtime/`: public sharded layout, host fetch/drop, device staging, storage dispatch, and local multi-GPU headers
- `include/CellShard/io/`: public `.cspack`, `.csh5`, and standby `.cshard` entry headers
- `include/CellShard/ingest/anndata.hh`: host-only sparse H5AD source API, always installed
- `include/CellShard/ingest/`: optional CUDA ingest headers, enabled with `CELLSHARD_BUILD_INGEST=ON`
- `include/CellShard/export/`: public dataset export and metadata snapshot APIs
- `src/io/pack/`: the per-partition packed payload codec used inside shard `.cspack` cache files
- `src/io/csh5/`: the `.csh5` container backend plus runtime cache materialization and fetch
- `src/io/cshard/`: the experimental HDF5-free `.cshard` v1 reader, validator, row reader, and converter
- `src/runtime/layout/`, `src/runtime/host/`, `src/runtime/device/`, `src/runtime/distributed/`, and `src/runtime/storage/`: internal runtime layout and staging implementation surfaces
- `src/convert/`: sparse conversion helpers and raw conversion kernels
- `src/bucket/`: row/major-axis nnz bucketing helpers
- `export/summary/`, `export/materialize/`, and `export/snapshot/`: non-Torch export implementation split by responsibility
- `python/`: optional pybind module and Python package wrapper
- `tests/`: focused runtime and package-consumer checks

Useful public/runtime waypoints:

- `include/CellShard/runtime/layout/sharded.cuh`: the metadata-only `sharded<T>` view and partition/shard boundary helpers
- `include/CellShard/runtime/storage/shard_storage.cuh`: shard-storage backend, role, and capability definitions for the active `.csh5` runtime
- `include/CellShard/runtime/host/sharded_host.cuh`: host-side fetch/drop and shard regrouping
- `include/CellShard/runtime/device/sharded_device.cuh`: single-GPU upload and staging
- `include/CellShard/runtime/distributed/distributed.cuh`: local multi-GPU shard placement and owner staging over explicit neutral device/stream bindings supplied by the caller
- `include/CellShard/runtime/mask_groups.cuh`: generic sparse row/feature
  masks, grouped row reductions, fleet dispatch, and the explicit masked-layout
  reoptimization hook
- `include/CellShard/runtime/storage/disk.cuh`: `load_header()` dispatch for CellShard dataset files
- `include/CellShard/io/csh5/api.cuh`, `src/io/csh5/create.cc`, `src/io/csh5/metadata.cc`, `src/io/csh5/finalize_preprocess.cc`, `src/io/csh5/write.cc`, and `src/io/csh5/runtime/`: the `.csh5` container backend plus shard `.cspack` runtime caches
- `include/CellShard/io/cshard.hh` and `include/CellShard/io/cshard/spec.hh`: the standby `.cshard` archive API and fixed v1 POD records
- `include/CellShard/io/pack/packfile.cuh` and `src/io/pack/packfile.cu`: the per-partition packed payload codec used inside shard `.cspack` cache files
- `include/CellShard/io/pack/execution_payload.cuh` and
  `src/io/pack/execution_payload.cu`: atomic CSPACK publication, exact
  compatibility/checksum validation, contiguous fetch ownership, and one-copy
  CUDA staging for opaque caller-owned execution images
- `include/CellShard/access/adapter.cuh` and
  `include/CellShard/access/fallback_adapters.cuh`: compile-time adapter
  handles and dense/compressed fallback adapters

## Core Concepts

- `partition`: an explicit selection within a logical domain; legacy stored row
  partitions are compatibility instances, not the semantic definition
- `shard`: a physical compatibility/delivery grouping, not biological ownership
- `adapter_view<Binding>`: a typed header-only handle that lets callers bind
  their own archive and pack contexts to CellShard metadata without virtual
  dispatch
- `archive_adapter<Binding>`: caller-specialized access to shape, assay,
  cell-span, feature, partition, shard, and payload metadata
- `pack_adapter<Binding>`: caller-specialized execution payload description,
  byte preflight, staging, and pack read/write hooks
- `archive_to_pack<ArchiveBinding, PackBinding, Policy>`:
  caller-overridable conversion from archive payload to pack payload
- `blocked_ell`: a Cellerator-owned sparse execution layout that CellShard can persist and stage through adapters
- `cellshard::dense` in `CellShard/formats/dense.cuh` owns or attaches to host
  dense payloads for fallback storage and staging. Pack files use packed rows.
- `cellshard::compressed` in `CellShard/formats/compressed.cuh`: owned host
  CSR/CSC payloads for fallback ingest, packing, and staging
- `cellshard::triplet` in `CellShard/formats/triplet.cuh`: owned host COO
  entries for ingest and packing, with duplicate coordinates retained
- `sharded<T>`: metadata plus optional loaded payload pointers for a partitioned matrix collection
- `shard_storage`: the bound storage backend used for lazy fetch/materialization
- `.csh5`: the current canonical durable CellShard dataset and append source,
  not necessarily the permanent execution substrate
- `.cshard`: the experimental standby HDF5-free native archive format
- `.cspool`: the local ingest-spool part format used before final `.csh5` assembly
- `.cspack`: the generated execution artifact used for fast multithreaded fetch and delivery

CellShard still exposes runtime masking as a compatibility runtime surface while
generic sparse compute primitives migrate toward Cellerator. It is not a
biology-specific QC policy. Biological group definitions such as mitochondrial,
ribosomal, or hemoglobin feature rules are compiled by BioPrep and passed in as
ordinary `uint32_t` feature-group masks. Runtime row masks and
feature masks are independent: a feature can belong to one or more groups and
still be excluded from a particular masked reduction or explicit rebuild.

The explicit `manual_reoptimize_masked_sparse()` hook rebuilds a masked sparse
view only when the caller asks for it and reports compact kept-row,
kept-feature, live-nnz, layout, and byte metadata. Automatic reoptimization is
intentionally not enabled yet; the public prediction placeholder records the
future inputs: density change, row/feature drop ratios, layout padding change,
estimated rebuild cost, and expected repeated-use count.

## Python Binding Posture

The Python package is native-first for `.csh5` datasets. `cellshard.open(path).matrix()`,
`matrix(format="native")`, `rows(...)`, slicing, and `head(...)` return lazy
native view objects by default. Those objects expose metadata and only fetch
payloads when a partition, shard, or explicit conversion method is requested.

Expensive interop is opt-in:

- `format="csr"` returns `CsrMatrixExport`
- `format="scipy"` builds a SciPy CSR matrix
- `format="torch"` imports Torch and builds a `torch.sparse_csr_tensor`
- `NativeMatrixView.to_csr()`, `.to_scipy_csr()`, and `.to_torch_sparse_csr()`
  make full-matrix conversion explicit
- `NativeRowSelection.to_csr()`, `.to_scipy_csr()`, and
  `.to_torch_sparse_csr()` make selected-row conversion explicit

Native partition fetch returns typed objects such as `BlockedEllPartition` and
`SlicedEllPartition`. Stored values are exposed as raw 16-bit storage
(`values_storage`) by default; call `values_float32()` when inspection really
needs expanded floats.

## Ownership Boundary

- CellShard owns a host-only sparse H5AD reader and optional bounded source ingest, metadata capture, local `.cspool` staging, and one-pass emission of an immutable canonical sparse matrix when `CELLSHARD_BUILD_INGEST=ON`.
- BioPrep owns conventional preprocessing workflows, normalization decisions,
  and biological QC/marker policy.
- Cellerator owns biomath, accelerator compute, ML/model workflows, Torch
  interop, trajectory logic, and reusable numerical kernels above CellShard
  storage/runtime surfaces.
- CellShard may feed both BioPrep and Cellerator through metadata, selected-row
  exports, and resident buffers without owning their numerical or workflow
  semantics.
- CellShard owns partitioning, sharding, biological cell/feature/assay indexing,
  CSPACK generation, CSPACK delivery, and append-only canonical/runtime
  generation management.
- The caller owns optimized matrix layout policy. Cellerator-owned layouts such
  as Blocked-ELL, Sliced-ELL, and quantized Blocked-ELL bind to CellShard
  through Cellerator adapter headers instead of public CellShard matrix aliases.
- Once ingest emits a canonical matrix to CellShard storage, row and column membership is immutable for that canonical generation.

## Storage Model

CellShard has two different storage roles, and the distinction matters:

- `.csh5` is the canonical container. It stores the durable dataset header, partition and shard layout tables, dataset and provenance metadata, optional browse and observation metadata, authoritative payload arrays, and runtime-service metadata such as generation identity and execution ownership hints.
- `.cspack` is the execution-facing runtime format. CellShard builds versioned CSPACK generations from `.csh5` and serves those CSPACK artifacts to executor clients for low-latency multithreaded access.
- `.cshard` is an experimental standby archive. It can be inspected,
  validated, converted from `.csh5`, and read directly by row range without
  HDF5, but it does not replace `.csh5` in production paths yet. Its
  multi-assay path writes one global observation table, per-assay feature
  tables, exact or partial observation-level row maps, and either CSR fallback
  payloads or already optimized bucketed Blocked-ELL/Sliced-ELL assay-shard
  blobs. CSPACK remains a coordinated single-assay execution artifact.

When optional CellShard ingest is enabled, there is also a bounded local ingest spool:

- ingest can spill intermediate `.cspool` partition artifacts to a machine-local SSD spool before the final `.csh5` is assembled
- that spool is not an archive format and is not part of the steady-state runtime contract
- its purpose is to avoid rereading expensive source matrices while preserving `.csh5` as the durable source of truth
- manifest-driven ingest accepts Matrix Market (`mtx`, `tenx_mtx`), 10x feature-barcode HDF5 (`tenx_h5`), sparse H5AD (`h5ad`, decoded by the native `anndatapp` module backend), and dense count-like Loom matrices (`loom`); `binary` manifest rows remain unsupported
- H5AD feature metadata uses the `var` index as the canonical feature ID and looks up optional columns only by the exact names `feature_name` and `feature_type`. If `feature_name` is absent, the ID supplies the name; if `feature_type` is absent, the type is empty. Values are formatted as text, and nullable entries in the packed feature table become empty strings. The source API's `optional<string>` metadata reads preserve the distinction between null and empty. CellShard does not guess gene names or biological types.
- The native H5AD reader follows the versioned sparse encoding contract implemented by the `anndatapp` C++ module. It rejects unversioned files, legacy h5sparse, unsupported compound encodings, dense matrices, and other unsupported encodings; it does not fall back to a legacy parser or convert inputs automatically. CellShard's matrix boundary accepts CSR and CSC.
- `working_bytes` separately bounds the reader payload buffers and the `anndata` scratch area. Returned metadata/output storage and HDF5 internal buffers are outside those bounds. If an indivisible sparse major segment exceeds its bound, the read fails with a request to increase the explicit budget rather than loading the full matrix.
- optimized MTX-series ingest accepts feature-by-cell Matrix Market sources and
  writes cells-by-features optimized bucketed Sliced-ELL payloads directly:
  `cellshard ingest mtx-series (--manifest series.tsv | --root series_dir) --out dataset.csh5`
  when built with `CELLSHARD_BUILD_INGEST=ON`
- the MTX-series path defaults to cached row-NNZ planning, automatic CPU worker
  selection, all visible CUDA devices, and serialized HDF5 append; use
  `--prewarm-only`, `--cpu-workers`, `--gpus`, and `--cache-root` to make those
  controls explicit
- 10x HDF5 and Loom are interpreted as feature-by-cell source matrices and emitted as CellShard rows=cells, columns=features; Loom layer selection uses `matrix_source=layer:<name>`
- row-aligned parts and shard-aligned fetch units are still the persistent contract; ingest does not split one cell across parts or shards

The intended posture is:

1. keep `.csh5` as the source of truth and archive
2. bind the `.csh5` container and inspect its metadata cheaply
3. materialize or refresh the active CSPACK generation from `.csh5`
4. serve CSPACK data from the `.csh5` owner host to local or remote executors
5. fetch host partitions from the active CSPACK generation
6. stage those fetched partitions or shards to GPU

The cache and delivery directories should stay legible on disk. The current
intended layout is:

```text
<cache_root>/
  instances/
    <fingerprint>/
      metadata/
        manifest.txt
      packs/
        plan.<execution_plan_generation>-pack.<pack_generation>-epoch.<service_epoch>/
          shard.<id>.cspack
```

The fingerprinted instance keeps source identity stable, while the directory
names around it make it obvious where manifests and the currently published
CSPACK generation live.

CSPACK carries the runtime-ready shard payload. For sliced datasets that is the
native bucketed sliced partition payload. For Blocked-ELL it is the bucketed
Blocked-ELL partition representation used by hot reads, with canonical order
reconstructed only for compatibility callers.

Do not think of `.csh5` as the final hot execution substrate. `.csh5` is the durable canonical source and append target, while `.cspack` is the runtime format used for high-throughput repeated access and delivery.

The standby `.cshard` command surface is:

```text
cellshard cshard inspect dataset.cshard
cellshard cshard validate dataset.cshard
cellshard cshard read-rows dataset.cshard --start 0 --count 16
cellshard cshard convert dataset.csh5 --out dataset.cshard
```

The intended workflow is:

1. bind a `.csh5` storage backend and load metadata
2. inspect partitions and shard boundaries
3. ensure the needed CSPACK generation exists for the active execution epoch
4. serve or fetch host partitions or shards from the active CSPACK generation
5. optionally upload or stage them to GPU, and keep repeated hot readers on device-resident execution partitions when the generation is unchanged
6. run higher-level compute outside CellShard

Note on naming:

- `runtime/storage/shard_storage.cuh` is the public storage-role surface
- the older `runtime/layout/shard_paths.cuh` name is retained only as a compatibility shim
- actual cache-pack path builders live in the `.csh5` runtime helpers, especially `src/io/csh5/preprocess_helpers_part.hh`

For large or remote source ingest, the practical write-side workflow is:

1. stream the source matrix once through bounded conversion windows
2. finish all filtering and shape-changing decisions before canonical CellShard emission
3. spill bounded `.cspool` part artifacts to machine-local spool storage
4. assemble or append the final `.csh5` from that local spool
5. build or refresh the active CSPACK generation on the machine that owns the `.csh5` source

## Operating Model

CellShard is intended to run as an owner-hosted runtime service, even when the
entire workflow stays on one machine.

The important rule is:

- `.csh5` stays on the owner host as the durable canonical source
- `.cspack` is the execution artifact that readers and executors consume
- optional CellShard ingest finishes filtering and immutable canonical emission
  before the runtime side takes over
- CellShard owns pack preparation, delivery, append staging, and generation
  cutover

### Single-Machine Operation

On one machine, CellShard should still behave like a service with clear roles:

- one owner-side coordinator controls the active generation and decides whether
  reads come from the current published generation or a staged append
- one master `.csh5` reader owns canonical file access during hot operation so
  HDF5/file-lock behavior stays predictable
- pack-preparation workers build or refresh CSPACK generations from `.csh5`
- local executor threads read the prepared CSPACK generation for fast
  multithreaded random access
- spool-write workers may receive new canonical or derived data and stage it
  without mutating the active generation in place

Executor-facing runtime APIs should therefore fail when the required published
pack is absent instead of reopening `.csh5` and rebuilding execution state on
the fly. Owner-side runtime code may still perform that recovery when it is
explicitly acting as the canonical reader and pack-preparation authority.

The network layer is absent in this mode, but the synchronization model should
stay the same as distributed mode:

- readers consume published CSPACK generations
- writers stage append-only updates separately
- the coordinator publishes a new generation only after pack rebuild is ready
- active canonical payloads are not moved or overwritten during hot reads

The intended single-machine flow is:

1. Cellerator finishes filtering and emits an immutable canonical matrix
2. CellShard assembles or appends `.csh5`
3. CellShard builds the active CSPACK generation locally
4. executor threads read from pack, not directly from `.csh5`
5. staged writes remain separate until a publish/cutover event

### Distributed Operation

In distributed mode, the same owner-service contract remains in force:

- one owner node holds the canonical `.csh5`
- executor nodes do not copy `.csh5` as their normal operating model
- the owner node prepares and delivers CSPACK data or CSPACK generations to remote
  executors
- remote nodes may keep local pack caches, but those are runtime artifacts and
  not sources of truth

The owner node should provide these responsibilities:

- canonical `.csh5` access and metadata inspection
- CSPACK generation and rebuild
- shard ownership and generation routing
- append staging and publish/cutover
- CSPACK delivery to remote executors

Executor nodes should provide these responsibilities:

- request shard or CSPACK data for the active generation
- keep node-local delivered packs only as execution caches
- execute against CSPACK artifacts without assuming ownership of `.csh5`
- accept cutover to newer generations when the owner publishes them

The intended distributed flow is:

1. Cellerator emits an immutable canonical matrix to the owner-side CellShard builder
2. the owner node appends or assembles `.csh5`
3. the owner node builds the active CSPACK generation
4. executor nodes fetch or receive CSPACK data for their assigned shards
5. reads continue on the published generation while append staging happens separately
6. the owner publishes a new generation only after the replacement pack set is ready

### Runtime Threads And Roles

The exact thread counts can change, but the runtime should scale around these
roles:

- owner-side coordinator for generation state and routing
- owner-side master `.csh5` reader
- owner-side pack preparation and delivery workers
- owner-side spool receive/write staging workers
- optional network delivery workers in distributed mode
- executor-side pack readers / execution workers

This is intentionally not a model where every worker opens and mutates `.csh5`
freely. The point of the service model is to keep canonical file access narrow
and make CSPACK delivery the fast path.

## Live Operation

- Hot reads use versioned CSPACK generations, not in-place mutation of active payloads.
- While reads are active, canonical matrix payloads are append-only: new generations may be appended, but active payloads may not be moved or overwritten.
- Writers may stage new spool content concurrently, but publish/cutover happens only when the runtime switches to a new generation.
- Maintenance mode is the explicit state where overwrite or relocation of canonical payloads is permitted.

Generation handling should follow these rules:

- `canonical_generation` identifies the immutable canonical matrix generation
- `execution_plan_generation` identifies the execution ownership/layout plan
- `pack_generation` identifies the currently prepared runtime pack set
- `service_epoch` identifies the currently published read epoch
- the active CSPACK path should be generation-qualified so read-only
  pack reuse is tied to the published runtime generation, not only to source
  file timestamps
- staged appends may create newer canonical or execution generations before
  they become the published read generation

## Build And Package Surface

CellShard can be built as a standalone project and exports component-scoped CMake targets:

- `headers`
- `inspect`
- `anndata_ingest` (always built; host-only sparse H5AD access)
- `runtime`
- `ingest` (optional CUDA-backed dataset ingest)
- `export`
- `h5ad_python`

Native builds require CMake 3.28 or newer, Ninja 1.11 or newer, Clang 18 or
newer with its matching `clang-scan-deps`, and C++20. CUDA-enabled builds also
require CUDA C++20 or newer. Caller-selected higher language standards such as
C++23 remain active. Host C++ extensions are disabled.

The installed native `anndatapp` CMake package must have its HDF5 backend enabled,
and HDF5 C must be available. Pass the prefix containing `anndatappConfig.cmake`
through `CMAKE_PREFIX_PATH` or `anndatapp_DIR`. The always-built H5AD target does
not require CUDA or Python; the Python `anndata`, `h5py`, and `scipy` packages are
only needed to generate the optional CMake test fixtures.

Example standalone configure:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=/usr/bin/clang-scan-deps-18 \
  -DCMAKE_PREFIX_PATH=/path/to/anndatapp-install
```

CMake can locate a versioned scanner automatically; set
`CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS` when it is installed outside the normal
search path. When `CELLSHARD_BUILD_TESTS=ON`, the host H5AD test target is built
even if export helpers are disabled. CTest registers its fixture-backed run
only when the selected Python interpreter can import `anndata`, `h5py`, and
`scipy`.

Typical package use:

```cmake
find_package(CellShard REQUIRED COMPONENTS anndata_ingest)
target_link_libraries(my_tool PRIVATE CellShard::anndata_ingest)
```

The public H5AD API is available from `<CellShard/ingest/anndata.hh>`. The
package also provides `CellShard::inspect`, `CellShard::export`, and the CUDA
runtime/ingest components when those features are enabled.

Inspect-only include:

```cpp
#include <CellShard/core/cuda_compat.cuh>
#include <CellShard/runtime/layout/sharded.cuh>
```

CUDA/runtime umbrella include:

```cpp
#include <CellShard/CellShard.hh>
```

If CellShard is configured with `CELLSHARD_ENABLE_CUDA=OFF`, the install does not export `CellShard::runtime`.
For a standalone CUDA build, select the GPU targets with
`CMAKE_CUDA_ARCHITECTURES`. When upgrading from a build that used the retired
CUDA optimization modes, use a fresh build directory and install prefix.

Python package basics:

```bash
python -m pip install .
python -m pip wheel . --no-deps
```

The Python package currently targets Linux `x86_64` and Python `3.10`-`3.13`. Wheel builds use the native CMake toolchain requirements above and need the installed `anndatapp` CMake package with HDF5 enabled on `CMAKE_PREFIX_PATH` or `anndatapp_DIR`; Python package dependencies do not supply this compiled dependency. Wheels package the Python extension plus Python-facing helpers. The Python surface now exposes both low-level file helpers and an owner/client bootstrap model built around serialized metadata snapshots; the client-facing retrieval path is still layered on the canonical container plus pack runtime model.

Hosted CI and portability notes live in `SUPPORT.md`.

## Python Surface

The Python package exposes an easy high-level facade plus lower-level owner/client helpers:

- `open(...)` / `Dataset`
- `open_dataset` / `DatasetFile`
- `open_dataset_owner` / `DatasetOwner`
- `bootstrap_dataset_client` / `DatasetClient`
- `load_dataset_summary`
- `load_dataset_as_csr`
- `load_dataset_rows_as_csr`
- `materialize_derived_dataset`
- `load_dataset_global_metadata_snapshot`
- `serialize_global_metadata_snapshot`
- `deserialize_global_metadata_snapshot`
- `make_client_snapshot_ref`
- `validate_client_snapshot_ref`
- `stage_append_only_runtime_service`
- `publish_runtime_service_cutover`
- `describe_pack_delivery`
- `DatasetFile.materialize_partition`
- `DatasetClient.materialize_torch_sparse_csr`
- `DatasetClient.materialize_rows_torch_sparse_csr`
- `DatasetClient.materialize_scipy_csr`
- `DatasetClient.materialize_rows_scipy_csr`
- `write_h5ad`

For ordinary Python use, prefer the high-level facade:

```python
import cellshard

ds = cellshard.open("/path/to/dataset.csh5")
batch = ds[:256]                  # torch sparse CSR by default
preview = ds.head(32, format="scipy")
info = ds.describe()
```

For a quick smoke check after install:

```bash
python -c "import cellshard; print(cellshard.__version__)"
```

## Quick Orientation

If you are browsing the code for the first time:

- start with `include/CellShard/CellShard.hh`
- read `include/CellShard/formats/` to understand the matrix types
- read `include/CellShard/io/pack/packfile.cuh` and `src/io/pack/packfile.cu` if you care about the packed part codec used inside shard `.cspack` files
- read `include/CellShard/runtime/layout/sharded.cuh` and `include/CellShard/runtime/host/sharded_host.cuh` for the host-side model
- read `include/CellShard/runtime/device/sharded_device.cuh` for upload and staging
- read `include/CellShard/io/csh5/api.cuh`, `src/io/csh5/create.cc`, `src/io/csh5/metadata.cc`, `src/io/csh5/finalize_preprocess.cc`, `src/io/csh5/write.cc`, and `src/io/csh5/runtime/` if you care about the `.csh5` container and shard `.cspack` runtime caches
- read `include/CellShard/runtime/distributed/distributed.cuh` if you care about local multi-GPU placement over caller-supplied device/stream bindings; execution topology and collective policy remain caller-owned

## Notes

- Blocked-ELL is the preferred sparse layout for persisted execution and staging.
- `.csh5` is the canonical container; `.cspack` generations are the hot runtime delivery format.
- CellShard stays Torch-free by design.
- Build output is ignored in the repo-level `.gitignore`.
