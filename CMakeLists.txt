cmake_minimum_required(VERSION 3.28)

option(CELLSHARD_ENABLE_CUDA "Build the CellShard CUDA runtime and staging surfaces." ON)

if(CELLSHARD_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_COMPILER)
        if(DEFINED ENV{CUDACXX} AND NOT "$ENV{CUDACXX}" STREQUAL "")
            set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA compiler" FORCE)
        elseif(EXISTS "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9/bin/nvcc")
            set(CMAKE_CUDA_COMPILER
                "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9/bin/nvcc"
                CACHE FILEPATH "CUDA compiler" FORCE)
            message(STATUS "Defaulting CellShard CUDA compiler to the local HPC SDK nvcc")
        endif()
    endif()

    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        if(DEFINED ENV{CUDAHOSTCXX} AND NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
            set(CMAKE_CUDA_HOST_COMPILER "$ENV{CUDAHOSTCXX}" CACHE FILEPATH "CUDA host compiler" FORCE)
        elseif(EXISTS "/usr/bin/g++-12")
            set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-12" CACHE FILEPATH "CUDA host compiler" FORCE)
            message(STATUS "Defaulting CellShard CUDA host compiler to /usr/bin/g++-12 for nvcc compatibility")
        endif()
    endif()

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70)
    endif()

    project(CellShard LANGUAGES C CXX CUDA)
else()
    project(CellShard LANGUAGES C CXX)
    message(WARNING
        "Building CellShard without CUDA. "
        "This enables a slow host-only inspect/materialize mode for portability, not the normal GPU runtime path.")
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
elseif(CMAKE_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "CellShard requires CMAKE_CXX_STANDARD >= 20.")
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 20)
elseif(CELLSHARD_ENABLE_CUDA AND CMAKE_CUDA_STANDARD LESS 20)
    message(FATAL_ERROR "CUDA-enabled CellShard requires CMAKE_CUDA_STANDARD >= 20.")
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 18)
    message(FATAL_ERROR
        "CellShard requires Clang 18 or newer for its C++20 module dependency. "
        "Configure with -DCMAKE_CXX_COMPILER=clang++-18 or a matching newer Clang.")
endif()

if(NOT CMAKE_GENERATOR STREQUAL "Ninja")
    message(FATAL_ERROR "CellShard requires Ninja 1.11 or newer for C++20 module dependency scanning.")
endif()

execute_process(
    COMMAND "${CMAKE_MAKE_PROGRAM}" --version
    RESULT_VARIABLE cellshard_ninja_status
    OUTPUT_VARIABLE cellshard_ninja_version
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT cellshard_ninja_status EQUAL 0
   OR cellshard_ninja_version VERSION_LESS 1.11)
    message(FATAL_ERROR
        "CellShard requires Ninja 1.11 or newer; ${CMAKE_MAKE_PROGRAM} reported "
        "'${cellshard_ninja_version}'.")
endif()

string(REGEX MATCH "^[0-9]+" cellshard_clang_major "${CMAKE_CXX_COMPILER_VERSION}")
if(NOT CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS)
    find_program(CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS
        NAMES "clang-scan-deps-${cellshard_clang_major}" clang-scan-deps)
endif()
if(NOT CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS)
    message(FATAL_ERROR
        "CellShard requires clang-scan-deps matching Clang ${cellshard_clang_major}. "
        "Install the matching LLVM tools package or set CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS.")
endif()

execute_process(
    COMMAND "${CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS}" --version
    RESULT_VARIABLE cellshard_scanner_status
    OUTPUT_VARIABLE cellshard_scanner_version
    ERROR_VARIABLE cellshard_scanner_error
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT cellshard_scanner_status EQUAL 0)
    message(FATAL_ERROR
        "Unable to run the configured clang-scan-deps at "
        "${CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS}: ${cellshard_scanner_error}")
endif()
set(cellshard_scanner_major "")
if("${cellshard_scanner_version}\n${cellshard_scanner_error}" MATCHES
   "[Vv]ersion[ \t]+([0-9]+)")
    set(cellshard_scanner_major "${CMAKE_MATCH_1}")
endif()
if(NOT cellshard_scanner_major STREQUAL cellshard_clang_major)
    message(FATAL_ERROR
        "CellShard requires clang-scan-deps matching Clang ${cellshard_clang_major}; "
        "${CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS} reports '${cellshard_scanner_version}'.")
endif()

message(STATUS
    "CellShard C++ modules: Clang ${CMAKE_CXX_COMPILER_VERSION}, "
    "${CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS}, CMake ${CMAKE_VERSION}, "
    "Ninja ${cellshard_ninja_version}")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CELLSHARD_VERSION 0.1.0)

option(CELLSHARD_BUILD_EXPORT "Build the CellShard export helpers." ON)
option(CELLSHARD_BUILD_INGEST "Build optional CUDA-backed CellShard dataset ingest and checks." OFF)
option(CELLSHARD_ENABLE_PYTHON "Build the optional CellShard Python bindings." OFF)
option(CELLSHARD_BUILD_APPS "Build optional CellShard applications." ON)
option(CELLSHARD_BUILD_TESTS "Build CellShard-local test targets." OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CELLSHARD_BUILD_APPS)
    set(cellshard_serve_default ON)
else()
    set(cellshard_serve_default OFF)
endif()
option(CELLSHARD_BUILD_SERVE "Build the local daemon and native client." ${cellshard_serve_default})
option(CELLSHARD_BUILD_RDS_SERVE "Enable the host RDS daemon and subprocess reader." OFF)
option(CELLSHARD_BUILD_PRELOADED_SERVE "Serve matrices preloaded through Cellerator I/O." OFF)
if(CELLSHARD_BUILD_SERVE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "CELLSHARD_BUILD_SERVE requires Linux.")
endif()
if(CELLSHARD_BUILD_RDS_SERVE AND
        (NOT CELLSHARD_BUILD_SERVE OR NOT CELLSHARD_BUILD_APPS OR NOT CELLSHARD_BUILD_EXPORT
         OR CELLSHARD_ENABLE_CUDA))
    message(FATAL_ERROR "RDS serving requires the host CellShard executable with serve and export enabled.")
endif()
if(CELLSHARD_BUILD_PRELOADED_SERVE)
    if(NOT CELLSHARD_BUILD_SERVE OR NOT CELLSHARD_BUILD_APPS OR NOT CELLSHARD_BUILD_EXPORT
       OR CELLSHARD_ENABLE_CUDA)
        message(FATAL_ERROR "Preloaded serving requires the host CellShard executable with serve and export enabled.")
    endif()
    find_package(Cellerator CONFIG REQUIRED COMPONENTS io)
endif()
option(CELLSHARD_ENABLE_CUDA_LINEINFO "Emit CUDA line mapping for Nsight profiling." OFF)
option(CELLSHARD_ENABLE_CELLERATOR_QUANTIZED "Build quantized storage plumbing against Cellerator's quantized format ABI." ON)
set(CELLSHARD_CELLERATOR_SOURCE_DIR "" CACHE PATH
    "Local Cellerator source tree used by CellShard.")
set(CELLSHARD_CELLERATOR_BUILD_DIR "" CACHE PATH
    "Build directory containing Cellerator's compiled host modules.")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CELLSHARD_CELLERATOR_BUILD_DIR)
    if(CELLSHARD_ENABLE_CUDA OR NOT CELLSHARD_BUILD_APPS OR NOT CELLSHARD_BUILD_EXPORT)
        message(FATAL_ERROR "CELLSHARD_CELLERATOR_BUILD_DIR requires the CPU cellshard executable.")
    endif()
    set(_host_modules "${CELLSHARD_CELLERATOR_BUILD_DIR}/CelleratorHostModules.cmake")
    if(NOT EXISTS "${_host_modules}")
        message(FATAL_ERROR
            "Missing ${_host_modules}. Configure Cellerator with Clang/Ninja, "
            "CELLERATOR_ENABLE_CUDA=OFF and CELLERATOR_ENABLE_MODULES=ON, then build cellerator_module.")
    endif()
    include("${_host_modules}")
    set(_cellshard_target "${CMAKE_CXX_COMPILER_TARGET}")
    if(NOT _cellshard_target)
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
            OUTPUT_VARIABLE _cellshard_target OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _cellshard_config)
    if(NOT Cellerator_HOST_MODULE_FORMAT STREQUAL "1"
       OR NOT Cellerator_HOST_MODULE_CLANG_VERSION STREQUAL CMAKE_CXX_COMPILER_VERSION
       OR NOT Cellerator_HOST_MODULE_TARGET STREQUAL _cellshard_target
       OR NOT Cellerator_HOST_MODULE_CONFIG STREQUAL CMAKE_BUILD_TYPE
       OR NOT Cellerator_HOST_MODULE_CXX_STANDARD STREQUAL "20"
       OR NOT Cellerator_HOST_MODULE_CXX_FLAGS STREQUAL CMAKE_CXX_FLAGS
       OR NOT "${Cellerator_HOST_MODULE_CONFIG_FLAGS}" STREQUAL "${CMAKE_CXX_FLAGS_${_cellshard_config}}"
       OR NOT CMAKE_CXX_STANDARD STREQUAL "20")
        message(FATAL_ERROR
            "Incompatible Cellerator host modules at ${_host_modules}. "
            "Use the same Clang version, target, build type, C++20 and C++ flags in both builds.")
    endif()
    foreach(_artifact IN ITEMS "${Cellerator_HOST_MODULE_PRIMARY}" "${Cellerator_HOST_MODULE_TENSOR}"
                                ${Cellerator_HOST_MODULE_LIBRARIES})
        if(NOT EXISTS "${_artifact}")
            message(FATAL_ERROR
                "Missing Cellerator host module artifact '${_artifact}'. Run "
                "cmake --build \"${CELLSHARD_CELLERATOR_BUILD_DIR}\" --target cellerator_module first.")
        endif()
    endforeach()
    file(REAL_PATH "${Cellerator_HOST_MODULE_SOURCE_DIR}" _producer_source)
    if(CELLSHARD_CELLERATOR_SOURCE_DIR)
        file(REAL_PATH "${CELLSHARD_CELLERATOR_SOURCE_DIR}" _consumer_source)
        if(NOT _producer_source STREQUAL _consumer_source)
            message(FATAL_ERROR "CellShard source headers must come from the Cellerator module producer at '${_producer_source}'.")
        endif()
    endif()
    set(CELLSHARD_CELLERATOR_SOURCE_DIR "${_producer_source}")
endif()

if(CELLSHARD_ENABLE_CUDA AND NOT TARGET CUDA::cudart)
    find_package(CUDAToolkit REQUIRED)
endif()

if(CELLSHARD_INSTALL_PREPROCESS AND NOT CELLSHARD_ENABLE_CUDA)
    message(FATAL_ERROR "CELLSHARD_INSTALL_PREPROCESS requires CELLSHARD_ENABLE_CUDA=ON")
endif()
if(CELLSHARD_BUILD_INGEST AND NOT CELLSHARD_ENABLE_CUDA)
    message(FATAL_ERROR "CELLSHARD_BUILD_INGEST requires CELLSHARD_ENABLE_CUDA=ON")
endif()

find_package(HDF5 REQUIRED COMPONENTS C)
if(NOT TARGET anndatapp::anndatapp
   OR (NOT DEFINED ANNDATAPP_HAS_HDF5 AND NOT DEFINED ANNDATAPP_ENABLE_HDF5))
    find_package(anndatapp CONFIG REQUIRED)
endif()
if(DEFINED ANNDATAPP_HAS_HDF5)
    set(_cellshard_anndata_hdf5 ${ANNDATAPP_HAS_HDF5})
else()
    set(_cellshard_anndata_hdf5 ${ANNDATAPP_ENABLE_HDF5})
endif()
if(NOT _cellshard_anndata_hdf5)
    message(FATAL_ERROR "CellShard requires anndatapp installed with its HDF5 backend enabled.")
endif()
unset(_cellshard_anndata_hdf5)

if(NOT CELLSHARD_CELLERATOR_SOURCE_DIR)
    get_filename_component(cellshard_cellerator_parent
        "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
    if(EXISTS "${cellshard_cellerator_parent}/include/Cellerator/common/types.hh")
        set(CELLSHARD_CELLERATOR_SOURCE_DIR "${cellshard_cellerator_parent}" CACHE PATH
            "Local Cellerator source tree used by CellShard." FORCE)
    endif()
endif()

if(NOT CELLSHARD_CELLERATOR_SOURCE_DIR)
    message(FATAL_ERROR
        "CellShard requires the Cellerator source parent for its canonical matrix headers. "
        "Set CELLSHARD_CELLERATOR_SOURCE_DIR to a Cellerator source tree.")
endif()

get_filename_component(CELLSHARD_CELLERATOR_SOURCE_DIR
    "${CELLSHARD_CELLERATOR_SOURCE_DIR}" ABSOLUTE)
set(CELLSHARD_CELLERATOR_INCLUDE_ROOT "${CELLSHARD_CELLERATOR_SOURCE_DIR}/include")
set(cellshard_compat_include "${CMAKE_CURRENT_SOURCE_DIR}/compat/include")
if(NOT EXISTS "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/tensor/base/device_views.cuh")
    message(FATAL_ERROR "CELLSHARD_CELLERATOR_SOURCE_DIR must provide Cellerator/tensor/base/device_views.cuh")
endif()
if(NOT EXISTS "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/interop/formats/affine_blocked_ell.hh"
   OR NOT EXISTS "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/interop/formats/affine_blocked_ell_view.hh"
   OR NOT EXISTS "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/tensor/quantized/blocked_ell.hh")
    message(FATAL_ERROR
        "CELLSHARD_CELLERATOR_SOURCE_DIR must provide the retained affine interop and its "
        "include/Cellerator/tensor/quantized/blocked_ell.hh dependency")
endif()

if(CELLSHARD_ENABLE_CUDA AND NOT TARGET cellshard_cellerator_compute_matrix_convert)
    if(CELLSHARD_CELLERATOR_SOURCE_DIR
       AND EXISTS "${CELLSHARD_CELLERATOR_SOURCE_DIR}/src/layout/conversion/bucket.cu"
       AND EXISTS "${CELLSHARD_CELLERATOR_SOURCE_DIR}/src/layout/conversion/compressed.cu")
        add_library(cellshard_cellerator_compute_matrix_convert STATIC
            "${CELLSHARD_CELLERATOR_SOURCE_DIR}/src/layout/conversion/bucket.cu"
            "${CELLSHARD_CELLERATOR_SOURCE_DIR}/src/layout/conversion/compressed.cu"
        )
        if(NOT TARGET Cellerator::compute_matrix_convert)
            add_library(Cellerator::compute_matrix_convert ALIAS cellshard_cellerator_compute_matrix_convert)
        endif()
        target_include_directories(cellshard_cellerator_compute_matrix_convert PUBLIC
            "$<BUILD_INTERFACE:${CELLSHARD_CELLERATOR_INCLUDE_ROOT}>"
        )
        target_compile_features(cellshard_cellerator_compute_matrix_convert PUBLIC cxx_std_20)
        target_link_libraries(cellshard_cellerator_compute_matrix_convert PUBLIC CUDA::cudart)
        if(TARGET CUDA::cudart)
            target_link_libraries(cellshard_cellerator_compute_matrix_convert PRIVATE CUDA::cudart)
        endif()
        if(TARGET CUDA::cusparse)
            target_link_libraries(cellshard_cellerator_compute_matrix_convert PRIVATE CUDA::cusparse)
        endif()
        set_target_properties(cellshard_cellerator_compute_matrix_convert PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
    else()
        message(FATAL_ERROR
            "CELLSHARD_ENABLE_CUDA requires Cellerator compatibility sources for GPU-assisted sparse layout conversion. "
            "Build from the Cellerator source parent or set CELLSHARD_CELLERATOR_SOURCE_DIR.")
    endif()
endif()

function(cellshard_enable_perf target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -DNDEBUG -march=native -mtune=native>
    )
    if(CELLSHARD_ENABLE_CUDA)
        set(cellshard_cuda_perf_flags
            -O3
            --use_fast_math
            --expt-relaxed-constexpr
            --expt-extended-lambda
            -Xptxas=-O3,-dlcm=ca
        )
        if(CELLSHARD_ENABLE_CUDA_LINEINFO)
            list(APPEND cellshard_cuda_perf_flags -lineinfo)
        endif()
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:${cellshard_cuda_perf_flags}>
        )
        set_target_properties(${target} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE YES)
    endif()
endfunction()

function(cellshard_assert_no_torch_dependency target)
    foreach(cellshard_link_property IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
        get_target_property(cellshard_links ${target} ${cellshard_link_property})
        if(NOT cellshard_links OR cellshard_links STREQUAL "cellshard_links-NOTFOUND")
            continue()
        endif()
        foreach(cellshard_link IN LISTS cellshard_links)
            if("${cellshard_link}" MATCHES "(^|::)(torch|Torch|ATen|c10)($|::)")
                message(FATAL_ERROR
                    "CellShard target ${target} must not depend on libtorch/Torch. "
                    "Keep Torch interop in Cellerator's src/torch/ boundary.")
            endif()
        endforeach()
    endforeach()
endfunction()

add_library(cellshard_headers INTERFACE)
add_library(CellShard::headers ALIAS cellshard_headers)
set_target_properties(cellshard_headers PROPERTIES EXPORT_NAME headers)
target_include_directories(cellshard_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cellshard_headers INTERFACE cxx_std_20)
if(CELLSHARD_ENABLE_CUDA)
    target_link_libraries(cellshard_headers INTERFACE $<BUILD_INTERFACE:cellshard_cellerator_compute_matrix_convert>)
endif()
target_include_directories(cellshard_headers INTERFACE
    $<BUILD_INTERFACE:${cellshard_compat_include}>
    $<BUILD_INTERFACE:${CELLSHARD_CELLERATOR_INCLUDE_ROOT}>
)
if(CELLSHARD_ENABLE_CUDA)
    target_compile_definitions(cellshard_headers INTERFACE CELLSHARD_ENABLE_CUDA=1)
else()
    target_compile_definitions(cellshard_headers INTERFACE CELLSHARD_ENABLE_CUDA=0)
endif()
if(CELLSHARD_ENABLE_CELLERATOR_QUANTIZED)
    target_compile_definitions(cellshard_headers INTERFACE CELLSHARD_ENABLE_CELLERATOR_QUANTIZED=1)
else()
    target_compile_definitions(cellshard_headers INTERFACE CELLSHARD_ENABLE_CELLERATOR_QUANTIZED=0)
endif()

add_library(cellshard_anndata_ingest STATIC
    src/ingest/anndata.cc
)
add_library(CellShard::anndata_ingest ALIAS cellshard_anndata_ingest)
set_target_properties(cellshard_anndata_ingest PROPERTIES EXPORT_NAME anndata_ingest)
target_include_directories(cellshard_anndata_ingest PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cellshard_anndata_ingest PUBLIC cxx_std_20)
target_link_libraries(cellshard_anndata_ingest PRIVATE anndatapp::anndatapp)
set_target_properties(cellshard_anndata_ingest PROPERTIES
    CXX_STANDARD ${CMAKE_CXX_STANDARD}
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS OFF
)
cellshard_assert_no_torch_dependency(cellshard_anndata_ingest)

set(cellshard_inspect_sources
    src/io/pack/packfile.cu
    src/io/pack/image_envelope.cc
    # CP-BP-13: CellShard-owned generic CSPACK execution envelope and staging.
    src/io/pack/execution_payload.cu
    src/io/csh5/create.cc
    src/io/csh5/metadata.cc
    src/io/csh5/finalize_preprocess.cc
    src/io/csh5/write.cc
    src/io/csh5/runtime/bind.cc
    src/io/csh5/runtime/headers.cc
    src/io/csh5/runtime/fetch.cc
    src/io/csh5/runtime/warm.cc
    src/io/csh5/archive_source.cc
    src/runtime/storage/shard_storage.cu
    src/runtime/source/local_file_source.cc
    src/runtime/residency/host.cc
)
set_source_files_properties(${cellshard_inspect_sources} PROPERTIES LANGUAGE CXX)
if(CELLSHARD_ENABLE_CUDA)
    list(APPEND cellshard_inspect_sources
        src/bucket/blocked_ell_bipartite_optimize_bridge.cu
    )
    set_source_files_properties(src/bucket/blocked_ell_bipartite_optimize_bridge.cu PROPERTIES LANGUAGE CUDA)
    list(APPEND cellshard_inspect_sources
        src/io/csh5/sliced_execution_cuda.cu
    )
    set_source_files_properties(src/io/csh5/sliced_execution_cuda.cu PROPERTIES LANGUAGE CUDA)
endif()

add_library(cellshard_inspect STATIC
    ${cellshard_inspect_sources}
)
add_library(CellShard::inspect ALIAS cellshard_inspect)
set_target_properties(cellshard_inspect PROPERTIES EXPORT_NAME inspect)
target_include_directories(cellshard_inspect
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
        ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(cellshard_inspect
    PUBLIC
        cellshard_headers
        ${HDF5_LIBRARIES}
)
if(CELLSHARD_ENABLE_CUDA)
    target_link_libraries(cellshard_inspect PUBLIC $<BUILD_INTERFACE:cellshard_cellerator_compute_matrix_convert> CUDA::cudart CUDA::cusparse)
endif()
set_target_properties(cellshard_inspect PROPERTIES
    CXX_STANDARD ${CMAKE_CXX_STANDARD}
    CXX_STANDARD_REQUIRED YES
)
cellshard_enable_perf(cellshard_inspect)
cellshard_assert_no_torch_dependency(cellshard_inspect)

# JBC cold compilation and host-runtime support is independently linkable so
# standalone/package consumers do not acquire CUDA merely by inspecting atom
# programs. Device transport remains in CellShard::runtime below.
file(GLOB_RECURSE CELLSHARD_JBC_HOST_SOURCES CONFIGURE_DEPENDS
    src/artifact/atom_store/*.cc
    src/compiler/*.cc
    src/runtime/v2/*.cc
)
add_library(cellshard_jbc_runtime_host STATIC ${CELLSHARD_JBC_HOST_SOURCES})
add_library(CellShard::jbc_runtime_host ALIAS cellshard_jbc_runtime_host)
set_target_properties(cellshard_jbc_runtime_host PROPERTIES
    EXPORT_NAME jbc_runtime_host
    CXX_STANDARD ${CMAKE_CXX_STANDARD}
    CXX_STANDARD_REQUIRED YES
)
target_link_libraries(cellshard_jbc_runtime_host PUBLIC CellShard::headers)
cellshard_assert_no_torch_dependency(cellshard_jbc_runtime_host)

set(CELLSHARD_EXPORT_TARGETS
    cellshard_headers
    cellshard_inspect
    cellshard_jbc_runtime_host
    cellshard_anndata_ingest
)
set(CELLSHARD_INSTALL_TARGETS
    cellshard_inspect
    cellshard_jbc_runtime_host
    cellshard_anndata_ingest
)
set(CELLSHARD_PACKAGE_COMPONENTS
    headers
    inspect
    jbc_runtime_host
    anndata_ingest
)
if(TARGET cellshard_cellerator_compute_matrix_convert)
    list(APPEND CELLSHARD_EXPORT_TARGETS cellshard_cellerator_compute_matrix_convert)
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_cellerator_compute_matrix_convert)
endif()

if(CELLSHARD_ENABLE_CUDA)
    set(CELLSHARD_NCCL_ROOT "" CACHE PATH
        "NCCL prefix used by the JBC collective runtime provider.")
    set(cellshard_nccl_hints ${CELLSHARD_NCCL_ROOT})
    if(EXISTS "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/comm_libs/12.9/nccl")
        list(APPEND cellshard_nccl_hints
            "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/comm_libs/12.9/nccl")
    endif()
    find_path(CELLSHARD_NCCL_INCLUDE_DIR NAMES nccl.h
        HINTS ${cellshard_nccl_hints} PATH_SUFFIXES include REQUIRED)
    find_library(CELLSHARD_NCCL_LIBRARY NAMES nccl
        HINTS ${cellshard_nccl_hints} PATH_SUFFIXES lib REQUIRED)
    add_library(cellshard_runtime STATIC
        src/artifact/atom_store/gpu_atom_link_v1.cu
        src/runtime/mask_groups.cu
        src/runtime/residency/device.cu
        src/runtime/v2/cuda_pinned_staging_allocator.cu
        src/runtime/v2/device_transport.cu
        src/runtime/v2/host_staged_transport.cu
        src/runtime/v2/nccl_collective_provider.cu
        src/runtime/v2/worker_cuda_graph.cu
    )
    add_library(CellShard::runtime ALIAS cellshard_runtime)
    set_target_properties(cellshard_runtime PROPERTIES EXPORT_NAME runtime)
    target_include_directories(cellshard_runtime
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CELLSHARD_NCCL_INCLUDE_DIR}
    )
    target_link_libraries(cellshard_runtime PUBLIC
        cellshard_inspect
        cellshard_jbc_runtime_host
        CUDA::cudart
        CUDA::cusparse
        ${CELLSHARD_NCCL_LIBRARY}
    )
    target_compile_features(cellshard_runtime PUBLIC cxx_std_20)
    set_target_properties(cellshard_runtime PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
        CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
        CUDA_STANDARD_REQUIRED YES
    )
    cellshard_enable_perf(cellshard_runtime)
    cellshard_assert_no_torch_dependency(cellshard_runtime)
    list(APPEND CELLSHARD_EXPORT_TARGETS cellshard_runtime)
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_runtime)
    list(APPEND CELLSHARD_PACKAGE_COMPONENTS runtime)
endif()

if(CELLSHARD_BUILD_INGEST)
    if(NOT TARGET CellShard::runtime)
        message(FATAL_ERROR "CELLSHARD_BUILD_INGEST requires the CellShard CUDA runtime target")
    endif()
    add_library(cellshard_ingest STATIC
        src/ingest/mtx_series.cu
    )
    add_library(CellShard::ingest ALIAS cellshard_ingest)
    set_target_properties(cellshard_ingest PROPERTIES EXPORT_NAME ingest)
    target_include_directories(cellshard_ingest
        PUBLIC
            ${HDF5_INCLUDE_DIRS}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(cellshard_ingest PUBLIC
        cellshard_runtime
        cellshard_anndata_ingest
        ${HDF5_LIBRARIES}
    )
    set_target_properties(cellshard_ingest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
        CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
        CUDA_STANDARD_REQUIRED YES
    )
    cellshard_enable_perf(cellshard_ingest)
    cellshard_assert_no_torch_dependency(cellshard_ingest)
    list(APPEND CELLSHARD_EXPORT_TARGETS cellshard_ingest)
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_ingest)
    list(APPEND CELLSHARD_PACKAGE_COMPONENTS ingest)
endif()

if(CELLSHARD_BUILD_EXPORT)
    add_library(cellshard_export STATIC
        src/io/cshard/cshard.cc
        export/summary/load_summary.cc
        export/materialize/csr_export.cc
        export/snapshot/global_metadata_snapshot.cc
    )
    add_library(CellShard::export ALIAS cellshard_export)
    set_target_properties(cellshard_export PROPERTIES EXPORT_NAME export)
    target_include_directories(cellshard_export
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/export
            ${HDF5_INCLUDE_DIRS}
    )
    target_link_libraries(cellshard_export
        PUBLIC
            cellshard_inspect
            ${HDF5_LIBRARIES}
    )
    set_target_properties(cellshard_export PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    cellshard_assert_no_torch_dependency(cellshard_export)
    list(APPEND CELLSHARD_EXPORT_TARGETS cellshard_export)
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_export)
    list(APPEND CELLSHARD_PACKAGE_COMPONENTS export)
endif()

if(CELLSHARD_ENABLE_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module Development.Embed)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE CELLSHARD_PYBIND11_CMAKE_DIR
            RESULT_VARIABLE CELLSHARD_PYBIND11_CMAKE_DIR_STATUS
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(CELLSHARD_PYBIND11_CMAKE_DIR_STATUS EQUAL 0 AND NOT "${CELLSHARD_PYBIND11_CMAKE_DIR}" STREQUAL "")
            list(PREPEND CMAKE_PREFIX_PATH "${CELLSHARD_PYBIND11_CMAKE_DIR}")
            find_package(pybind11 CONFIG QUIET)
        endif()
    endif()
    if(NOT pybind11_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.6
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    if(NOT CELLSHARD_BUILD_EXPORT)
        message(FATAL_ERROR "CELLSHARD_ENABLE_PYTHON requires CELLSHARD_BUILD_EXPORT=ON")
    endif()

    add_library(cellshard_h5ad_python STATIC
        export/h5ad_writer.cc
    )
    add_library(CellShard::h5ad_python ALIAS cellshard_h5ad_python)
    set_target_properties(cellshard_h5ad_python PROPERTIES EXPORT_NAME h5ad_python)
    target_include_directories(cellshard_h5ad_python
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/export
            ${Python3_INCLUDE_DIRS}
    )
    target_link_libraries(cellshard_h5ad_python
        PUBLIC
            cellshard_export
        PRIVATE
            pybind11::embed
            Python3::Python
    )
    set_target_properties(cellshard_h5ad_python PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    cellshard_assert_no_torch_dependency(cellshard_h5ad_python)
    list(APPEND CELLSHARD_EXPORT_TARGETS cellshard_h5ad_python)
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_h5ad_python)
    list(APPEND CELLSHARD_PACKAGE_COMPONENTS h5ad_python)

    pybind11_add_module(_cellshard
        python/module.cc
        python/bind_types.cc
        python/bind_handles.cc
    )
    target_include_directories(_cellshard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
    )
    target_link_libraries(_cellshard PRIVATE
        cellshard_export
        cellshard_h5ad_python
    )
    set_target_properties(_cellshard PROPERTIES
        OUTPUT_NAME _cellshard
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    cellshard_assert_no_torch_dependency(_cellshard)
endif()

if(CELLSHARD_BUILD_SERVE)
    add_library(cellshard_client STATIC src/serve/catalog.cc src/serve/client.cc)
    add_library(CellShard::client ALIAS cellshard_client)
    set_target_properties(cellshard_client PROPERTIES EXPORT_NAME client)
    target_link_libraries(cellshard_client PUBLIC cellshard_headers)
    if(CELLSHARD_BUILD_RDS_SERVE)
        target_sources(cellshard_client PRIVATE src/serve/rds_client.cc)
    endif()
    if(CELLSHARD_BUILD_PRELOADED_SERVE)
        target_sources(cellshard_client PRIVATE src/serve/preloaded_client.cc)
        target_link_libraries(cellshard_client PUBLIC Cellerator::headers)
    endif()
    list(APPEND CELLSHARD_INSTALL_TARGETS cellshard_client)
    list(APPEND CELLSHARD_PACKAGE_COMPONENTS client)
endif()

if(CELLSHARD_BUILD_APPS AND CELLSHARD_BUILD_EXPORT)
    set(cellshard_app_sources src/apps/cellshard_main.cc)
    if(CELLSHARD_BUILD_INGEST)
        list(APPEND cellshard_app_sources src/apps/cellshard_ingest_mtx_series.cu)
    endif()
    add_executable(cellshard
        ${cellshard_app_sources}
    )
    target_include_directories(cellshard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
    )
    target_link_libraries(cellshard PRIVATE
        cellshard_export
    )
    if(CELLSHARD_BUILD_SERVE)
        add_library(cellshard_serve STATIC
            src/serve/extent_store.cc
            src/serve/service_main.cc
            src/serve/socket_server.cc
        )
        target_include_directories(cellshard_serve PRIVATE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(cellshard_serve PRIVATE cellshard_inspect cellshard_client)
        target_link_libraries(cellshard PRIVATE cellshard_serve)
        target_compile_definitions(cellshard PRIVATE CELLSHARD_BUILD_SERVE_APP=1)
    endif()
    if(CELLSHARD_BUILD_PRELOADED_SERVE)
        add_library(cellshard_preloaded_serve STATIC src/serve/preloaded_server.cc)
        target_include_directories(cellshard_preloaded_serve PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(cellshard_preloaded_serve PRIVATE
            cellshard_serve Cellerator::io Cellerator::headers)
        target_link_libraries(cellshard PRIVATE cellshard_preloaded_serve)
        target_compile_definitions(cellshard PRIVATE CELLSHARD_BUILD_PRELOADED_SERVE_APP=1)
    endif()
    if(CELLSHARD_BUILD_RDS_SERVE)
        find_package(Threads REQUIRED)
        add_library(cellshard_rds_serve STATIC
            src/serve/rds_engine.cc
            src/serve/rds_main.cc
            src/serve/rds_rpc.cc
            src/serve/rds_tiles.cc
        )
        target_link_libraries(cellshard_rds_serve PRIVATE cellshard_serve cellshard_client Threads::Threads)
        if(CELLSHARD_CELLERATOR_BUILD_DIR)
            include("${CELLSHARD_CELLERATOR_BUILD_DIR}/CelleratorRdsHost.cmake" OPTIONAL)
            if(NOT Cellerator_RDS_HOST_FORMAT STREQUAL "1"
               OR NOT Cellerator_RDS_HOST_SOURCE_DIR STREQUAL CELLSHARD_CELLERATOR_SOURCE_DIR
               OR NOT Cellerator_RDS_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER
               OR NOT Cellerator_RDS_HOST_VERSION STREQUAL CMAKE_CXX_COMPILER_VERSION
               OR NOT Cellerator_RDS_HOST_CONFIG STREQUAL CMAKE_BUILD_TYPE
               OR NOT Cellerator_RDS_HOST_FLAGS STREQUAL CMAKE_CXX_FLAGS
               OR NOT "${Cellerator_RDS_HOST_CONFIG_FLAGS}" STREQUAL "${CMAKE_CXX_FLAGS_${_cellshard_config}}"
               OR NOT EXISTS "${Cellerator_RDS_HOST_BMI}"
               OR NOT EXISTS "${Cellerator_RDS_HOST_LIBRARY}")
                message(FATAL_ERROR
                    "Build a compatible Cellerator I/O archive with CELLERATOR_ENABLE_IO=ON and CELLERATOR_IO_ENABLE_RDS=ON first.")
            endif()
            find_package(ZLIB REQUIRED)
            set_source_files_properties(src/serve/rds_engine.cc PROPERTIES
                CXX_SCAN_FOR_MODULES OFF
                OBJECT_DEPENDS "${Cellerator_RDS_HOST_BMI}"
                COMPILE_OPTIONS "-fmodule-file=cellerator.io.rds=${Cellerator_RDS_HOST_BMI}")
            target_link_libraries(cellshard_rds_serve PRIVATE "${Cellerator_RDS_HOST_LIBRARY}"
                ${Cellerator_RDS_HOST_DEPENDENCIES} ZLIB::ZLIB)
        else()
            find_package(Cellerator CONFIG REQUIRED COMPONENTS io)
            if(NOT Cellerator_IO_HAS_RDS)
                message(FATAL_ERROR "RDS serving requires Cellerator I/O built with CELLERATOR_IO_ENABLE_RDS=ON.")
            endif()
            target_link_libraries(cellshard_rds_serve PRIVATE Cellerator::io)
        endif()
        target_link_libraries(cellshard PRIVATE cellshard_rds_serve)
        target_compile_definitions(cellshard PRIVATE CELLSHARD_BUILD_RDS_SERVE_APP=1)
    endif()
    if(CELLSHARD_CELLERATOR_BUILD_DIR)
        # The separate producer already built these interfaces. Let Clang
        # load those BMIs directly from the CLI translation unit.
        set_source_files_properties(src/apps/cellshard_main.cc PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
            OBJECT_DEPENDS "${Cellerator_HOST_MODULE_PRIMARY};${Cellerator_HOST_MODULE_TENSOR}")
        target_compile_options(cellshard PRIVATE
            "-fmodule-file=cellerator=${Cellerator_HOST_MODULE_PRIMARY}"
            "-fmodule-file=cellerator:tensor=${Cellerator_HOST_MODULE_TENSOR}")
        target_compile_definitions(cellshard PRIVATE CELLSHARD_IMPORT_CELLERATOR=1)
        target_link_libraries(cellshard PRIVATE ${Cellerator_HOST_MODULE_LIBRARIES})
    endif()
    if(CELLSHARD_BUILD_INGEST)
        target_link_libraries(cellshard PRIVATE cellshard_ingest)
        target_compile_definitions(cellshard PRIVATE CELLSHARD_BUILD_INGEST_APP=1)
    else()
        target_compile_definitions(cellshard PRIVATE CELLSHARD_BUILD_INGEST_APP=0)
    endif()
    set_target_properties(cellshard PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    if(CELLSHARD_BUILD_INGEST)
        set_target_properties(cellshard PROPERTIES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
    endif()
    cellshard_assert_no_torch_dependency(cellshard)
endif()

if(CELLSHARD_BUILD_TESTS)
    if(TARGET cellshard_preloaded_serve)
        add_executable(cellShardServePreloadedTest tests/serve_preloaded_test.cc)
        target_link_libraries(cellShardServePreloadedTest PRIVATE
            cellshard_client Cellerator::io anndatapp::anndatapp)
        add_dependencies(cellShardServePreloadedTest cellshard)
        add_test(NAME cellShardServePreloaded
            COMMAND cellShardServePreloadedTest "$<TARGET_FILE:cellshard>")
        set_tests_properties(cellShardServePreloaded PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
    endif()
    if(TARGET cellshard_serve)
        add_executable(cellShardServeExtentStoreTest tests/serve_extent_store_test.cc)
        target_include_directories(cellShardServeExtentStoreTest PRIVATE src/serve)
        target_link_libraries(cellShardServeExtentStoreTest PRIVATE cellshard_serve CellShard::headers)
        add_test(NAME cellShardServeExtentStore COMMAND cellShardServeExtentStoreTest)

        add_executable(cellShardServeIntegrationTest
            tests/serve_archive_fixture.cc tests/serve_integration_test.cc)
        target_include_directories(cellShardServeIntegrationTest PRIVATE src ${HDF5_INCLUDE_DIRS})
        target_link_libraries(cellShardServeIntegrationTest PRIVATE cellshard_export cellshard_client)
        add_dependencies(cellShardServeIntegrationTest cellshard)
        if(TARGET Cellerator::execution_streaming)
            target_link_libraries(cellShardServeIntegrationTest PRIVATE Cellerator::execution_streaming)
            target_compile_definitions(cellShardServeIntegrationTest PRIVATE CELLSHARD_TEST_FETCH_QUEUE=1)
        elseif(CELLSHARD_CELLERATOR_BUILD_DIR AND EXISTS
                "${CELLSHARD_CELLERATOR_BUILD_DIR}/src/execution/streaming/libcellerator_execution_streaming.a")
            target_link_libraries(cellShardServeIntegrationTest PRIVATE
                "${CELLSHARD_CELLERATOR_BUILD_DIR}/src/execution/streaming/libcellerator_execution_streaming.a")
            target_compile_definitions(cellShardServeIntegrationTest PRIVATE CELLSHARD_TEST_FETCH_QUEUE=1)
        endif()
        add_test(NAME cellShardServeIntegration
            COMMAND cellShardServeIntegrationTest "$<TARGET_FILE:cellshard>")

        add_executable(cellShardServeReplay bench/serve_replay.cc)
        target_include_directories(cellShardServeReplay PRIVATE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(cellShardServeReplay PRIVATE cellshard_serve cellshard_inspect cellshard_client)
        add_dependencies(cellShardServeReplay cellshard)
    endif()
    if(TARGET cellshard_rds_serve)
        add_executable(cellShardServeRdsTest tests/serve_rds_test.cc)
        target_link_libraries(cellShardServeRdsTest PRIVATE cellshard_client)
        add_dependencies(cellShardServeRdsTest cellshard)
        add_executable(cellShardServeRdsTilesTest tests/serve_rds_tiles_test.cc)
        target_include_directories(cellShardServeRdsTilesTest PRIVATE src/serve)
        target_link_libraries(cellShardServeRdsTilesTest PRIVATE cellshard_rds_serve cellshard_client)
        add_test(NAME cellShardServeRdsTiles COMMAND cellShardServeRdsTilesTest)

        add_executable(cellShardServeRdsReplay bench/serve_rds_replay.cc)
        target_link_libraries(cellShardServeRdsReplay PRIVATE cellshard_client)
        add_dependencies(cellShardServeRdsReplay cellshard)
        if(CELLSHARD_CELLERATOR_BUILD_DIR)
            set_source_files_properties(bench/serve_rds_replay.cc PROPERTIES
                CXX_SCAN_FOR_MODULES OFF
                OBJECT_DEPENDS "${Cellerator_RDS_HOST_BMI}"
                COMPILE_OPTIONS "-fmodule-file=cellerator.io.rds=${Cellerator_RDS_HOST_BMI}")
            target_link_libraries(cellShardServeRdsReplay PRIVATE "${Cellerator_RDS_HOST_LIBRARY}"
                ${Cellerator_RDS_HOST_DEPENDENCIES} ZLIB::ZLIB)
        else()
            target_link_libraries(cellShardServeRdsReplay PRIVATE Cellerator::io)
        endif()
        find_program(cellshard_rscript NAMES Rscript)
        if(cellshard_rscript)
            execute_process(COMMAND "${cellshard_rscript}" --vanilla -e
                "quit(status=if(requireNamespace('Matrix', quietly=TRUE)) 0 else 1)"
                RESULT_VARIABLE cellshard_rds_fixture_available OUTPUT_QUIET ERROR_QUIET)
            if(cellshard_rds_fixture_available EQUAL 0)
                set(cellshard_rds_fixture "${CMAKE_CURRENT_BINARY_DIR}/serve-rds-fixture.rds")
                add_test(NAME cellShardServeRdsFixture COMMAND "${cellshard_rscript}" --vanilla
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_serve_rds_fixture.R"
                    "${cellshard_rds_fixture}")
                set_tests_properties(cellShardServeRdsFixture PROPERTIES FIXTURES_SETUP serve_rds_fixture)
                add_test(NAME cellShardServeRds COMMAND cellShardServeRdsTest
                    "$<TARGET_FILE:cellshard>" "${cellshard_rds_fixture}")
                set_tests_properties(cellShardServeRds PROPERTIES FIXTURES_REQUIRED serve_rds_fixture TIMEOUT 30)
            endif()
        endif()
    endif()

    set(cellshard_anndata_fixture_python_status "not-run")
    add_executable(cellShardAnnDataIngestTest
        tests/anndata_ingest_test.cc
    )
    target_link_libraries(cellShardAnnDataIngestTest PRIVATE CellShard::anndata_ingest)
    set_target_properties(cellShardAnnDataIngestTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
        CXX_EXTENSIONS OFF
    )

    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import anndata, h5py, scipy"
            RESULT_VARIABLE cellshard_anndata_fixture_python_status
            ERROR_VARIABLE cellshard_anndata_fixture_python_error
            OUTPUT_QUIET
        )
    endif()

    if(Python3_Interpreter_FOUND AND cellshard_anndata_fixture_python_status STREQUAL "0")
        set(cellshard_anndata_fixture_dir
            "${CMAKE_CURRENT_BINARY_DIR}/tests/anndata_fixtures")
        set(cellshard_anndata_fixture_stamp
            "${cellshard_anndata_fixture_dir}/.generated")
        set(cellshard_anndata_fixture_files
            "${cellshard_anndata_fixture_dir}/csr_integer.h5ad"
            "${cellshard_anndata_fixture_dir}/csc_float.h5ad"
            "${cellshard_anndata_fixture_dir}/layers_raw.h5ad"
            "${cellshard_anndata_fixture_dir}/empty.h5ad"
            "${cellshard_anndata_fixture_dir}/dtype_branches.h5ad"
            "${cellshard_anndata_fixture_dir}/dense.h5ad"
            "${cellshard_anndata_fixture_dir}/unsupported_encoding.h5ad"
            "${cellshard_anndata_fixture_dir}/legacy_unversioned.h5ad"
            "${cellshard_anndata_fixture_dir}/modern_unversioned.h5ad"
            "${cellshard_anndata_fixture_dir}/unsupported_version.h5ad"
        )
        add_custom_command(
            OUTPUT "${cellshard_anndata_fixture_stamp}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${cellshard_anndata_fixture_dir}"
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/create_anndata_fixtures.py"
                "${cellshard_anndata_fixture_dir}"
            COMMAND ${CMAKE_COMMAND} -E touch "${cellshard_anndata_fixture_stamp}"
            DEPENDS tests/create_anndata_fixtures.py
            BYPRODUCTS ${cellshard_anndata_fixture_files}
            COMMENT "Generating AnnData H5AD test fixtures"
            VERBATIM
        )
        add_custom_target(cellShardAnnDataIngestFixtures
            DEPENDS "${cellshard_anndata_fixture_stamp}")
        add_dependencies(cellShardAnnDataIngestTest cellShardAnnDataIngestFixtures)

        enable_testing()
        add_test(NAME cellShardAnnDataIngest
            COMMAND "$<TARGET_FILE:cellShardAnnDataIngestTest>"
                "${cellshard_anndata_fixture_dir}")
    elseif(Python3_Interpreter_FOUND)
        message(WARNING
            "Building cellShardAnnDataIngestTest without registering its fixture test: "
            "${Python3_EXECUTABLE} cannot import anndata, h5py, and scipy. "
            "Install those packages or set Python3_EXECUTABLE to a prepared interpreter.")
    else()
        message(WARNING
            "Building cellShardAnnDataIngestTest without registering its fixture test: "
            "Python3 Interpreter was not found. Install Python3 with anndata, h5py, and scipy "
            "or set Python3_EXECUTABLE to a prepared interpreter.")
    endif()
endif()

if(CELLSHARD_BUILD_TESTS AND CELLSHARD_BUILD_EXPORT)
    if(CELLSHARD_ENABLE_CUDA)
        set(cellshard_export_runtime_test_source tests/cellshard_export_runtime_test.cu)
    else()
        set(cellshard_export_runtime_test_source tests/cellshard_export_runtime_test.cc)
    endif()
    add_executable(cellShardExportRuntimeTest
        ${cellshard_export_runtime_test_source}
    )
    target_include_directories(cellShardExportRuntimeTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
    )
    target_link_libraries(cellShardExportRuntimeTest PRIVATE
        cellshard_export
        ${HDF5_LIBRARIES}
    )
    set_target_properties(cellShardExportRuntimeTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    if(CELLSHARD_ENABLE_CUDA)
        set_target_properties(cellShardExportRuntimeTest PROPERTIES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
    endif()

    add_executable(cellShardH5adCsh5AxisValidationTest
        tests/h5ad_csh5_axis_validation_test.cc
    )
    target_include_directories(cellShardH5adCsh5AxisValidationTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
        ${HDF5_INCLUDE_DIRS}
    )
    target_link_libraries(cellShardH5adCsh5AxisValidationTest PRIVATE
        cellshard_export
        ${HDF5_LIBRARIES}
    )
    set_target_properties(cellShardH5adCsh5AxisValidationTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardAccessAdapterTest
        tests/access_adapter_test.cc
    )
    target_include_directories(cellShardAccessAdapterTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(cellShardAccessAdapterTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardAccessAdapterTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    # CS-FOUND descriptor contracts are header-only; keep their focused tests
    # available in both CPU-only and CUDA-enabled configurations.
    add_executable(cellShardFoundationIdentityTest
        tests/foundation_identity_test.cc
    )
    target_link_libraries(cellShardFoundationIdentityTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardFoundationIdentityTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardFoundationDomainTest
        tests/foundation_domain_test.cc
    )
    target_link_libraries(cellShardFoundationDomainTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardFoundationDomainTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardFoundationArtifactTest
        tests/foundation_artifact_test.cc
    )
    target_link_libraries(cellShardFoundationArtifactTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardFoundationArtifactTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardPayloadSourceTest
        tests/payload_source_test.cc
    )
    target_link_libraries(cellShardPayloadSourceTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardPayloadSourceTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardFoundationSnapshotTest
        tests/foundation_snapshot_test.cc
    )
    target_link_libraries(cellShardFoundationSnapshotTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardFoundationSnapshotTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardImageEnvelopeTest
        tests/image_envelope_test.cc
        src/io/pack/image_envelope.cc
    )
    target_link_libraries(cellShardImageEnvelopeTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardImageEnvelopeTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardHostResidencyTest
        tests/host_residency_test.cc
        src/runtime/source/local_file_source.cc
        src/runtime/residency/host.cc
    )
    target_link_libraries(cellShardHostResidencyTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardHostResidencyTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    add_executable(cellShardFoundationLegacyAdapterTest
        tests/foundation_legacy_adapter_test.cc
        src/io/pack/execution_payload.cu
    )

    add_executable(cellShardOpaqueImagePipelineTest
        tests/opaque_image_pipeline_test.cc
        src/io/pack/image_envelope.cc
        src/runtime/source/local_file_source.cc
        src/runtime/residency/host.cc
    )
    target_link_libraries(cellShardOpaqueImagePipelineTest PRIVATE CellShard::headers)
    set_target_properties(cellShardOpaqueImagePipelineTest PROPERTIES CXX_STANDARD ${CMAKE_CXX_STANDARD} CXX_STANDARD_REQUIRED YES)
    target_include_directories(cellShardFoundationLegacyAdapterTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(cellShardFoundationLegacyAdapterTest PRIVATE
        CellShard::headers
    )
    set_target_properties(cellShardFoundationLegacyAdapterTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    # CS-FOUND-02: protect CSPACK01 and native CPEXEC01 behavior even when the
    # CUDA staging path is not part of the build.
    add_executable(cellShardExecutionPayloadCpuTest
        tests/execution_payload_cpu_test.cc
        src/io/pack/execution_payload.cu
    )
    target_include_directories(cellShardExecutionPayloadCpuTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(cellShardExecutionPayloadCpuTest PRIVATE
        CELLSHARD_ENABLE_CUDA=0
    )
    set_target_properties(cellShardExecutionPayloadCpuTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )

    if(CELLSHARD_ENABLE_CUDA)
        add_executable(cellShardOpaqueImagePipelineCudaTest
            tests/opaque_image_pipeline_cuda_test.cu
            src/runtime/residency/device.cu
        )
        target_link_libraries(cellShardOpaqueImagePipelineCudaTest PRIVATE CellShard::headers CUDA::cudart)
        set_target_properties(cellShardOpaqueImagePipelineCudaTest PROPERTIES CUDA_STANDARD ${CMAKE_CUDA_STANDARD} CUDA_STANDARD_REQUIRED YES)

        add_executable(cellShardDeviceResidencyTest
            tests/device_residency_test.cu
            src/runtime/residency/device.cu
        )
        target_link_libraries(cellShardDeviceResidencyTest PRIVATE
            CellShard::headers
            CUDA::cudart
        )
        set_target_properties(cellShardDeviceResidencyTest PROPERTIES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )

        # CP-BP-13: envelope identity/checksum/fetch and contiguous async upload.
        add_executable(cellShardExecutionPayloadTest
            tests/execution_payload_test.cu
        )
        target_include_directories(cellShardExecutionPayloadTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(cellShardExecutionPayloadTest PRIVATE
            CellShard::inspect
        )
        set_target_properties(cellShardExecutionPayloadTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardExecutionPayloadTest)

        add_executable(cellShardMaskGroupsRuntimeTest
            tests/mask_groups_runtime_test.cu
        )
        target_include_directories(cellShardMaskGroupsRuntimeTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(cellShardMaskGroupsRuntimeTest PRIVATE
            CellShard::runtime
        )
        set_target_properties(cellShardMaskGroupsRuntimeTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardMaskGroupsRuntimeTest)

        add_executable(cellShardDistributedBindingCompileTest
            tests/distributed_binding_compile_test.cu
        )
        target_link_libraries(cellShardDistributedBindingCompileTest PRIVATE
            CellShard::runtime
        )
        set_target_properties(cellShardDistributedBindingCompileTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )

        add_executable(cellShardDenseRuntimeTest
            tests/dense_runtime_test.cu
        )
        target_include_directories(cellShardDenseRuntimeTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(cellShardDenseRuntimeTest PRIVATE
            CellShard::runtime
            ${HDF5_LIBRARIES}
        )
        set_target_properties(cellShardDenseRuntimeTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardDenseRuntimeTest)

        add_executable(cellShardOptimizedSlicedExecutionTest
            tests/optimized_sliced_execution_test.cu
        )
        target_include_directories(cellShardOptimizedSlicedExecutionTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(cellShardOptimizedSlicedExecutionTest PRIVATE
            CellShard::runtime
        )
        set_target_properties(cellShardOptimizedSlicedExecutionTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardOptimizedSlicedExecutionTest)

        add_executable(cellShardCudaLibraryComparisonBench
            tests/cuda_library_comparison_bench.cu
        )
        target_include_directories(cellShardCudaLibraryComparisonBench PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(cellShardCudaLibraryComparisonBench PRIVATE
            CellShard::runtime
            cellshard_export
            CUDA::cusparse
        )
        set_target_properties(cellShardCudaLibraryComparisonBench PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardCudaLibraryComparisonBench)
    endif()

    add_executable(cellShardCshardTest
        tests/cshard_v1_test.cc
    )
    target_include_directories(cellShardCshardTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/export
    )
    target_link_libraries(cellShardCshardTest PRIVATE
        cellshard_export
        ${HDF5_LIBRARIES}
    )
    set_target_properties(cellShardCshardTest PROPERTIES
        CXX_STANDARD ${CMAKE_CXX_STANDARD}
        CXX_STANDARD_REQUIRED YES
    )
    enable_testing()
    add_test(NAME cellShardCshard COMMAND cellShardCshardTest)
    if(TARGET cellshard)
        add_test(NAME cellShardCshardCli
            COMMAND "${CMAKE_COMMAND}"
                "-Dcli=$<TARGET_FILE:cellshard>"
                "-Dfixture_writer=$<TARGET_FILE:cellShardCshardTest>"
                "-Dfixture=${CMAKE_CURRENT_BINARY_DIR}/cshard-cli-smoke.cshard"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cshard_cli_smoke.cmake")
    endif()

    if(CELLSHARD_BUILD_INGEST)
        add_library(cellShardDatasetIngestCompileTest OBJECT
            tests/dataset_ingest_compile_test.cu
        )
        target_link_libraries(cellShardDatasetIngestCompileTest PRIVATE CellShard::ingest)
        target_include_directories(cellShardDatasetIngestCompileTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${HDF5_INCLUDE_DIRS}
        )
        set_target_properties(cellShardDatasetIngestCompileTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardDatasetIngestCompileTest)

        add_executable(cellShardHdf5SourceIngestTest
            tests/hdf5_source_ingest_test.cu
        )
        target_link_libraries(cellShardHdf5SourceIngestTest PRIVATE
            CellShard::ingest
            ${HDF5_LIBRARIES}
        )
        target_include_directories(cellShardHdf5SourceIngestTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${HDF5_INCLUDE_DIRS}
        )
        set_target_properties(cellShardHdf5SourceIngestTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardHdf5SourceIngestTest)
        if(TARGET cellShardAnnDataIngestFixtures)
            add_dependencies(cellShardHdf5SourceIngestTest cellShardAnnDataIngestFixtures)
            add_test(NAME cellShardHdf5SourceIngest
                COMMAND "$<TARGET_FILE:cellShardHdf5SourceIngestTest>"
                    "${cellshard_anndata_fixture_dir}")
        endif()

        add_executable(cellShardMtxSeriesIngestTest
            tests/mtx_series_ingest_test.cu
        )
        target_link_libraries(cellShardMtxSeriesIngestTest PRIVATE
            CellShard::ingest
            ${HDF5_LIBRARIES}
        )
        target_include_directories(cellShardMtxSeriesIngestTest PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${HDF5_INCLUDE_DIRS}
        )
        set_target_properties(cellShardMtxSeriesIngestTest PROPERTIES
            CXX_STANDARD ${CMAKE_CXX_STANDARD}
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
            CUDA_STANDARD_REQUIRED YES
        )
        cellshard_enable_perf(cellShardMtxSeriesIngestTest)
    endif()

    # Every source-linked JBC test is independently executable. The aggregate
    # target makes the complete compiler surface visible to ordinary builds,
    # sanitizers, embedded consumers, and package validation.
    file(GLOB_RECURSE CELLSHARD_JBC_TEST_SOURCES CONFIGURE_DEPENDS
        tests/jbc/*.cc
        tests/jbc/*.cu
    )
    add_custom_target(cellShardJbcTests)
    foreach(cellshard_jbc_test_source IN LISTS CELLSHARD_JBC_TEST_SOURCES)
        get_filename_component(cellshard_jbc_test_extension
            "${cellshard_jbc_test_source}" EXT)
        if(cellshard_jbc_test_extension STREQUAL ".cu"
           AND NOT CELLSHARD_ENABLE_CUDA)
            continue()
        endif()
        file(RELATIVE_PATH cellshard_jbc_test_relative
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/jbc"
            "${cellshard_jbc_test_source}")
        string(REPLACE "/" "_" cellshard_jbc_test_name
            "${cellshard_jbc_test_relative}")
        string(REGEX REPLACE "\\.(cc|cu)$" "" cellshard_jbc_test_name
            "${cellshard_jbc_test_name}")
        set(cellshard_jbc_test_target
            "cellShardJbc_${cellshard_jbc_test_name}")
        add_executable(${cellshard_jbc_test_target}
            "${cellshard_jbc_test_source}")
        target_link_libraries(${cellshard_jbc_test_target} PRIVATE
            CellShard::jbc_runtime_host)
        target_include_directories(${cellshard_jbc_test_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include/CellShard
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_compile_features(${cellshard_jbc_test_target} PRIVATE cxx_std_20)
        if(cellshard_jbc_test_relative STREQUAL
           "validation/embedded_consumer/main.cc")
            # This target deliberately imports the complete legacy umbrella,
            # including pinned Cellerator compatibility headers outside the
            # JBC ownership boundary. Keep their historical signed-mask
            # warnings visible without making them integration failures.
            target_compile_options(${cellshard_jbc_test_target} PRIVATE
                $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wno-error=sign-conversion>)
        endif()
        if(cellshard_jbc_test_extension STREQUAL ".cu")
            target_link_libraries(${cellshard_jbc_test_target} PRIVATE
                CellShard::runtime CUDA::cudart)
            set_target_properties(${cellshard_jbc_test_target} PROPERTIES
                CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
                CUDA_STANDARD_REQUIRED YES)
        endif()
        add_dependencies(cellShardJbcTests ${cellshard_jbc_test_target})
    endforeach()

    file(GLOB_RECURSE CELLSHARD_JBC_BENCH_SOURCES CONFIGURE_DEPENDS
        bench/jbc/*.cc
        bench/jbc/*.cu
    )
    add_custom_target(cellShardJbcBenchmarks)
    foreach(cellshard_jbc_bench_source IN LISTS CELLSHARD_JBC_BENCH_SOURCES)
        get_filename_component(cellshard_jbc_bench_extension
            "${cellshard_jbc_bench_source}" EXT)
        if(cellshard_jbc_bench_extension STREQUAL ".cu"
           AND NOT CELLSHARD_ENABLE_CUDA)
            continue()
        endif()
        file(RELATIVE_PATH cellshard_jbc_bench_relative
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/jbc"
            "${cellshard_jbc_bench_source}")
        string(REPLACE "/" "_" cellshard_jbc_bench_name
            "${cellshard_jbc_bench_relative}")
        string(REGEX REPLACE "\\.(cc|cu)$" "" cellshard_jbc_bench_name
            "${cellshard_jbc_bench_name}")
        set(cellshard_jbc_bench_target
            "cellShardJbcBench_${cellshard_jbc_bench_name}")
        add_executable(${cellshard_jbc_bench_target}
            "${cellshard_jbc_bench_source}")
        target_link_libraries(${cellshard_jbc_bench_target} PRIVATE
            CellShard::jbc_runtime_host)
        target_include_directories(${cellshard_jbc_bench_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include/CellShard
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_compile_features(${cellshard_jbc_bench_target} PRIVATE cxx_std_20)
        if(cellshard_jbc_bench_extension STREQUAL ".cu")
            find_library(CELLSHARD_NUMA_LIBRARY NAMES numa REQUIRED)
            target_link_libraries(${cellshard_jbc_bench_target} PRIVATE
                CellShard::runtime CUDA::cudart ${CELLSHARD_NUMA_LIBRARY})
            set_target_properties(${cellshard_jbc_bench_target} PROPERTIES
                CUDA_STANDARD ${CMAKE_CUDA_STANDARD}
                CUDA_STANDARD_REQUIRED YES)
        endif()
        add_dependencies(cellShardJbcBenchmarks ${cellshard_jbc_bench_target})
    endforeach()
endif()

if(CELLSHARD_BUILD_TESTS)
    set(cellshard_package_test_root ${CMAKE_CURRENT_BINARY_DIR}/tests/package_consumer)
    set(cellshard_package_test_stage ${cellshard_package_test_root}/install)
    set(cellshard_package_test_build ${cellshard_package_test_root}/build)
    set(cellshard_package_test_dependencies
        cellshard_headers
        ${CELLSHARD_INSTALL_TARGETS}
    )
    if(TARGET _cellshard)
        list(APPEND cellshard_package_test_dependencies _cellshard)
    endif()
    if(TARGET cellshard)
        list(APPEND cellshard_package_test_dependencies cellshard)
    endif()
    if(CELLSHARD_ENABLE_CUDA)
        set(cellshard_package_test_expect_runtime ON)
    else()
        set(cellshard_package_test_expect_runtime OFF)
    endif()
    if(CELLSHARD_BUILD_INGEST)
        set(cellshard_package_test_expect_ingest ON)
    else()
        set(cellshard_package_test_expect_ingest OFF)
    endif()
    set(cellshard_package_test_cuda_config_args)
    if(CELLSHARD_ENABLE_CUDA)
        list(APPEND cellshard_package_test_cuda_config_args
            -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
            -DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}
            -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}
        )
    endif()
    set(cellshard_package_test_dependency_args)
    if(CELLSHARD_BUILD_PRELOADED_SERVE)
        list(APPEND cellshard_package_test_dependency_args -DCellerator_DIR=${Cellerator_DIR})
    endif()

    add_custom_target(cellShardInspectPackageTest
        DEPENDS
            ${cellshard_package_test_dependencies}
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${cellshard_package_test_root}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${cellshard_package_test_root}
        COMMAND ${CMAKE_COMMAND} --install ${CMAKE_BINARY_DIR} --prefix ${cellshard_package_test_stage}
        COMMAND ${CMAKE_COMMAND}
            -S ${CMAKE_CURRENT_SOURCE_DIR}/tests/package_consumer
            -B ${cellshard_package_test_build}
            -G ${CMAKE_GENERATOR}
            -DCMAKE_PREFIX_PATH=${cellshard_package_test_stage}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=${CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS}
            -DCMAKE_CXX_SCAN_FOR_MODULES=ON
            -DCMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD}
            -DCMAKE_CXX_STANDARD_REQUIRED=ON
            -DCMAKE_CXX_EXTENSIONS=OFF
            -DCMAKE_CUDA_STANDARD=${CMAKE_CUDA_STANDARD}
            -DCMAKE_CUDA_STANDARD_REQUIRED=ON
            -DCMAKE_CUDA_EXTENSIONS=OFF
            -Danndatapp_DIR=${anndatapp_DIR}
            -DCELLSHARD_EXPECT_RUNTIME=${cellshard_package_test_expect_runtime}
            -DCELLSHARD_EXPECT_INGEST=${cellshard_package_test_expect_ingest}
            ${cellshard_package_test_cuda_config_args}
            ${cellshard_package_test_dependency_args}
        COMMAND ${CMAKE_COMMAND} --build ${cellshard_package_test_build} -j 1
        USES_TERMINAL
    )
endif()

install(TARGETS ${CELLSHARD_INSTALL_TARGETS}
    EXPORT CellShardTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(TARGETS cellshard_headers
    EXPORT CellShardTargets
)

if(TARGET _cellshard)
    install(TARGETS _cellshard
        LIBRARY DESTINATION cellshard
        RUNTIME DESTINATION cellshard
    )
    install(FILES
        python/cellshard/__init__.py
        DESTINATION cellshard
    )
endif()

if(TARGET cellshard)
    install(TARGETS cellshard
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING
        PATTERN "CellShard/ingest" EXCLUDE
        PATTERN "CellShard/serve" EXCLUDE
        PATTERN "*.hh"
        PATTERN "*.cuh"
)

if(TARGET cellshard_client)
    install(FILES include/CellShard/serve/client.hh include/CellShard/serve/catalog.hh
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/CellShard/serve)
    if(CELLSHARD_BUILD_RDS_SERVE)
        install(FILES include/CellShard/serve/rds_client.hh
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/CellShard/serve)
    endif()
    if(CELLSHARD_BUILD_PRELOADED_SERVE)
        install(FILES include/CellShard/serve/preloaded_client.hh
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/CellShard/serve)
    endif()
    install(FILES "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/execution/streaming/source.hh"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/execution/streaming)
    install(FILES "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/common/scalar_type.hh"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/common)
    install(FILES "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/memory/status.hh"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/memory)
endif()

install(FILES include/CellShard/ingest/anndata.hh
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/CellShard/ingest
)

if(CELLSHARD_BUILD_INGEST)
    install(DIRECTORY include/CellShard/ingest
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/CellShard
        FILES_MATCHING
            PATTERN "*.hh"
            PATTERN "*.cuh"
            PATTERN "anndata.hh" EXCLUDE
    )

    install(DIRECTORY src/
        DESTINATION src
        FILES_MATCHING
            PATTERN "*.hh"
            PATTERN "*.cuh"
    )
endif()

install(DIRECTORY "${cellshard_compat_include}/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/tensor/base/"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/tensor/base
    FILES_MATCHING
        PATTERN "*.hh"
        PATTERN "*.cuh"
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/interop/formats/affine_blocked_ell.hh"
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/interop/formats/affine_blocked_ell_view.hh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/interop/formats
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/tensor/quantized/blocked_ell.hh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/tensor/quantized
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/common/compiler_annotations.hh"
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/common/index_types.hh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/common
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/memory/cuda/host_registration.hh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/memory/cuda
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/common/real/format_codes.hh"
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/common/real/fp16.cuh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/common/real
)
install(FILES
    "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/interop/cellshard/access.cuh"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/interop/cellshard
)
if(EXISTS "${CELLSHARD_CELLERATOR_INCLUDE_ROOT}/Cellerator/layout/conversion/compressed.cuh")
    install(DIRECTORY "${CELLSHARD_CELLERATOR_SOURCE_DIR}/include/Cellerator/layout/conversion"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/layout
        FILES_MATCHING
            PATTERN "*.cuh"
    )
endif()

install(EXPORT CellShardTargets
    FILE CellShardTargets.cmake
    NAMESPACE CellShard::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CellShard
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/CellShardConfigVersion.cmake
    VERSION ${CELLSHARD_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CellShardConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/CellShardConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CellShard
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/CellShardConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/CellShardConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CellShard
)
