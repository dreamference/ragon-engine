cmake_minimum_required(VERSION 3.28)
project(ragon_engine LANGUAGES CXX VERSION 0.1.0)

# The compute backend (specs/DREAMFERENCE_RAGON_ENGINE_BACKEND.md): one kernel interface (src/backend/backend.hpp,
# core/kernels.cuh), one implementation per build. cuda is today's engine, unchanged; hip (the Windows node, BACKEND
# §7) compiles the same .cu files as HIP and builds the kernels ported so far with their tests only; metal (the Mac
# node, BACKEND §8) builds its own targets on the same interface.
set(RAGON_BACKEND cuda CACHE STRING "Compute backend: cuda, hip or metal")
set_property(CACHE RAGON_BACKEND PROPERTY STRINGS cuda hip metal)
# Deferred to the end of this file, which the HIP and Metal builds leave early with return().
cmake_language(DEFER CALL include ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ctest_classes.cmake)
# Synthetic advisor memory readings and watchdog exit codes, including CPU-only and Metal builds.
if(NOT WIN32)
  enable_testing()
  find_package(Threads REQUIRED)
  add_executable(ragon-memory-guard-tests tests/memory_guard_tests.cpp)
  target_compile_features(ragon-memory-guard-tests PRIVATE cxx_std_17)
  target_include_directories(ragon-memory-guard-tests PRIVATE src)
  target_link_libraries(ragon-memory-guard-tests PRIVATE Threads::Threads)
  add_test(NAME memory_guard COMMAND ragon-memory-guard-tests)
endif()

if(RAGON_BACKEND STREQUAL "cuda")
  # Without a CUDA compiler only the host half is built (the check tests below).
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
  endif()
elseif(RAGON_BACKEND STREQUAL "hip")
  # gfx1151 (Radeon 8060S, the Windows node), wave32: the kernels assume 32-lane warps (BACKEND §7).
  if(NOT CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1151)
  endif()
  enable_language(HIP)
elseif(RAGON_BACKEND STREQUAL "metal")
  include(src/backend/metal/metal.cmake)
  include(cmake/grammar.cmake)
  include(cmake/advisor.cmake)
  if(TARGET ragon_pair)
    include(cmake/mac_chain.cmake)
  endif()
  return()
else()
  message(FATAL_ERROR "RAGON_BACKEND=${RAGON_BACKEND}: unknown backend (cuda, hip or metal)")
endif()

# ragon-engine v0: one model (Qwen3.8-27B, NVFP4 MLP + FP8 attention), one GPU (GB10, sm_121).
# SPEC.md §8: C++20 and CUDA throughout; separate targets for the core, the tokenizer and the server,
# so a server change never recompiles a kernel.
#
# Two kinds of test (CONTRIBUTING.md, rule 4): `cmake --build build --target check` builds and runs every test that
# needs no model weights (ctest label `check`); `--target validate` runs the real model against the pinned references
# in tests/validate (label `validate`). Without a CUDA compiler (CI, or -DCMAKE_CUDA_COMPILER= on a GPU box) only
# the GPU half is left out, so the same command checks the host code anywhere.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# sm_121a, not sm_121: the FP4 conversions and block-scaled MMAs are arch-specific (reports/M0.md §2).
set(CMAKE_CUDA_ARCHITECTURES 121a)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Debug builds compile every kernel with device debug info (SPEC.md §8, "Debuggable from day one").
set(CMAKE_CUDA_FLAGS_DEBUG "-G -g")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -lineinfo")
string(APPEND CMAKE_CUDA_FLAGS " --expt-relaxed-constexpr")

option(RAGON_SANITIZE "Build host code with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(RAGON_SANITIZE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>)
  add_link_options(-fsanitize=address,undefined)
endif()

# The prefix KV store and the host-only advisor runtime are shared by all backends.
include(cmake/advisor.cmake)

# The request span (--telemetry) with a fake model over the built-in HTTP front, and ragon-serve's Responses route on it:
# the route's text is copied out of src/serve/main.cpp, which compiles only with the engine (tests/route_text.py).
function(add_request_span_test)
  add_executable(ragon-request-span-tests tests/request_span_tests.cpp src/serve/request_span.cpp
                 src/link/port.cpp)
  target_include_directories(ragon-request-span-tests PRIVATE src)
  target_compile_definitions(ragon-request-span-tests PRIVATE RAGON_MINI_HTTP=1 RAGON_API_HOST_ONLY)
  target_link_libraries(ragon-request-span-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
  if(WIN32)  # its endpoint is no Unix socket: the parts without a server only
    target_link_libraries(ragon-request-span-tests PRIVATE ws2_32)
    target_sources(ragon-request-span-tests PRIVATE src/serve/mini_http.cpp)
  else()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(src ${CMAKE_CURRENT_SOURCE_DIR}/src)
    set(route ${CMAKE_CURRENT_BINARY_DIR}/route_text)
    set(script ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py)
    add_custom_command(OUTPUT ${route}/route_parts.hpp ${route}/generate_responses.hpp
                       COMMAND ${Python3_EXECUTABLE} ${script} ${src} ${route}
                       DEPENDS ${script} ${src}/serve/main.cpp ${src}/serve/image_input.hpp VERBATIM)
    target_sources(ragon-request-span-tests PRIVATE ${route}/route_parts.hpp ${route}/generate_responses.hpp
                   src/serve/api.cpp src/tokenizer/chat_template.cpp)
    target_include_directories(ragon-request-span-tests PRIVATE ${route})
    add_test(NAME responses_length_cut COMMAND ragon-request-span-tests length)
    add_test(NAME responses_completed_call COMMAND ragon-request-span-tests stop)
    add_test(NAME responses_unfinished_call COMMAND ragon-request-span-tests unfinished)
    # The test holds the sender's lock.
    target_link_options(ragon-request-span-tests PRIVATE -Wl,--wrap=pthread_mutex_trylock,--wrap=pthread_mutex_lock,--wrap=pthread_mutex_unlock)
    # Its folder cannot be written: one line with the path and the reason.
    add_test(NAME request_span_temp_dir COMMAND ${CMAKE_COMMAND} -DPROG=$<TARGET_FILE:ragon-request-span-tests>
             -DARG=${CMAKE_CURRENT_SOURCE_DIR}/tests/telemetry/telemetry-v1.json
             -DSOCKET=ON -DWORK=${CMAKE_CURRENT_BINARY_DIR}/temp_dir_request_span
             -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/temp_dir_check.cmake)
  endif()
  add_test(NAME request_span COMMAND ragon-request-span-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/telemetry/telemetry-v1.json)
endfunction()

# The scheduler's page prices, and its choice of the next job on ragon-serve's own text with a fake engine.
function(add_kv_price_tests)
  add_executable(ragon-kv-price-tests tests/kv_price_tests.cpp src/core/kv_pool.cpp)
  target_include_directories(ragon-kv-price-tests PRIVATE src)
  add_test(NAME kv_step_price COMMAND ragon-kv-price-tests step)
  add_test(NAME kv_fork_price COMMAND ragon-kv-price-tests fork)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set(text ${CMAKE_CURRENT_BINARY_DIR}/pick_text)
  set(script ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py)
  add_custom_command(OUTPUT ${text}/pick.hpp COMMAND ${Python3_EXECUTABLE} ${script} ${src} ${text}
                     DEPENDS ${script} ${src}/serve/main.cpp ${src}/serve/image_input.hpp VERBATIM)
  add_executable(ragon-pick-room-tests tests/pick_room_tests.cpp src/core/lora.cpp src/core/safetensors.cpp ${text}/pick.hpp)
  target_include_directories(ragon-pick-room-tests PRIVATE src ${text})
  target_link_libraries(ragon-pick-room-tests PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME pick_room COMMAND ragon-pick-room-tests)
endfunction()

# The HIP build (BACKEND §7): the kernels ported so far, compiled as HIP from the CUDA sources, and their tests. The
# rest of the engine (and its host dependencies) joins as its kernels do.
if(RAGON_BACKEND STREQUAL "hip")
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(RAGON_HIP_SOURCES src/core/topk.cu src/core/kernels.cu src/core/draft_kernels.cu src/core/sparse_head.cu
                        src/core/stream_gemm_hip.cu src/core/prefill_gemm_hip.cu src/core/prefill_gdn_hip.cu
                        src/core/gemm_bf16_hip.cu src/core/launch_log_hip.cu src/backend/hip/fill.cu)
  set_source_files_properties(${RAGON_HIP_SOURCES} tests/topk_tests.cu tests/kernel_tests.cu tests/w0_tests.cu
                              tests/stream_gemm_hip_tests.cu tests/prefill_hip_tests.cu tests/memset_order_tests.cu
                              PROPERTIES LANGUAGE HIP)
  add_library(ragon_kernels_hip STATIC ${RAGON_HIP_SOURCES})
  target_include_directories(ragon_kernels_hip PUBLIC src)
  target_compile_definitions(ragon_kernels_hip PUBLIC RAGON_BACKEND_HIP)
  enable_testing()
  add_executable(ragon-topk-tests tests/topk_tests.cu)
  target_link_libraries(ragon-topk-tests PRIVATE ragon_kernels_hip)
  add_test(NAME topk COMMAND ragon-topk-tests)
  add_executable(ragon-kernel-tests tests/kernel_tests.cu)
  target_link_libraries(ragon-kernel-tests PRIVATE ragon_kernels_hip)
  add_test(NAME kernels COMMAND ragon-kernel-tests)
  add_executable(ragon-w0-tests tests/w0_tests.cu)
  target_link_libraries(ragon-w0-tests PRIVATE ragon_kernels_hip)
  add_test(NAME w0 COMMAND ragon-w0-tests)
  add_executable(ragon-stream-gemm-hip-tests tests/stream_gemm_hip_tests.cu)
  target_link_libraries(ragon-stream-gemm-hip-tests PRIVATE ragon_kernels_hip)
  add_test(NAME stream_gemm_hip COMMAND ragon-stream-gemm-hip-tests)
  add_executable(ragon-prefill-hip-tests tests/prefill_hip_tests.cu)
  target_link_libraries(ragon-prefill-hip-tests PRIVATE ragon_kernels_hip)
  add_test(NAME prefill_hip COMMAND ragon-prefill-hip-tests)
  add_executable(ragon-memset-order-tests tests/memset_order_tests.cu)
  target_link_libraries(ragon-memset-order-tests PRIVATE ragon_kernels_hip)
  add_test(NAME memset_order COMMAND ragon-memset-order-tests)
  # The engine's host side on HIP (W1 host build): the host files through the runtime facade (BACKEND §5.2 tier 2),
  # model.cu, the safetensors loader, the tokenizer and the API layer, linked into ragon-run, ragon-template and the
  # host tests. The kernel entry points whose files are not ported yet are defined by src/backend/hip/w1_stubs.cpp,
  # each of which stops the process with "not ported: <entry>"; the W1 rows replace them file by file.
  # OFF skips the host side on a box without the tokenizer and image libraries.
  option(RAGON_HIP_HOST "build the engine's host side, ragon-run and the host tests against HIP" ON)
  if(RAGON_HIP_HOST)
    find_package(hip REQUIRED)
    find_package(nlohmann_json 3 REQUIRED)
    find_package(JPEG REQUIRED)
    find_package(PNG REQUIRED)
    find_package(WebP CONFIG REQUIRED)
    find_package(PCRE2 CONFIG QUIET COMPONENTS 8BIT)
    if(NOT PCRE2_FOUND)
      # Linux distributions ship PCRE2 without its CMake package (Ubuntu 24.04): pkg-config, as the CUDA build does.
      find_package(PkgConfig REQUIRED)
      pkg_check_modules(PCRE2_PC REQUIRED IMPORTED_TARGET GLOBAL libpcre2-8)
      add_library(PCRE2::8BIT ALIAS PkgConfig::PCRE2_PC)
    endif()
    find_package(ICU REQUIRED COMPONENTS uc)
    find_package(Threads REQUIRED)
    if(WIN32)
      # The CRT's "use getenv_s/fopen_s" deprecations; the engine keeps the standard calls.
      add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    endif()
    set_source_files_properties(src/core/model.cu PROPERTIES LANGUAGE HIP)
    add_library(ragon_core STATIC src/core/safetensors.cpp src/core/model.cu src/core/drafter.cpp
                src/core/speculate.cpp src/core/lookup.cpp src/core/accept.cpp src/core/tree.cpp src/core/sampling.cpp
                src/core/engine.cpp src/core/engine_lora.cpp src/core/engine_fanout.cpp src/core/own_memory.cpp
                src/core/lora.cpp src/core/kv_pool.cpp src/backend/hip/mem_info.cpp src/backend/hip/persistent.cpp
                src/backend/hip/w1_stubs.cpp)
    target_include_directories(ragon_core PUBLIC src)
    target_link_libraries(ragon_core PUBLIC ragon_kernels_hip ragon_prefix_kv hip::host nlohmann_json::nlohmann_json)
    if(WIN32)
      target_link_libraries(ragon_core PUBLIC dxgi gdi32)  # gpu::mem_info and gpu::own_memory (backend/hip/mem_info.cpp)
    endif()
    add_library(ragon_tokenizer STATIC src/tokenizer/tokenizer.cpp src/tokenizer/chat_template.cpp)
    target_include_directories(ragon_tokenizer PUBLIC src)
    target_link_libraries(ragon_tokenizer PUBLIC PCRE2::8BIT ICU::uc nlohmann_json::nlohmann_json)
    add_library(ragon_api STATIC src/serve/api.cpp src/serve/image_input.cpp src/serve/host_memory.cpp src/serve/request_span.cpp)
    target_link_libraries(ragon_api PUBLIC ragon_core ragon_tokenizer JPEG::JPEG PNG::PNG WebP::webpdecoder)
    add_executable(ragon-run tools/ragon_run.cpp)
    target_link_libraries(ragon-run PRIVATE ragon_api)
    add_executable(ragon-template tools/ragon_template.cpp)
    target_link_libraries(ragon-template PRIVATE ragon_api)
    add_executable(ragon-tokenize tools/ragon_tokenize.cpp)
    target_link_libraries(ragon-tokenize PRIVATE ragon_tokenizer)
    add_executable(ragon-tokenizer-threads-tests tests/tokenizer_threads_tests.cpp)
    target_link_libraries(ragon-tokenizer-threads-tests PRIVATE ragon_tokenizer Threads::Threads)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(ragon-tensor-hash tools/ragon_tensor_hash.cpp)
    target_link_libraries(ragon-tensor-hash PRIVATE ragon_core)
    add_test(NAME tensor_hash_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/tensor_hash_cli.py
             $<TARGET_FILE:ragon-tensor-hash>)
    add_executable(ragon-safetensors-tests tests/safetensors_tests.cpp)
    target_link_libraries(ragon-safetensors-tests PRIVATE ragon_core)
    add_test(NAME safetensors COMMAND ragon-safetensors-tests)
    # The host-only tests of the CUDA build, unchanged.
    foreach(t spec sampling kv_pool lora)
      string(REPLACE "_" "-" exe "ragon-${t}-tests")
      add_executable(${exe} tests/${t}_tests.cpp)
      target_link_libraries(${exe} PRIVATE ragon_core)
      add_test(NAME ${t} COMMAND ${exe})
    endforeach()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec_text.cmake)
    add_spec_text(ragon-spec-tests spec_sampling.hpp)
    add_executable(ragon-prefix-kv-tests tests/prefix_kv_tests.cpp)
    target_link_libraries(ragon-prefix-kv-tests PRIVATE ragon_core)
    foreach(t draft_guard pairing session_slots floor drafter_routes checkpoint_plan cache_break marks left)
      string(REPLACE "_" "-" exe "ragon-${t}-tests")
      add_executable(${exe} tests/${t}_tests.cpp)
      target_include_directories(${exe} PRIVATE src)
      target_link_libraries(${exe} PRIVATE nlohmann_json::nlohmann_json)
      add_test(NAME ${t} COMMAND ${exe})
    endforeach()
    add_executable(ragon-prefill-stop-tests tests/prefill_stop_tests.cpp src/core/kv_pool.cpp)
    target_include_directories(ragon-prefill-stop-tests PRIVATE src)
    add_test(NAME prefill_stop COMMAND ragon-prefill-stop-tests)
    add_kv_price_tests()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/chunk_end_tests.cmake)
    foreach(t api vision_input admission)
      string(REPLACE "_" "-" exe "ragon-${t}-tests")
      add_executable(${exe} tests/${t}_tests.cpp)
      target_link_libraries(${exe} PRIVATE ragon_api)
      add_test(NAME ${t} COMMAND ${exe})
    endforeach()
    target_link_libraries(ragon-vision-input-tests PRIVATE WebP::webp)  # the test encodes its WebP inputs
    # ragon-serve on HIP: the same server (src/serve/main.cpp) over the built-in HTTP front (serve/mini_http.hpp),
    # since the Windows node has no proxygen; mini_http's transport test needs no model.
    add_executable(ragon-serve src/serve/main.cpp src/serve/mini_http.cpp src/link/port.cpp)
    target_compile_definitions(ragon-serve PRIVATE RAGON_MINI_HTTP=1)
    target_link_libraries(ragon-serve PRIVATE ragon_api Threads::Threads)
    add_executable(ragon-mini-http-tests tests/mini_http_tests.cpp src/serve/mini_http.cpp src/link/port.cpp)
    target_include_directories(ragon-mini-http-tests PRIVATE src)
    target_compile_definitions(ragon-mini-http-tests PRIVATE RAGON_MINI_HTTP=1)
    target_link_libraries(ragon-mini-http-tests PRIVATE Threads::Threads)
    if(WIN32)
      add_executable(ragon-own-memory-tests tests/own_memory_tests.cpp)
      target_link_libraries(ragon-own-memory-tests PRIVATE ragon_core advapi32)
      add_test(NAME own_memory COMMAND ragon-own-memory-tests)
      target_link_libraries(ragon-serve PRIVATE ws2_32)
      target_link_libraries(ragon-mini-http-tests PRIVATE ws2_32)
    endif()
    add_test(NAME mini_http COMMAND ragon-mini-http-tests)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/start_memory_tests.cmake)
    add_request_span_test()
    # The attention tests of the CUDA build, ported (BACKEND §7, W1), and the rows path's invariance and probe.
    set_source_files_properties(tests/tree_tests.cu tests/paged_tests.cu tests/kvq8_tests.cu
                                tests/attention_rows_tests.cu PROPERTIES LANGUAGE HIP)
    foreach(t tree paged kvq8 attention_rows)
      string(REPLACE "_" "-" exe "ragon-${t}-tests")
      add_executable(${exe} tests/${t}_tests.cu)
      target_link_libraries(${exe} PRIVATE ragon_core)
      add_test(NAME ${t} COMMAND ${exe})
    endforeach()
    add_test(NAME paged_head_major COMMAND ragon-paged-tests head-major)
    # Structured output on HIP: the same grammar library as the CUDA build (cmake/grammar.cmake), linked into
    # ragon-serve and ragon-run; it must come before return(), which ends the HIP build.
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/grammar.cmake)
  endif()
  return()
endif()

find_package(nlohmann_json 3 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
enable_testing()

add_custom_target(check COMMAND ${CMAKE_CTEST_COMMAND} -L check --output-on-failure USES_TERMINAL)

# Host-only tests: the scheduler's and the server's policies, no GPU.
add_executable(ragon-draft-guard-tests tests/draft_guard_tests.cpp)  # host only: the guard's policy (BACKLOG 10)
target_include_directories(ragon-draft-guard-tests PRIVATE src)
add_test(NAME draft_guard COMMAND ragon-draft-guard-tests)
add_kv_price_tests()
# The CUDA stage's actual pick path with the host runtime returning a refused kernel launch.
set(picks_header ${CMAKE_CURRENT_BINARY_DIR}/glm53_picks.hpp)
add_custom_command(OUTPUT ${picks_header}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py --glm53-picks
          ${CMAKE_CURRENT_SOURCE_DIR}/src/advisor/glm53_stage.cu ${picks_header}
  DEPENDS tests/route_text.py src/advisor/glm53_stage.cu VERBATIM)
add_executable(ragon-glm53-picks-tests tests/glm53_picks_tests.cpp ${picks_header})
target_include_directories(ragon-glm53-picks-tests BEFORE PRIVATE tests/device_fixture ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(ragon-glm53-picks-tests PRIVATE ragon_stage_model)
add_test(NAME glm53_picks_clean COMMAND ragon-glm53-picks-tests clean)
add_test(NAME glm53_picks_refused COMMAND ragon-glm53-picks-tests refused)
add_executable(ragon-pairing-tests tests/pairing_tests.cpp)  # host only: fair pairing and the step trace (C3)
target_include_directories(ragon-pairing-tests PRIVATE src)
add_test(NAME pairing COMMAND ragon-pairing-tests)
add_executable(ragon-session-slots-tests tests/session_slots_tests.cpp)  # host only: the session pool's slot policy
target_include_directories(ragon-session-slots-tests PRIVATE src)
add_test(NAME session_slots COMMAND ragon-session-slots-tests)
add_executable(ragon-session-start-tests tests/session_start_tests.cpp)  # host only: where a request starts (reopen)
target_include_directories(ragon-session-start-tests PRIVATE src)
add_test(NAME session_start COMMAND ragon-session-start-tests)
add_executable(ragon-session-store-tests tests/session_store_tests.cpp src/serve/session_store.cpp)  # host only: the drive tier of reopen
target_include_directories(ragon-session-store-tests PRIVATE src)
target_link_libraries(ragon-session-store-tests PRIVATE Threads::Threads)
add_test(NAME session_store COMMAND ragon-session-store-tests)
add_test(NAME session_store_temp_dir COMMAND ${CMAKE_COMMAND} -DPROG=$<TARGET_FILE:ragon-session-store-tests>
         -DWORK=${CMAKE_CURRENT_BINARY_DIR}/temp_dir_session_store -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/temp_dir_check.cmake)
add_executable(ragon-floor-tests tests/floor_tests.cpp)  # host only: the decode-rate floor (C3 A2/A3)
target_include_directories(ragon-floor-tests PRIVATE src)
add_test(NAME floor COMMAND ragon-floor-tests)
add_executable(ragon-arrival-tests tests/arrival_tests.cpp)  # host only: arrivals read together
target_include_directories(ragon-arrival-tests PRIVATE src)
add_test(NAME arrival COMMAND ragon-arrival-tests)
add_executable(ragon-marks-tests tests/marks_tests.cpp)  # host only: a streamed answer's keep-alive marks
target_include_directories(ragon-marks-tests PRIVATE src)
add_test(NAME marks COMMAND ragon-marks-tests)
add_executable(ragon-left-tests tests/left_tests.cpp)  # host only: a client that leaves while its prompt is read
target_include_directories(ragon-left-tests PRIVATE src)
add_test(NAME left COMMAND ragon-left-tests)
# host only: what a session holds after a prefill that ended early
add_executable(ragon-prefill-stop-tests tests/prefill_stop_tests.cpp src/core/kv_pool.cpp)
target_include_directories(ragon-prefill-stop-tests PRIVATE src)
add_test(NAME prefill_stop COMMAND ragon-prefill-stop-tests)
add_executable(ragon-fanout-tests tests/fanout_tests.cpp)  # host only: the wide regime's block
target_include_directories(ragon-fanout-tests PRIVATE src)
add_test(NAME fanout COMMAND ragon-fanout-tests)
add_executable(ragon-joint-cut-tests tests/joint_cut_tests.cpp)  # host only: where a joint prefill chunk ends
target_include_directories(ragon-joint-cut-tests PRIVATE src)
add_test(NAME joint_cut COMMAND ragon-joint-cut-tests)
add_executable(ragon-checkpoint-plan-tests tests/checkpoint_plan_tests.cpp)  # host only: where a prefill keeps states
target_include_directories(ragon-checkpoint-plan-tests PRIVATE src)
add_test(NAME checkpoint_plan COMMAND ragon-checkpoint-plan-tests)
add_executable(ragon-drafter-routes-tests tests/drafter_routes_tests.cpp)  # host only: which drafter a request gets (MULTI_DRAFTER §2)
target_include_directories(ragon-drafter-routes-tests PRIVATE src)
target_link_libraries(ragon-drafter-routes-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME drafter_routes COMMAND ragon-drafter-routes-tests)
add_executable(ragon-cache-break-tests tests/cache_break_tests.cpp)  # host only: the log line of a lost prompt cache
target_include_directories(ragon-cache-break-tests PRIVATE src)
target_link_libraries(ragon-cache-break-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME cache_break COMMAND ragon-cache-break-tests)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/chunk_end_tests.cmake)
add_executable(ragon-glm53-config-tests tests/glm53_config_tests.cpp src/core/glm53_config.cpp)  # host only: GLM-5.3-Flash shape and stage split
target_include_directories(ragon-glm53-config-tests PRIVATE src)
target_link_libraries(ragon-glm53-config-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME glm53_config COMMAND ragon-glm53-config-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53)
add_executable(ragon-glm53-judge-tests tests/glm53_judge_tests.cpp)  # host only: the rules of ragon-glm53-stage-check
target_include_directories(ragon-glm53-judge-tests PRIVATE tests)
add_test(NAME glm53_judge COMMAND ragon-glm53-judge-tests)
# host only: whether a stage of the three-Mac advisor chain may load, from the shard headers
add_executable(ragon-mac-stage-tests tests/mac_stage_tests.cpp src/advisor/mac_stage.cpp)
target_include_directories(ragon-mac-stage-tests PRIVATE src)
target_link_libraries(ragon-mac-stage-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME mac_stage COMMAND ragon-mac-stage-tests)
# host only: the Metal server's memory plan (slot bytes, macOS's available memory, the start and request refusals)
add_executable(ragon-metal-plan-tests tests/metal_plan_tests.cpp src/serve/host_memory.cpp)
target_compile_features(ragon-metal-plan-tests PRIVATE cxx_std_20)
target_include_directories(ragon-metal-plan-tests PRIVATE src)
add_test(NAME metal_plan COMMAND ragon-metal-plan-tests)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/metal_vision_weights_test.cmake)
# RAGON_SANITIZE: the stack-use-after-return check takes over 60 s on the 40 MB of headers this test parses, 19 s without.
set_tests_properties(mac_stage PROPERTIES ENVIRONMENT ASAN_OPTIONS=detect_stack_use_after_return=0)
# host only: the CPU reference of the chain's DeltaNet block and its lookups against the published model code's values;
# with the checkpoint's directory as a second argument also on layer 0's own weights
add_executable(ragon-flash-next-tests tests/flash_next_tests.cpp)
target_include_directories(ragon-flash-next-tests PRIVATE src tests)
target_link_libraries(ragon-flash-next-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME flash_next COMMAND ragon-flash-next-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
# host only: the same for whole layers (experts, sparse attention, the n-gram table's injection)
add_executable(ragon-flash-next-layer-tests tests/flash_next_layer_tests.cpp)
target_compile_features(ragon-flash-next-layer-tests PRIVATE cxx_std_20)
target_include_directories(ragon-flash-next-layer-tests PRIVATE src tests)
target_link_libraries(ragon-flash-next-layer-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME flash_next_layers COMMAND ragon-flash-next-layer-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
if(NOT WIN32)  # host only: the same stage's loader, with the device's buffers replaced (POSIX mappings)
  add_executable(ragon-mac-stage-load-tests tests/mac_stage_load_tests.cpp src/advisor/mac_stage.cpp
                 src/advisor/mac_stage_load.cpp src/backend/metal/stage_ranges.cpp)
  target_include_directories(ragon-mac-stage-load-tests PRIVATE src)
  target_link_libraries(ragon-mac-stage-load-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
  add_test(NAME mac_stage_load COMMAND ragon-mac-stage-load-tests)
  # The command over it, `ragon-mac-stage`, with its switch on and off; the program itself is Metal's (metal.cmake).
  add_executable(ragon-mac-stage-command-tests tests/mac_stage_command_tests.cpp src/advisor/mac_stage.cpp
                 src/advisor/mac_stage_load.cpp src/advisor/mac_stage_run.cpp src/advisor/mac_stage_model.cpp
                 src/backend/metal/stage_ranges.cpp)
  target_include_directories(ragon-mac-stage-command-tests PRIVATE src)
  target_link_libraries(ragon-mac-stage-command-tests PRIVATE ragon_stage_model nlohmann_json::nlohmann_json Threads::Threads)
  add_test(NAME mac_stage_command COMMAND ragon-mac-stage-command-tests)
  # One argument or four are no form of it: refused, or a caller with an old form would pass without its command run.
  add_test(NAME mac_stage_command_usage COMMAND sh -c "\"$0\" x; [ $? = 64 ] || exit 1; \"$0\" 1 2 3 4; [ $? = 64 ]"
           $<TARGET_FILE:ragon-mac-stage-command-tests>)
  # The stage's session on a runnable small checkpoint, its layers on the CPU; and three of them under the pair's runtime.
  add_executable(ragon-mac-stage-model-tests tests/mac_stage_model_tests.cpp src/advisor/mac_stage.cpp
                 src/advisor/mac_stage_load.cpp src/advisor/mac_stage_run.cpp src/advisor/mac_stage_model.cpp
                 src/backend/metal/stage_ranges.cpp)
  target_include_directories(ragon-mac-stage-model-tests PRIVATE src tests)
  target_link_libraries(ragon-mac-stage-model-tests PRIVATE ragon_stage_model nlohmann_json::nlohmann_json Threads::Threads)
  add_test(NAME mac_stage_model COMMAND ragon-mac-stage-model-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
  if(TARGET ragon_pair)
    add_library(ragon_mac_stage STATIC src/advisor/mac_stage.cpp src/advisor/mac_stage_load.cpp
                src/advisor/mac_stage_run.cpp src/advisor/mac_stage_model.cpp src/backend/metal/stage_ranges.cpp)
    target_include_directories(ragon_mac_stage PUBLIC src)
    target_link_libraries(ragon_mac_stage PUBLIC ragon_stage_model nlohmann_json::nlohmann_json Threads::Threads)
    include(cmake/mac_chain.cmake)
  endif()
endif()
add_executable(ragon-glm53-linear-order-tests bench/glm53_linear/order_test.cpp)  # host only: the blocked projection's order
target_include_directories(ragon-glm53-linear-order-tests PRIVATE src)
add_test(NAME glm53_linear_order COMMAND ragon-glm53-linear-order-tests)
add_executable(glm53-linear-bench-fixture EXCLUDE_FROM_ALL bench/glm53_linear/bench_fixture.cpp)
target_include_directories(glm53-linear-bench-fixture PRIVATE bench/glm53_linear/test_device src)
add_test(NAME glm53_linear_host_check COMMAND glm53-linear-bench-fixture --check)
add_test(NAME glm53_linear_bench_faults COMMAND ${Python3_EXECUTABLE}
         ${CMAKE_CURRENT_SOURCE_DIR}/bench/glm53_linear/bench_faults.py $<TARGET_FILE:glm53-linear-bench-fixture>)
foreach(projection IN ITEMS all_fast kda dsa)
  add_test(NAME glm53_linear_bench_gate_${projection} COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/bench/glm53_linear/bench_faults.py $<TARGET_FILE:glm53-linear-bench-fixture> ${projection})
endforeach()

add_executable(ragon-mini-http-tests tests/mini_http_tests.cpp src/serve/mini_http.cpp src/link/port.cpp)
target_include_directories(ragon-mini-http-tests PRIVATE src)
target_compile_definitions(ragon-mini-http-tests PRIVATE RAGON_MINI_HTTP=1)
target_link_libraries(ragon-mini-http-tests PRIVATE Threads::Threads)
add_test(NAME mini_http COMMAND ragon-mini-http-tests)
add_request_span_test()
# host only: the --fair-pairing merge gate (bench/agentlong/fair_gate.py)
add_test(NAME fair_gate COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/agentlong/fair_gate_test.py)
add_test(NAME fork_bench COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/fork/fork_bench_test.py)
add_test(NAME replay_ends COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/replay_test.py)
# The layer order on includes (rule 3) and its own test; the comparator of the pinned references (rule 4).
add_test(NAME layers COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_layers.py)
add_test(NAME layers_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_layers_test.py)
add_test(NAME validate_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/validate/validate_test.py)
# GLM-5.3-Flash ladder rungs a and b without weights (docs/glm53-advisor-seq.md section 7).
add_test(NAME glm53_manifest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/test_manifest.py)
add_test(NAME glm53_ref_layers COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/ref_layers.py)
add_test(NAME glm53_w8_pack COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/w8_pack.py)
add_test(NAME glm53_nvfp4 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/nvfp4.py)
add_test(NAME glm53_ref_real COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/test_ref_real.py)
add_test(NAME glm53_audit_dsa COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/test_audit_dsa.py)
# The comparator of engine output against the rented reference (tests/glm53/ref), on synthetic data.
add_test(NAME glm53_ref_compare COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/glm53_ref/compare_test.py)
add_test(NAME glm53_ref_f5 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/glm53_ref/f5_test.py)
add_test(NAME glm53_ref_draft COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/ref_draft.py)
# host only: the relay that tiny_app_server puts before the server changes nothing by itself (needs pytest)
add_test(NAME clean_relay COMMAND ${Python3_EXECUTABLE} -m pytest -q
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/test_clean_relay.py)
# host only: tests/server/tiny_memory_gate.py against stand-in memory, and docs/V0.md's apt line (both need pytest)
add_test(NAME memory_gate_ballast COMMAND ${Python3_EXECUTABLE} -m pytest -q
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/test_memory_gate_ballast.py)
add_test(NAME build_packages COMMAND ${Python3_EXECUTABLE} -m pytest -q
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_build_packages.py)
# host only: tests/server/test_cache_break.py against a stand-in server with a right log and with wrong ones (needs pytest)
add_test(NAME server_log_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/server_log_selftest.py)
# host only: the serving gate's pass rule and ballast sizing (bench/gate, docs/serving-gate.md)
add_test(NAME serving_gate COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/gate/gate_test.py)

# The tokenizer's libraries: the engine needs them; without a CUDA compiler the tests on them are left out where they are not.
set(_text_libs QUIET)
if(CMAKE_CUDA_COMPILER)
  set(_text_libs REQUIRED)
endif()
find_package(PkgConfig ${_text_libs})
if(PkgConfig_FOUND)
  pkg_check_modules(PCRE2 ${_text_libs} IMPORTED_TARGET libpcre2-8)
endif()
find_package(ICU ${_text_libs} COMPONENTS uc)
if(PCRE2_FOUND AND ICU_FOUND)
  # The tokenizer: byte-level BPE with the pre-tokenizer pattern (PCRE2) and normalizer (ICU NFC or none) of tokenizer.json.
  add_library(ragon_tokenizer STATIC src/tokenizer/tokenizer.cpp src/tokenizer/chat_template.cpp)
  target_include_directories(ragon_tokenizer PUBLIC src)
  target_link_libraries(ragon_tokenizer PUBLIC PkgConfig::PCRE2 ICU::uc nlohmann_json::nlohmann_json)
  if(NOT WIN32)  # POSIX sockets
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/metal_serve_log_test.cmake)
  endif()
endif()

# The accept rule and the production verifier's sampler run on synthetic logits without a device.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec_text.cmake)
add_executable(ragon-spec-tests tests/spec_tests.cpp
               src/core/accept.cpp src/core/lookup.cpp src/core/tree.cpp src/core/sampling.cpp)
target_include_directories(ragon-spec-tests PRIVATE src)
add_spec_text(ragon-spec-tests spec_sampling.hpp)
# TreeDesc declarations need backend types, but this test links no device code.
target_compile_definitions(ragon-spec-tests PRIVATE RAGON_BACKEND_METAL)
add_test(NAME spec COMMAND ragon-spec-tests)
add_test(NAME spec_penalty_sampling COMMAND ragon-spec-tests penalty)
add_test(NAME spec_penalty_rows COMMAND ragon-spec-tests penalty-rows)
add_test(NAME spec_penalty_one COMMAND ragon-spec-tests penalty-one)
add_test(NAME spec_penalty_two COMMAND ragon-spec-tests penalty-two)
add_test(NAME spec_penalty_tree COMMAND ragon-spec-tests penalty-tree)
add_test(NAME spec_neutral_sampling COMMAND ragon-spec-tests neutral)
# What a drafting step decides for one request, on the engine's own text, and the memory it takes.
add_executable(ragon-plan-accept-tests tests/plan_accept_tests.cpp
               src/core/accept.cpp src/core/lookup.cpp src/core/tree.cpp src/core/sampling.cpp)
target_include_directories(ragon-plan-accept-tests PRIVATE src)
add_spec_text(ragon-plan-accept-tests spec_plan.hpp spec_ride.hpp)
target_compile_definitions(ragon-plan-accept-tests PRIVATE RAGON_BACKEND_METAL)
add_test(NAME plan_accept COMMAND ragon-plan-accept-tests)
add_test(NAME plan_empty_mask COMMAND ragon-plan-accept-tests empty)
add_test(NAME plan_bad_row COMMAND ragon-plan-accept-tests bad)
add_test(NAME plan_rider COMMAND ragon-plan-accept-tests rider)
add_test(NAME plan_costs COMMAND ragon-plan-accept-tests costs)
if(NOT WIN32)
  add_test(NAME run_5336 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_5336_test.py
           ${CMAKE_CTEST_COMMAND})
endif()

# The GPU half, to the endif() at the end; not indented, so the platform branches' edits to it still apply.
if(CMAKE_CUDA_COMPILER)
find_package(CUDAToolkit REQUIRED)

# The engine core: weights, kernels, the forward pass and sampling.
add_library(ragon_core STATIC
  src/core/safetensors.cpp
  src/core/kernels.cu
  src/core/stream_gemm.cu
  src/core/prefill_gemm.cu
  src/core/gemm_bf16.cu
  src/core/prefill_gdn.cu
  src/core/topk.cu
  src/core/sparse_head.cu
  src/core/draft_kernels.cu
  src/core/drafter.cpp
  src/core/speculate.cpp
  src/core/lookup.cpp
  src/core/accept.cpp
  src/core/tree.cpp
  src/core/sampling.cpp
  src/core/model.cu
  src/core/engine.cpp
  src/core/engine_lora.cpp
  src/core/engine_fanout.cpp
  src/core/own_memory.cpp
  src/core/lora.cpp
  src/core/lora_kernels.cu
  src/core/kv_pool.cpp
  src/core/vision.cu
  src/core/glm53_config.cpp
  src/core/glm53_weights.cpp
  src/core/glm53_model.cu
)
target_include_directories(ragon_core PUBLIC src)
target_link_libraries(ragon_core PUBLIC ragon_prefix_kv CUDA::cudart CUDA::cuda_driver CUDA::nvtx3
                      nlohmann_json::nlohmann_json)
set_target_properties(ragon_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# ragon-tokenize: prints token ids for each input line (tested against the reference tokenizer).
add_executable(ragon-tokenize tools/ragon_tokenize.cpp)
target_link_libraries(ragon-tokenize PRIVATE ragon_tokenizer)
# ragon-tokenizer-threads-tests TOKENIZER_JSON TEXT: one tokenizer shared by 16 threads, as ragon-serve's HTTP workers share it.
add_executable(ragon-tokenizer-threads-tests tests/tokenizer_threads_tests.cpp)
target_link_libraries(ragon-tokenizer-threads-tests PRIVATE ragon_tokenizer Threads::Threads)
# GLM-5.3-Flash's chat template and tokenizer against jinja2's and the reference tokenizer's own output (host only;
# the tokenizer half needs the checkpoint's tokenizer.json and is skipped without it).
add_executable(ragon-glm53-text-tests tests/glm53_text_tests.cpp)
target_link_libraries(ragon-glm53-text-tests PRIVATE ragon_tokenizer)
add_test(NAME glm53_chat_template COMMAND ragon-glm53-text-tests template ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53)
add_test(NAME glm53_tokenizer COMMAND ragon-glm53-text-tests tokenizer ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53)
set_tests_properties(glm53_tokenizer PROPERTIES SKIP_RETURN_CODE 77)

# The API layer without the HTTP library, so it is testable on its own.
# Image decoding (VISION §20.3 (c)): libpng, libwebp, libjpeg-turbo from the distribution; nvJPEG opened at run time.
pkg_check_modules(IMAGE_LIBS REQUIRED IMPORTED_TARGET libpng libwebp libjpeg)
add_library(ragon_api STATIC src/serve/api.cpp src/serve/image_input.cpp src/serve/host_memory.cpp src/serve/request_span.cpp)
target_link_libraries(ragon_api PUBLIC ragon_core ragon_tokenizer PkgConfig::IMAGE_LIBS ${CMAKE_DL_LIBS})

# ragon-run: token ids or text in, tokens out; the correctness and speed harness.
add_executable(ragon-run tools/ragon_run.cpp)
target_link_libraries(ragon-run PRIVATE ragon_api)
# ragon-force: the engine side of the agreement study and of the adapters' bar (bench/lora/bar.sh).
add_executable(ragon-force bench/agreement/ragon_force.cpp)
target_link_libraries(ragon-force PRIVATE ragon_api)

# ragon-template: the chat template, and the Responses-to-prompt conversion, without a model.
add_executable(ragon-template tools/ragon_template.cpp)
target_link_libraries(ragon-template PRIVATE ragon_api)

# ragon-serve: the CUDA HTTP server, using proxygen or the built-in HTTP front.
set(RAGON_PROXYGEN_PREFIX "$ENV{HOME}/ragon-deps/proxygen" CACHE PATH "Where proxygen and its dependencies are installed")
# getdeps installs each project under its own directory of the prefix (folly/, fizz/, proxygen/, ...).
file(GLOB _ragon_dep_prefixes "${RAGON_PROXYGEN_PREFIX}/*")
list(APPEND CMAKE_PREFIX_PATH ${_ragon_dep_prefixes})
# proxygen's dependency configs look for Sodium, Zstd and others through fbcode_builder's Find modules.
set(RAGON_FBCODE_CMAKE "$ENV{HOME}/ragon-deps/src/proxygen/build/fbcode_builder/CMake" CACHE PATH
    "fbcode_builder's CMake modules (from the proxygen checkout used to build the dependencies)")
list(APPEND CMAKE_MODULE_PATH "${RAGON_FBCODE_CMAKE}")
# RAGON_SERVE_MINI_HTTP builds it over the built-in HTTP front instead (serve/mini_http.hpp, as the HIP build does).
option(RAGON_SERVE_MINI_HTTP "build ragon-serve over the built-in HTTP front, without proxygen" OFF)
if(RAGON_SERVE_MINI_HTTP)
  add_executable(ragon-serve src/serve/main.cpp src/serve/mini_http.cpp src/link/port.cpp)
  target_compile_definitions(ragon-serve PRIVATE RAGON_MINI_HTTP=1)
  target_link_libraries(ragon-serve PRIVATE ragon_api Threads::Threads)
else()
  # Not QUIET: CMake then names each level of a missing dependency, down to the package that is absent.
  find_package(proxygen CONFIG)
  if(NOT proxygen_FOUND)
    message(FATAL_ERROR
      "Cannot build ragon-serve: proxygen or a dependency is missing under ${RAGON_PROXYGEN_PREFIX}.\n"
      "${proxygen_NOT_FOUND_MESSAGE}\n"
      "The warnings above name what is missing; CMake stops at the first. Provide a complete proxygen installation "
      "and all its development packages (on Ubuntu among them: libsodium-dev libdwarf-dev libiberty-dev libgflags-dev "
      "libssl-dev libevent-dev liblz4-dev libsnappy-dev libaio-dev libdouble-conversion-dev), "
      "or configure with -DRAGON_SERVE_MINI_HTTP=ON to use the built-in HTTP front.")
  endif()
  add_executable(ragon-serve src/serve/main.cpp src/link/port.cpp)
  target_link_libraries(ragon-serve PRIVATE ragon_api proxygen::proxygenhttpserver Folly::folly_init_init)
  add_executable(ragon-serve-held-tests tests/serve_held_tests.cpp src/link/port.cpp)
  target_include_directories(ragon-serve-held-tests PRIVATE src)
  target_link_libraries(ragon-serve-held-tests PRIVATE proxygen::proxygenhttpserver)
  add_test(NAME serve_held COMMAND ragon-serve-held-tests)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/start_memory_tests.cmake)
if(TARGET ragon-serve AND NOT WIN32)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/serve_ports_test.cmake)
endif()

add_executable(ragon-kernel-tests tests/kernel_tests.cu)
target_link_libraries(ragon-kernel-tests PRIVATE ragon_core)
add_test(NAME kernels COMMAND ragon-kernel-tests)

# GLM-5.3-Flash layer kernels, one file per kind (src/core/glm53/<kind>.cu with tests/glm53_<kind>_tests.cu), each
# checked against the fixtures tests/glm53/fixtures.py writes into the build directory (docs/glm53-advisor-seq.md).
set(GLM53_KINDS mhc linear kda moe dsa w8)
add_test(NAME glm53_fixtures COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/fixtures.py
         ${CMAKE_CURRENT_BINARY_DIR}/glm53_fixtures)
set_tests_properties(glm53_fixtures PROPERTIES FIXTURES_SETUP glm53_fixtures)
# The kernels' F32 arithmetic is what the source writes (-fmad=false: nvcc fuses no a*b+c into an FMA by itself,
# it had fused 1,121 products; an FMA meant is spelled __fmaf_rn), so an edit elsewhere in a kernel cannot change
# the answers: an unused trace block made nvcc fuse the other product of KDA's S*decay + k*delta, moving the tokens.
foreach(k ${GLM53_KINDS})
  target_sources(ragon_core PRIVATE src/core/glm53/${k}.cu)
  set_source_files_properties(src/core/glm53/${k}.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
  add_executable(ragon-glm53-${k}-tests tests/glm53_${k}_tests.cu)
  target_include_directories(ragon-glm53-${k}-tests PRIVATE tests)
  target_link_libraries(ragon-glm53-${k}-tests PRIVATE ragon_core)
  add_test(NAME glm53_${k} COMMAND ragon-glm53-${k}-tests ${CMAKE_CURRENT_BINARY_DIR}/glm53_fixtures)
  set_tests_properties(glm53_${k} PROPERTIES FIXTURES_REQUIRED glm53_fixtures)
endforeach()
# The DSA test holds the attention kernel as it was, as the reference of its bits: the same arithmetic flag.
set_source_files_properties(tests/glm53_dsa_tests.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
# The draft layer's own operators (speculation; checked through the pair's token-exact runs, not a fixture).
target_sources(ragon_core PRIVATE src/core/glm53/draft.cu)
set_source_files_properties(src/core/glm53/draft.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
# The 8-bit test must see each 8-bit kernel run: with one launch replaced by an empty kernel (RAGON_PROBE_SKIP), its
# line is a FAIL. A test that shared the two arms' scratch passed with the mHC and MLA kernels missing.
foreach(s "glm53_w8_pack=device pack == host rule .q." "glm53_linear_w8=lossless: linear == BF16 bits"
          "glm53_linear_w8_f32=lossless: linear F32 out == BF16 bits" "glm53_embed_w8=lossless: embed == BF16 bits"
          "glm53_mhc_project_w8=lossless: mhc_pre == BF16 bits"
          "glm53_index_append_w8=lossless: dsa_append ape == BF16 bits"
          "glm53_mla_absorb_w8=lossless: dsa_attend kv_b == BF16 bits"
          "glm53_mla_expand_w8=lossless: dsa_attend kv_b == BF16 bits")
  string(FIND "${s}" "=" eq)
  string(SUBSTRING "${s}" 0 ${eq} launch)
  math(EXPR eq "${eq} + 1")
  string(SUBSTRING "${s}" ${eq} -1 line)
  add_test(NAME glm53_w8_skip_${launch} COMMAND ragon-glm53-w8-tests ${CMAKE_CURRENT_BINARY_DIR}/glm53_fixtures)
  set_tests_properties(glm53_w8_skip_${launch} PROPERTIES FIXTURES_REQUIRED glm53_fixtures
                       ENVIRONMENT "RAGON_PROBE_SKIP=${launch}" PASS_REGULAR_EXPRESSION "w8 ${line} +FAIL")
endforeach()
# The stage loader on small checkpoints (tests/glm53/tiny_ckpt.py): both weight forms, and the refusals; what the
# plan refuses once more with no GPU visible, since it is refused before the device is touched.
add_executable(ragon-glm53-loader-tests tests/glm53_loader_tests.cu)
target_include_directories(ragon-glm53-loader-tests PRIVATE tests)
target_link_libraries(ragon-glm53-loader-tests PRIVATE ragon_core)
if(NOT WIN32)  # the test counts the device memory a load holds; the MSVC linker has no --wrap
  target_compile_definitions(ragon-glm53-loader-tests PRIVATE RAGON_COUNT_DEVICE_MEMORY)
  target_link_options(ragon-glm53-loader-tests PRIVATE -Wl,--wrap=cudaMalloc,--wrap=cudaFree)
endif()
add_test(NAME glm53_tiny_ckpt COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/tiny_ckpt.py
         ${CMAKE_CURRENT_BINARY_DIR}/glm53_tiny_ckpt)
set_tests_properties(glm53_tiny_ckpt PROPERTIES FIXTURES_SETUP glm53_tiny_ckpt)
add_test(NAME glm53_loader COMMAND ragon-glm53-loader-tests ${CMAKE_CURRENT_BINARY_DIR}/glm53_tiny_ckpt)
add_test(NAME glm53_loader_plan_no_gpu
         COMMAND ragon-glm53-loader-tests ${CMAKE_CURRENT_BINARY_DIR}/glm53_tiny_ckpt plan)
set_tests_properties(glm53_loader glm53_loader_plan_no_gpu PROPERTIES FIXTURES_REQUIRED glm53_tiny_ckpt)
set_tests_properties(glm53_loader_plan_no_gpu PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=;HIP_VISIBLE_DEVICES=")
if(NOT WIN32)  # A load refused at any device call; the runtime is the test's (GNU ld's --wrap)
  add_executable(ragon-load-memory-tests tests/load_memory_tests.cpp src/advisor/glm53_stage.cu)
  target_link_libraries(ragon-load-memory-tests PRIVATE ragon_api)
  set(load_subjects uploader model drafter vision engine engine_images image decode glm53_bf16 glm53_w8 glm53_model glm53_stage)
  if(TARGET ragon_packed_half)  # with the encrypted stage link only
    target_sources(ragon-load-memory-tests PRIVATE tests/load_memory_packed.cu)
    target_compile_definitions(ragon-load-memory-tests PRIVATE RAGON_LOAD_MEMORY_PACKED)
    target_link_libraries(ragon-load-memory-tests PRIVATE ragon_packed_half)
    list(APPEND load_subjects packed)
  endif()
  foreach(call cudaMalloc cudaFree cudaHostAlloc cudaFreeHost cudaMallocFromPoolAsync cudaFreeAsync cudaMemPoolCreate
               cudaMemPoolDestroy cudaMemPoolSetAttribute cudaMemcpy cudaMemcpyAsync cudaMemset cudaMemsetAsync
               cudaMemGetInfo cudaGetLastError cudaPeekAtLastError cudaStreamCreateWithFlags cudaStreamCreateWithPriority
               cudaDeviceGetStreamPriorityRange cudaStreamDestroy cudaStreamSynchronize cudaDeviceSynchronize
               cudaEventCreate cudaEventCreateWithFlags cudaEventDestroy cudaEventSynchronize cudaEventRecord
               cudaEventElapsedTime cudaGetDevice cudaDeviceGetAttribute cudaFuncSetAttribute cudaLaunchKernel
               __cudaLaunchKernel __cudaGetKernel cudaLaunchKernelExC cudaGetDriverEntryPointByVersion cuDeviceGet
               cuDeviceGetDevResource cuDevSmResourceSplitByCount cuDevResourceGenerateDesc cuGreenCtxCreate
               cuGreenCtxDestroy cuGreenCtxStreamCreate cuGetErrorString dlopen dlsym png_create_read_struct
               png_destroy_read_struct jpeg_CreateDecompress jpeg_destroy_decompress)
    target_link_options(ragon-load-memory-tests PRIVATE -Wl,--wrap=${call})
  endforeach()
  add_test(NAME load_memory_ckpts COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tiny_load_ckpts.py
           ${CMAKE_CURRENT_BINARY_DIR}/load_memory_ckpts)
  set_tests_properties(load_memory_ckpts PROPERTIES FIXTURES_SETUP load_memory_ckpts)
  foreach(subject ${load_subjects})
    if(subject MATCHES "glm53")
      set(ckpts glm53_tiny_ckpt)
    else()
      set(ckpts load_memory_ckpts)
    endif()
    add_test(NAME load_memory_${subject}
             COMMAND ragon-load-memory-tests ${subject} ${CMAKE_CURRENT_BINARY_DIR}/${ckpts})
    set_tests_properties(load_memory_${subject} PROPERTIES FIXTURES_REQUIRED ${ckpts} PROCESSORS 6
                         ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  endforeach()
endif()
# The blocked BF16 projection for prompt chunks: its bits are the row kernel's, so it needs the same flag
# (glm53_linear and
# glm53_linear_launches_* test the choice between the two). The bench compares both kernels' bits; without --check,
# their times.
target_sources(ragon_core PRIVATE src/core/glm53/linear_blocked.cu)
set_source_files_properties(src/core/glm53/linear_blocked.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
add_executable(glm53-linear-bench bench/glm53_linear/bench.cu)
target_link_libraries(glm53-linear-bench PRIVATE ragon_core)
add_test(NAME glm53_linear_wide COMMAND glm53-linear-bench --check)
# Which of the two kernels a projection launches: the bits are equal, so each run replaces one by an empty kernel.
foreach(kernel IN ITEMS blocked row)
  add_test(NAME glm53_linear_launches_${kernel} COMMAND ragon-glm53-linear-tests --skipped ${kernel})
endforeach()
set_tests_properties(glm53_linear_launches_blocked PROPERTIES ENVIRONMENT "RAGON_PROBE_SKIP=glm53_blocked_*")
set_tests_properties(glm53_linear_launches_row PROPERTIES ENVIRONMENT "RAGON_PROBE_SKIP=glm53_linear_*")
# The projections on the matrix units (glm53/linear_matrix.hpp): exact sums on inputs that allow no rounding, a bound on
# the others, the same bits for a row whatever is beside it, and the judges' proof that a wrong row, scale or slice fails.
target_sources(ragon_core PRIVATE src/core/glm53/linear_matrix.cu)
set_source_files_properties(src/core/glm53/linear_matrix.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
add_executable(ragon-glm53-linear-matrix-tests tests/glm53_linear_matrix_tests.cu)
target_include_directories(ragon-glm53-linear-matrix-tests PRIVATE tests)
target_link_libraries(ragon-glm53-linear-matrix-tests PRIVATE ragon_core)
add_test(NAME glm53_linear_matrix COMMAND ragon-glm53-linear-matrix-tests)
target_sources(ragon_core PRIVATE src/core/glm53/dsa_matrix.cu)
set_source_files_properties(src/core/glm53/dsa_matrix.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
add_executable(ragon-glm53-dsa-matrix-tests tests/glm53_dsa_matrix_tests.cu)
target_include_directories(ragon-glm53-dsa-matrix-tests PRIVATE tests)
target_link_libraries(ragon-glm53-dsa-matrix-tests PRIVATE ragon_core)
add_test(NAME glm53_dsa_matrix COMMAND ragon-glm53-dsa-matrix-tests)
add_executable(glm53-linear-matrix-bench bench/glm53_linear/matrix_bench.cu)
target_link_libraries(glm53-linear-matrix-bench PRIVATE ragon_core)
# Rung c: a stage of the real checkpoint against tests/glm53/ref_real.py's dumps (needs both; not a ctest).
add_executable(ragon-glm53-stage-check tests/glm53_stage_check.cu)
target_include_directories(ragon-glm53-stage-check PRIVATE tests)
target_link_libraries(ragon-glm53-stage-check PRIVATE ragon_core)
add_executable(ragon-glm53-two-stage-check tests/glm53_two_stage_check.cu)
target_include_directories(ragon-glm53-two-stage-check PRIVATE tests)
target_link_libraries(ragon-glm53-two-stage-check PRIVATE ragon_core)
# One prompt in pieces of several sizes through a stage: equal bits, and the stage's reading speed (needs a checkpoint).
add_executable(ragon-glm53-piece-check tests/glm53_piece_check.cu)
target_include_directories(ragon-glm53-piece-check PRIVATE tests)
target_link_libraries(ragon-glm53-piece-check PRIVATE ragon_core)
# Milestone 1 of the advisor: GLM-5.3-Flash over two stage processes joined by the link, greedy text.
if(TARGET ragon_pair)
  add_executable(ragon-glm53-pair tools/ragon_glm53_pair.cpp src/advisor/glm53_stage.cu)
  if(WIN32)
    target_sources(ragon-glm53-pair PRIVATE tools/glm53_pair_memory_windows.cpp)
    target_link_libraries(ragon-glm53-pair PRIVATE psapi)
  else()
    target_sources(ragon-glm53-pair PRIVATE tools/glm53_pair_memory_host.cpp src/serve/host_memory.cpp)
  endif()
  target_link_libraries(ragon-glm53-pair PRIVATE ragon_pair ragon_core ragon_tokenizer)
  add_test(NAME glm53_pair_unknown_option COMMAND ragon-glm53-pair --linear reference)
  set_tests_properties(glm53_pair_unknown_option PROPERTIES PASS_REGULAR_EXPRESSION "unknown option --linear")
  # The matrices' form without --weights is bf16, in the help and in what a stage plans; w8 is had by name. No GPU: the
  # preflight stops before the device (it needs 10 GiB of free host memory, as any stage does).
  add_test(NAME glm53_pair_help COMMAND ragon-glm53-pair --help)
  set_tests_properties(glm53_pair_help PROPERTIES PASS_REGULAR_EXPRESSION "default bf16")
  set(preflight ragon-glm53-pair --ckpt ${CMAKE_CURRENT_BINARY_DIR}/glm53_tiny_ckpt/good --stage 1 --layers 3-4
      --stage-cuts 3 --listen 127.0.0.1:1 --link-key none --link-peers none --preflight-only)
  add_test(NAME glm53_pair_weights_default COMMAND ${preflight})
  add_test(NAME glm53_pair_weights_w8 COMMAND ${preflight} --weights w8)
  set_tests_properties(glm53_pair_weights_default PROPERTIES PASS_REGULAR_EXPRESSION "plans .* bf16 weights")
  set_tests_properties(glm53_pair_weights_w8 PROPERTIES PASS_REGULAR_EXPRESSION "plans .* w8 weights")
  set_tests_properties(glm53_pair_weights_default glm53_pair_weights_w8 PROPERTIES FIXTURES_REQUIRED glm53_tiny_ckpt
                       ENVIRONMENT "RAGON_ADVISOR_WINDOWS_PAIR=1;CUDA_VISIBLE_DEVICES=;HIP_VISIBLE_DEVICES=")
  # Context reuse on the real kernels: resumed against uncached on the synthetic checkpoint (needs it; not a ctest).
  add_executable(ragon-glm53-reuse-check tests/glm53_reuse_check.cu src/advisor/glm53_stage.cu)
  target_link_libraries(ragon-glm53-reuse-check PRIVATE ragon_pair ragon_core)
  if(NOT WIN32 AND NOT RAGON_BACKEND STREQUAL "hip")  # each device call of a restore or a store fails once (GNU ld only)
    target_compile_definitions(ragon-glm53-reuse-check PRIVATE RAGON_FAIL_DEVICE_CALLS)
    target_link_options(ragon-glm53-reuse-check PRIVATE -Wl,--wrap=cudaMemcpy,--wrap=cudaMemcpyAsync
                        -Wl,--wrap=cudaMemcpy2DAsync,--wrap=cudaDeviceSynchronize,--wrap=cudaGetLastError
                        -Wl,--wrap=cudaLaunchKernelExC)
  endif()
  # Greedy only: an option the tool does not read (a sampling one) is refused before anything loads.
  add_test(NAME glm53_pair_options COMMAND ragon-glm53-pair --stage 0 --temperature 0.7)
  set_tests_properties(glm53_pair_options PROPERTIES PASS_REGULAR_EXPRESSION "unknown option --temperature")
  # ... and exits non-zero (a pass regular expression alone ignores the exit status).
  add_test(NAME glm53_pair_options_exit COMMAND ragon-glm53-pair --stage 0 --temperature 0.7)
  set_tests_properties(glm53_pair_options_exit PROPERTIES WILL_FAIL TRUE)
  # Speculation against the plain greedy run on the synthetic checkpoint with its draft layer (synth_ckpt.py --mtp).
  add_executable(ragon-glm53-draft-check tests/glm53_draft_check.cu src/advisor/glm53_stage.cu)
  target_include_directories(ragon-glm53-draft-check PRIVATE src)
  target_link_libraries(ragon-glm53-draft-check PRIVATE ragon_pair ragon_core)
  # Several questions at once against each one alone, both stages on one GPU (the same checkpoint; not a ctest).
  add_executable(ragon-glm53-together-check tests/glm53_together_check.cu src/advisor/glm53_stage.cu)
  target_include_directories(ragon-glm53-together-check PRIVATE src)
  target_link_libraries(ragon-glm53-together-check PRIVATE ragon_pair ragon_core)
  # The stage's memory plan and admission, weight-free: scratch, an OPEN that fails midway, load slots, logits.
  add_executable(ragon-glm53-admission-tests tests/glm53_admission_tests.cu src/advisor/glm53_stage.cu)
  target_include_directories(ragon-glm53-admission-tests PRIVATE src)
  target_link_libraries(ragon-glm53-admission-tests PRIVATE ragon_pair ragon_core)
  add_test(NAME glm53_admission COMMAND ragon-glm53-admission-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53)
  set_tests_properties(glm53_admission PROPERTIES SKIP_RETURN_CODE 77)
  # The same program told how much memory is free: too little is a skip before the GPU is touched, and with enough an
  # OPEN that gets none is a failure.
  foreach(case short refused)
    add_test(NAME glm53_admission_${case} COMMAND ${CMAKE_COMMAND} -DCASE=${case} -P
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53_admission_memory.cmake $<TARGET_FILE:ragon-glm53-admission-tests>
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53)
  endforeach()
  set_tests_properties(glm53_admission_short PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=;HIP_VISIBLE_DEVICES=")
  add_test(NAME glm53_pair_starts COMMAND ragon-glm53-admission-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53 plan)
  set_tests_properties(glm53_pair_starts PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=;HIP_VISIBLE_DEVICES=")
  # The program's device calls can fail by count as out of memory (tests/device_faults.hpp; GNU ld only).
  function(ragon_device_faults program)
    if(NOT WIN32 AND NOT RAGON_BACKEND STREQUAL "hip")
      target_compile_definitions(${program} PRIVATE RAGON_FAIL_DEVICE_CALLS)
      target_link_options(${program} PRIVATE -Wl,--wrap=cudaMemcpy,--wrap=cudaMemcpyAsync,--wrap=cudaMemcpy2DAsync
                          -Wl,--wrap=cudaMemsetAsync,--wrap=cudaDeviceSynchronize,--wrap=cudaGetLastError
                          -Wl,--wrap=cudaLaunchKernelExC,--wrap=cudaStreamSynchronize)
    endif()
  endfunction()
  # The synthetic checkpoint of one layer and the draft layer in the real shapes (0.8 GB).
  set(glm53_drafts ${CMAKE_CURRENT_BINARY_DIR}/glm53_draft_ckpt)
  add_test(NAME glm53_draft_ckpt COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/synth_ckpt.py
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm53/config.json ${glm53_drafts} --mtp --small)
  set_tests_properties(glm53_draft_ckpt PROPERTIES FIXTURES_SETUP glm53_draft_ckpt)
  if(NOT WIN32 AND NOT RAGON_BACKEND STREQUAL "hip")  # A device call without memory ends one request, not two.
    add_executable(ragon-glm53-request-memory-tests tests/glm53_request_memory_tests.cu src/advisor/glm53_stage.cu)
    target_include_directories(ragon-glm53-request-memory-tests PRIVATE src)
    target_link_libraries(ragon-glm53-request-memory-tests PRIVATE ragon_pair ragon_core)
    ragon_device_faults(ragon-glm53-request-memory-tests)
    add_test(NAME glm53_request_memory COMMAND ragon-glm53-request-memory-tests ${glm53_drafts})
    set_tests_properties(glm53_request_memory PROPERTIES FIXTURES_REQUIRED glm53_draft_ckpt)
  endif()
endif()
add_executable(ragon-tree-tests tests/tree_tests.cu)
target_link_libraries(ragon-tree-tests PRIVATE ragon_core)
add_test(NAME tree COMMAND ragon-tree-tests)
add_executable(ragon-mk-tests tests/mk_tests.cu)
target_link_libraries(ragon-mk-tests PRIVATE ragon_core)
add_test(NAME megakernel COMMAND ragon-mk-tests)
add_executable(ragon-paged-tests tests/paged_tests.cu)
target_link_libraries(ragon-paged-tests PRIVATE ragon_core)

add_test(NAME paged COMMAND ragon-paged-tests)
add_test(NAME paged_head_major COMMAND ragon-paged-tests head-major)
add_executable(ragon-kvq8-tests tests/kvq8_tests.cu)
target_link_libraries(ragon-kvq8-tests PRIVATE ragon_core)
add_test(NAME kvq8 COMMAND ragon-kvq8-tests)
add_executable(ragon-attention-rows-tests tests/attention_rows_tests.cu)  # also the HIP build's (BACKEND §7)
target_link_libraries(ragon-attention-rows-tests PRIVATE ragon_core)
add_test(NAME attention_rows COMMAND ragon-attention-rows-tests)
add_executable(ragon-topk-tests tests/topk_tests.cu)  # also the HIP build's (BACKEND §7)
target_link_libraries(ragon-topk-tests PRIVATE ragon_core)
add_test(NAME topk COMMAND ragon-topk-tests)
add_executable(ragon-w0-tests tests/w0_tests.cu)  # also the HIP build's (BACKEND §7)
target_link_libraries(ragon-w0-tests PRIVATE ragon_core)
add_test(NAME w0 COMMAND ragon-w0-tests)
add_executable(ragon-memset-order-tests tests/memset_order_tests.cu)  # also the HIP build's (BACKEND §7)
target_link_libraries(ragon-memset-order-tests PRIVATE ragon_core)
add_test(NAME memset_order COMMAND ragon-memset-order-tests)
add_executable(ragon-stream-tests tests/stream_tests.cu)
target_link_libraries(ragon-stream-tests PRIVATE ragon_core CUDA::cuda_driver)
add_test(NAME stream COMMAND ragon-stream-tests)
add_executable(ragon-prefill-tests tests/prefill_tests.cu)
target_link_libraries(ragon-prefill-tests PRIVATE ragon_core)
add_test(NAME prefill COMMAND ragon-prefill-tests)
add_executable(ragon-safetensors-tests tests/safetensors_tests.cpp)  # host only: the loader (also the HIP build's)
target_link_libraries(ragon-safetensors-tests PRIVATE ragon_core)
add_test(NAME safetensors COMMAND ragon-safetensors-tests)
# ragon-tensor-hash DIR: every tensor's dtype, shape, size and SHA-256 through the loader (copied checkpoints compared).
add_executable(ragon-tensor-hash tools/ragon_tensor_hash.cpp)
target_link_libraries(ragon-tensor-hash PRIVATE ragon_core)
add_test(NAME tensor_hash_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/tensor_hash_cli.py
         $<TARGET_FILE:ragon-tensor-hash>)
add_executable(ragon-sampling-tests tests/sampling_tests.cpp)
target_link_libraries(ragon-sampling-tests PRIVATE ragon_core)
add_test(NAME sampling COMMAND ragon-sampling-tests)
add_executable(ragon-vision-tests tests/vision_tests.cu)
target_link_libraries(ragon-vision-tests PRIVATE ragon_core)
add_test(NAME vision COMMAND ragon-vision-tests)
add_executable(ragon-kv-pool-tests tests/kv_pool_tests.cpp)
target_link_libraries(ragon-kv-pool-tests PRIVATE ragon_core)
add_test(NAME kv_pool COMMAND ragon-kv-pool-tests)
add_executable(ragon-prefix-kv-tests tests/prefix_kv_tests.cpp)
target_link_libraries(ragon-prefix-kv-tests PRIVATE ragon_core)
add_executable(ragon-lora-tests tests/lora_tests.cpp)
target_link_libraries(ragon-lora-tests PRIVATE ragon_core)
add_test(NAME lora COMMAND ragon-lora-tests)
add_executable(ragon-lora-kernel-tests tests/lora_kernel_tests.cu)
target_link_libraries(ragon-lora-kernel-tests PRIVATE ragon_core)
add_test(NAME lora_kernels COMMAND ragon-lora-kernel-tests)

add_executable(ragon-api-tests tests/api_tests.cpp)
target_link_libraries(ragon-api-tests PRIVATE ragon_api)
add_executable(ragon-vision-input-tests tests/vision_input_tests.cpp)
target_link_libraries(ragon-vision-input-tests PRIVATE ragon_api)
add_test(NAME vision_input COMMAND ragon-vision-input-tests)
# Requests whose pictures wait for room, on ragon-serve's own handler text (tests/route_text.py) and the built-in HTTP front.
set(route ${CMAKE_CURRENT_BINARY_DIR}/image_wait_text)
add_custom_command(OUTPUT ${route}/handler_parts.hpp ${route}/generate_responses.hpp ${route}/image_wait.hpp
                   COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py ${CMAKE_CURRENT_SOURCE_DIR}/src ${route}
                   DEPENDS tests/route_text.py src/serve/main.cpp src/serve/image_input.hpp VERBATIM)
add_executable(ragon-image-wait-tests tests/image_wait_tests.cpp src/serve/mini_http.cpp src/link/port.cpp ${route}/handler_parts.hpp
               ${route}/generate_responses.hpp ${route}/image_wait.hpp)
target_include_directories(ragon-image-wait-tests PRIVATE ${route})
target_compile_definitions(ragon-image-wait-tests PRIVATE RAGON_MINI_HTTP=1)
target_link_libraries(ragon-image-wait-tests PRIVATE ragon_api Threads::Threads)
add_test(NAME image_wait COMMAND ragon-image-wait-tests)
add_test(NAME api COMMAND ragon-api-tests)
add_executable(ragon-admission-tests tests/admission_tests.cpp)
target_link_libraries(ragon-admission-tests PRIVATE ragon_api)
add_test(NAME admission COMMAND ragon-admission-tests)

# Structured output: the grammar library (cmake/grammar.cmake), the same block the HIP build includes above.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/grammar.cmake)

# The real model against the pinned references (tests/validate/pinned.json); GB10 runs it on the box the manifest names.
add_test(NAME validate_gb10 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/validate/validate.py
         --platform gb10 --build ${CMAKE_BINARY_DIR})
set_tests_properties(validate_gb10 PROPERTIES LABELS validate)
add_custom_target(validate COMMAND ${CMAKE_CTEST_COMMAND} -L validate --output-on-failure USES_TERMINAL)
add_dependencies(validate ragon-run)
if(TARGET ragon-serve)
  # Each file starts the built server on a generated checkpoint. None is gated on a build option: a server built
  # without RAGON_GRAMMAR fails tiny_structured. One at a time: they share the GPU, and tiny_memory_gate moves the
  # host's available memory.
  foreach(t tiny_chat tiny_chat_fields tiny_structured tiny_context_limit tiny_sessions tiny_memory_gate tiny_request_span
            tiny_http tiny_fairness tiny_prefix_store tiny_kv_fp8 tiny_paged_flat tiny_beside)
    add_test(NAME ${t} COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
             ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/${t}.py)
    set_tests_properties(${t} PROPERTIES LABELS validate TIMEOUT 120 RUN_SERIAL TRUE)
  endforeach()
  add_dependencies(validate ragon-serve)
  add_test(NAME tiny_kv_pool COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_kv_pool.py)
  set_tests_properties(tiny_kv_pool PROPERTIES LABELS validate TIMEOUT 240 RUN_SERIAL TRUE)
  add_test(NAME tiny_drafter COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_drafter.py)
  set_tests_properties(tiny_drafter PROPERTIES LABELS validate TIMEOUT 300)
  add_test(NAME tiny_tokenizer COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           RAGON_TOKENIZE_BIN=$<TARGET_FILE:ragon-tokenize> RAGON_TEMPLATE_BIN=$<TARGET_FILE:ragon-template>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_tokenizer.py)
  set_tests_properties(tiny_tokenizer PROPERTIES LABELS validate TIMEOUT 120)
  add_dependencies(validate ragon-tokenize ragon-template)
  # Preloaded into the server: names the kernels it launches, and can fail one graph capture.
  add_library(ragon-cuda-watch SHARED tests/cuda_watch.cpp)
  target_include_directories(ragon-cuda-watch PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(ragon-cuda-watch PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(validate ragon-cuda-watch)
  add_test(NAME tiny_flags COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           RAGON_CUDA_WATCH=$<TARGET_FILE:ragon-cuda-watch>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_flags.py)
  add_test(NAME tiny_ragon_run COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           RAGON_RUN_BIN=$<TARGET_FILE:ragon-run>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_ragon_run.py)
  # A case that pytest skips proves nothing: the test fails with it.
  set_tests_properties(tiny_flags tiny_ragon_run PROPERTIES LABELS validate TIMEOUT 120 RUN_SERIAL TRUE
                       FAIL_REGULAR_EXPRESSION "[0-9]+ skipped")
  # The product's program comes from the caller's RAGON_BIN. Without it no case runs, and "skipped" says so.
  add_test(NAME tiny_app_server COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           ${Python3_EXECUTABLE} -m pytest -q -rs ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_app_server.py)
  set_tests_properties(tiny_app_server PROPERTIES LABELS validate TIMEOUT 120
                       SKIP_REGULAR_EXPRESSION "not run: RAGON_BIN names no ragon program")
  add_test(NAME tiny_drafter_routes COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_drafter_routes.py)
  set_tests_properties(tiny_drafter_routes PROPERTIES LABELS validate TIMEOUT 120 RUN_SERIAL TRUE)
  add_test(NAME tiny_repetition COMMAND ${CMAKE_COMMAND} -E env RAGON_SERVE_BIN=$<TARGET_FILE:ragon-serve>
           ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_repetition.py)
  set_tests_properties(tiny_repetition PROPERTIES LABELS validate TIMEOUT 120 RUN_SERIAL TRUE)
endif()
else()
  # A warning, not a note: on a GPU box this means nvcc is not on PATH and no engine binary is built.
  message(WARNING "No CUDA compiler: only the host-only check tests are built (nvcc on PATH, or CMAKE_CUDA_COMPILER, builds the engine)")
  if(TARGET ragon_tokenizer)  # the grammar library's tests, on the API layer without the engine
    add_library(ragon_api STATIC src/serve/api.cpp src/core/sampling.cpp)
    target_compile_definitions(ragon_api PUBLIC RAGON_API_HOST_ONLY)
    target_link_libraries(ragon_api PUBLIC ragon_tokenizer)
    add_executable(ragon-api-tests tests/api_tests.cpp src/serve/host_memory.cpp)
    target_link_libraries(ragon-api-tests PRIVATE ragon_api)
    add_test(NAME api COMMAND ragon-api-tests)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vision_input_host.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/grammar.cmake)
  endif()
endif()  # CMAKE_CUDA_COMPILER
# Every test that is not a validate test is a check test. `check` builds every program first: the tests run tools and
# stand-ins too, whatever their names (tests/check_programs.py).
get_property(_ragon_tests DIRECTORY PROPERTY TESTS)
foreach(t IN LISTS _ragon_tests)
  get_test_property(${t} LABELS _labels)
  if(NOT _labels)
    set_tests_properties(${t} PROPERTIES LABELS check)
  endif()
endforeach()
get_property(_ragon_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(t IN LISTS _ragon_targets)
  get_target_property(_type ${t} TYPE)
  if(_type STREQUAL "EXECUTABLE")
    add_dependencies(check ${t})
  endif()
endforeach()
