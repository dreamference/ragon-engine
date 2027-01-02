# The Metal backend (BACKEND §8, METAL spec, first lane): Objective-C++ host, MSL kernels compiled when the device
# opens (the Mac build needs the Command Line Tools only, no Xcode). Included from the top-level CMakeLists when
# RAGON_BACKEND=metal; none of the CUDA targets are defined in that configuration.
if(NOT APPLE)
  message(FATAL_ERROR "RAGON_BACKEND=metal builds on macOS only")
endif()
enable_language(OBJCXX)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

# kernels.metal and the vision tower's vision.metal each become a C string in a generated header (a raw literal, split
# below the compiler's length limit).
set(_metal_hdr)
foreach(_pair kernels:kMetalKernelsSource vision:kMetalVisionSource)
  string(REPLACE ":" ";" _pair ${_pair})
  list(GET _pair 0 _name)
  list(GET _pair 1 _symbol)
  set(_src ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/metal/${_name}.metal)
  set(_hdr ${CMAKE_CURRENT_BINARY_DIR}/generated/metal_${_name}_src.h)
  add_custom_command(
    OUTPUT ${_hdr}
    COMMAND ${CMAKE_COMMAND} -DIN=${_src} -DOUT=${_hdr} -DNAME=${_symbol}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/metal/embed_source.cmake
    DEPENDS ${_src} ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/metal/embed_source.cmake
    COMMENT "Embedding ${_name}.metal")
  list(APPEND _metal_hdr ${_hdr})
endforeach()

add_library(ragon_metal STATIC
  src/backend/metal/device.mm
  src/backend/metal/model.mm
  src/backend/metal/vision.mm
  src/backend/metal/vision_weights.cpp
  src/core/safetensors.cpp
  src/backend/metal/stage_ranges.cpp
  src/backend/metal/stage_buffers.mm
  src/backend/metal/flash_next.mm
  src/backend/metal/flash_next_moe.mm
  src/backend/metal/flash_next_sparse.mm
  src/backend/metal/flash_next_stage.mm
  src/backend/metal/flash_next_table.mm
  src/backend/metal/ane_plan.cpp
  src/backend/metal/ane_ffn.mm
  src/core/accept.cpp
  src/core/lookup.cpp
  src/core/tree.cpp
  ${_metal_hdr})
target_include_directories(ragon_metal PUBLIC src ${CMAKE_CURRENT_BINARY_DIR}/generated)
# core/tree and core/lookup are shared with the CUDA engine: they see the Metal interface types (backend/backend.hpp)
target_compile_definitions(ragon_metal PUBLIC RAGON_BACKEND_METAL)
target_compile_features(ragon_metal PUBLIC cxx_std_20)
target_compile_options(ragon_metal PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon_metal PUBLIC "-framework Metal" "-framework Foundation" "-framework IOSurface")
target_link_libraries(ragon_metal PRIVATE nlohmann_json::nlohmann_json)

add_executable(ragon-metal-run tools/metal/ragon_metal_run.mm)
target_compile_options(ragon-metal-run PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(ragon-metal-run PRIVATE ragon_metal)

# ragon-serve on Metal (src/serve/metal_serve.mm): the serve's HTTP API layer (serve/api.cpp, built without the CUDA
# engine: RAGON_API_HOST_ONLY), the tokenizer and the sampler, over ragon_metal. Needs nlohmann_json, PCRE2 and ICU
# (Homebrew: nlohmann-json, pcre2, icu4c; put the icu4c prefix on CMAKE_PREFIX_PATH).
find_package(nlohmann_json 3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
find_package(ICU REQUIRED COMPONENTS uc)
add_library(ragon_api_host STATIC
  src/serve/api.cpp
  src/core/sampling.cpp
  src/tokenizer/tokenizer.cpp
  src/tokenizer/chat_template.cpp)
target_compile_features(ragon_api_host PUBLIC cxx_std_20)
target_compile_definitions(ragon_api_host PUBLIC RAGON_API_HOST_ONLY)
target_include_directories(ragon_api_host PUBLIC src)
target_link_libraries(ragon_api_host PUBLIC PkgConfig::PCRE2 ICU::uc nlohmann_json::nlohmann_json)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/images.cmake)
add_executable(ragon-serve src/serve/metal_serve.mm src/serve/session_store.cpp src/serve/host_memory.cpp
               src/serve/request_span.cpp src/link/port.cpp)
target_compile_options(ragon-serve PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-serve PRIVATE ragon_metal ragon_api_host ragon_images)

# Structured output (cmake/grammar.cmake, included after this file): ON here, because the Mac build has no image
# script to pass it; -DRAGON_GRAMMAR=OFF builds without it. ragon_api_host is this build's tokenizer and API
# library, under the names the grammar block links.
set(RAGON_GRAMMAR ON CACHE BOOL "Build the grammar library (structured output) against the XGrammar prebuilt")
find_package(Threads REQUIRED)
add_library(ragon_tokenizer ALIAS ragon_api_host)
add_library(ragon_api ALIAS ragon_api_host)

# The tokenizer tool (token ids of a text), to check the Mac's tokenization against the CUDA build's.
add_executable(ragon-tokenize tools/ragon_tokenize.cpp)
target_link_libraries(ragon-tokenize PRIVATE ragon_api_host)

# The kernels whose correctness depends on the GPU generation (tensor-op tile layout, per-pipeline thread limits)
# against CPU references on synthetic inputs; needs a Metal device, no model.
enable_testing()
find_package(Python3 3.11 COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
  set(Python3_EXECUTABLE python3)
endif()
add_executable(ragon-metal-kernel-tests tests/metal_kernel_tests.mm)
target_compile_options(ragon-metal-kernel-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-metal-kernel-tests PRIVATE ragon_metal)
add_test(NAME metal_kernels COMMAND ragon-metal-kernel-tests)
# Equal prompts give equal bits from load to load (made weights; a stalled GPU wait ends at the limit).
add_executable(ragon-metal-equal-prompts-tests tests/metal_equal_prompts_tests.mm)
target_compile_options(ragon-metal-equal-prompts-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-metal-equal-prompts-tests PRIVATE ragon_metal)
add_test(NAME metal_equal_prompts COMMAND ragon-metal-equal-prompts-tests)
set_tests_properties(metal_equal_prompts PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
# The chat fields of a client adapter on the built server, with a drafter and without one.
# An attention-only checkpoint must start with exactly the slots planned from its config.
add_test(NAME metal_start_plan_native COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_start_plan_test.py
         $<TARGET_FILE:ragon-serve> --metal)
set_tests_properties(metal_start_plan_native PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
# Pictures on every route, on a made model whose answer tells a red one from a blue one.
add_test(NAME metal_pictures COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_pictures_test.py
         $<TARGET_FILE:ragon-serve> --metal)
set_tests_properties(metal_pictures PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
add_test(NAME metal_chat_fields COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_chat_fields_test.py
         $<TARGET_FILE:ragon-serve> $<$<BOOL:${RAGON_GRAMMAR}>:--grammar>)
set_tests_properties(metal_chat_fields PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE)
# The memory of large requests goes back to macOS, and the second start that this takes keeps what the first was given.
add_test(NAME metal_freed_memory COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_freed_memory_test.py
         $<TARGET_FILE:ragon-serve>)
set_tests_properties(metal_freed_memory PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE)
add_executable(ragon-session-start-tests tests/session_start_tests.cpp)  # host only: where a request starts (reopen)
target_include_directories(ragon-session-start-tests PRIVATE src)
add_test(NAME session_start COMMAND ragon-session-start-tests)
add_executable(ragon-cache-break-tests tests/cache_break_tests.cpp)  # host only: the log line of a lost prompt cache
target_include_directories(ragon-cache-break-tests PRIVATE src)
target_link_libraries(ragon-cache-break-tests PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(ragon-cache-break-tests PRIVATE cxx_std_20)
add_test(NAME cache_break COMMAND ragon-cache-break-tests)
add_executable(ragon-session-store-tests tests/session_store_tests.cpp src/serve/session_store.cpp)  # host only: the drive tier of reopen
target_include_directories(ragon-session-store-tests PRIVATE src)
add_test(NAME session_store COMMAND ragon-session-store-tests)
add_executable(ragon-metal-projection-tests tests/metal_projection_tests.cpp)  # host only: the projection format
target_include_directories(ragon-metal-projection-tests PRIVATE src)
add_test(NAME metal_projection COMMAND ragon-metal-projection-tests)
add_executable(ragon-metal-gpu-support-tests tests/metal_gpu_support_tests.cpp)  # host only: which GPUs serve, with which defaults
target_include_directories(ragon-metal-gpu-support-tests PRIVATE src)
add_test(NAME metal_gpu_support COMMAND ragon-metal-gpu-support-tests)
add_executable(ragon-metal-compare-tests tests/metal_compare_tests.cpp)  # host only: how the kernel tests judge an output
add_test(NAME metal_compare COMMAND ragon-metal-compare-tests)
# host only: drafting, acceptance and structured output's walks (core), as the CUDA build's spec test
add_executable(ragon-spec-tests tests/spec_tests.cpp)
target_link_libraries(ragon-spec-tests PRIVATE ragon_metal ragon_api_host)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec_text.cmake)
add_spec_text(ragon-spec-tests spec_sampling.hpp)
add_test(NAME spec COMMAND ragon-spec-tests)
add_executable(ragon-choices-tests tests/choices_tests.cpp)  # host only: choice seeds, logprobs shapes, usage over n
target_link_libraries(ragon-choices-tests PRIVATE ragon_api_host)
add_test(NAME choices COMMAND ragon-choices-tests)
# Neural Engine slice: the plan (int8 weights, blob, MIL text) is plain C++ and tested without an ANE or a model.
add_executable(ragon-metal-ane-plan-tests tests/metal_ane_plan_tests.cpp)
target_include_directories(ragon-metal-ane-plan-tests PRIVATE src)
target_link_libraries(ragon-metal-ane-plan-tests PRIVATE ragon_metal)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vision_input_host.cmake)
# The memory plan (slot bytes from the model's shape, macOS's available memory, the start and request refusals): host
# arithmetic, no GPU.
add_executable(ragon-metal-plan-tests tests/metal_plan_tests.cpp src/serve/host_memory.cpp)
target_compile_features(ragon-metal-plan-tests PRIVATE cxx_std_20)
target_include_directories(ragon-metal-plan-tests PRIVATE src)
add_test(NAME metal_plan COMMAND ragon-metal-plan-tests)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/metal_vision_weights_test.cmake)
# The vision tower's kernels and the tower on made weights against a plain host reference; needs a Metal device, no model.
add_executable(ragon-metal-vision-tests tests/metal_vision_tests.mm)
target_compile_options(ragon-metal-vision-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-metal-vision-tests PRIVATE ragon_metal nlohmann_json::nlohmann_json)
add_test(NAME metal_vision COMMAND ragon-metal-vision-tests)
# Pictures in the text model, on made weights; needs a Metal device, no model.
add_executable(ragon-metal-picture-rows-tests tests/metal_picture_rows_tests.mm)
target_compile_options(ragon-metal-picture-rows-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-metal-picture-rows-tests PRIVATE ragon_metal nlohmann_json::nlohmann_json)
add_test(NAME metal_picture_rows COMMAND ragon-metal-picture-rows-tests)
# The server's engine over them (tests/metal_serve_pictures_tests.cpp; over the stand-in model on every host).
add_executable(ragon-metal-serve-pictures-tests tests/metal_serve_pictures_tests.cpp src/serve/session_store.cpp
               src/serve/host_memory.cpp src/serve/request_span.cpp src/link/port.cpp)
target_compile_definitions(ragon-metal-serve-pictures-tests PRIVATE
  METAL_SERVE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/serve/metal_serve.mm")
target_compile_options(ragon-metal-serve-pictures-tests PRIVATE -xobjective-c++ -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon-metal-serve-pictures-tests PRIVATE ragon_metal ragon_api_host ragon_images)
add_test(NAME metal_serve_pictures COMMAND ragon-metal-serve-pictures-tests)
add_test(NAME metal_repeated_ring COMMAND ragon-metal-serve-pictures-tests --repeated-ring)
# Whether a stage of the three-Mac advisor chain may load, from the shard headers: host only, no GPU.
add_executable(ragon-mac-stage-tests tests/mac_stage_tests.cpp src/advisor/mac_stage.cpp)
target_compile_features(ragon-mac-stage-tests PRIVATE cxx_std_20)
target_include_directories(ragon-mac-stage-tests PRIVATE src)
target_link_libraries(ragon-mac-stage-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME mac_stage COMMAND ragon-mac-stage-tests)
# Its loader: the planned ranges, the copies and the table's windows on small files (host only, no GPU), and the same
# through Metal.
add_library(ragon_mac_stage STATIC src/advisor/mac_stage.cpp src/advisor/mac_stage_load.cpp
            src/advisor/mac_stage_run.cpp src/advisor/mac_stage_model.cpp src/advisor/mac_stage_metal.mm
            src/serve/host_memory.cpp)
target_compile_options(ragon_mac_stage PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ragon_mac_stage PUBLIC ragon_metal ragon_stage_model nlohmann_json::nlohmann_json Threads::Threads)
add_executable(ragon-mac-stage-load-tests tests/mac_stage_load_tests.cpp)
target_link_libraries(ragon-mac-stage-load-tests PRIVATE ragon_mac_stage)
add_test(NAME mac_stage_load COMMAND ragon-mac-stage-load-tests)
add_executable(ragon-metal-stage-tests tests/metal_stage_tests.mm)
target_compile_options(ragon-metal-stage-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_include_directories(ragon-metal-stage-tests PRIVATE tests)
target_link_libraries(ragon-metal-stage-tests PRIVATE ragon_mac_stage)
add_test(NAME metal_stage COMMAND ragon-metal-stage-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
# One stage on one Mac: load its ranges and run its first projection (off unless RAGON_ADVISOR_MAC_CHAIN=1). Its test
# runs the command on the CPU, then the built program with the switch on and off, once with the test's own memory
# reading (ragon-mac-stage-own-memory) and once as shipped, which a Mac short of memory may refuse.
# `ragon-mac-stage-command-tests ./ragon-mac-stage DIR STAGE` proves a stage of the real checkpoint.
add_executable(ragon-mac-stage tools/ragon_mac_stage.cpp tools/glm53_pair_memory_host.cpp)
target_link_libraries(ragon-mac-stage PRIVATE ragon_mac_stage)
add_executable(ragon-mac-stage-own-memory tools/ragon_mac_stage.cpp tests/advisor_fixture/stage_memory.cpp)
target_link_libraries(ragon-mac-stage-own-memory PRIVATE ragon_mac_stage)
# The three stages of the real checkpoint one after the other on one Mac, by hand: what the chain's answers must equal.
add_executable(ragon-mac-stage-turn tests/mac_stage_turn_cli.cpp tools/glm53_pair_memory_host.cpp)
target_include_directories(ragon-mac-stage-turn PRIVATE tests)
target_link_libraries(ragon-mac-stage-turn PRIVATE ragon_mac_stage)
add_executable(ragon-mac-stage-command-tests tests/mac_stage_command_tests.cpp)
target_link_libraries(ragon-mac-stage-command-tests PRIVATE ragon_mac_stage)
add_test(NAME mac_stage_command COMMAND ragon-mac-stage-command-tests)
add_executable(ragon-mac-stage-model-tests tests/mac_stage_model_tests.cpp)
target_include_directories(ragon-mac-stage-model-tests PRIVATE tests)
target_link_libraries(ragon-mac-stage-model-tests PRIVATE ragon_mac_stage)
add_test(NAME mac_stage_model COMMAND ragon-mac-stage-model-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
add_test(NAME mac_stage_command_built COMMAND ragon-mac-stage-command-tests
         $<TARGET_FILE:ragon-mac-stage-own-memory> $<TARGET_FILE:ragon-mac-stage>)
# The chain's DeltaNet block: the CPU reference against the published model code's values (host only), and the Metal
# operators against the reference. A checkpoint's directory as a second argument adds layer 0's own weights to both.
add_executable(ragon-flash-next-tests tests/flash_next_tests.cpp)
target_compile_features(ragon-flash-next-tests PRIVATE cxx_std_20)
target_include_directories(ragon-flash-next-tests PRIVATE src tests)
target_link_libraries(ragon-flash-next-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME flash_next COMMAND ragon-flash-next-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
add_executable(ragon-flash-next-layer-tests tests/flash_next_layer_tests.cpp)
target_compile_features(ragon-flash-next-layer-tests PRIVATE cxx_std_20)
target_include_directories(ragon-flash-next-layer-tests PRIVATE src tests)
target_link_libraries(ragon-flash-next-layer-tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME flash_next_layers COMMAND ragon-flash-next-layer-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
add_executable(ragon-metal-flash-next-tests tests/metal_flash_next_tests.mm)
target_compile_options(ragon-metal-flash-next-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_include_directories(ragon-metal-flash-next-tests PRIVATE tests)
target_link_libraries(ragon-metal-flash-next-tests PRIVATE ragon_metal nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME metal_flash_next COMMAND ragon-metal-flash-next-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
add_executable(ragon-metal-flash-next-layer-tests tests/metal_flash_next_layer_tests.mm)
target_compile_options(ragon-metal-flash-next-layer-tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
target_include_directories(ragon-metal-flash-next-layer-tests PRIVATE tests)
target_link_libraries(ragon-metal-flash-next-layer-tests PRIVATE ragon_metal nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME metal_flash_next_layers COMMAND ragon-metal-flash-next-layer-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)

# The serving gate's quick check (bench/gate/gate_test.py: the pass rule, the ballast's arithmetic, macOS's memory
# readings), the same test the CUDA build runs; no GPU, no weights.
add_test(NAME serving_gate COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/gate/gate_test.py)
