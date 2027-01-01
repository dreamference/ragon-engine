# The core needs the prefix KV tree even when the optional encrypted stage link is unavailable.
add_library(ragon_prefix_kv STATIC src/core/prefix_kv.cpp)
target_include_directories(ragon_prefix_kv PUBLIC src)
target_compile_features(ragon_prefix_kv PUBLIC cxx_std_20)
# So does a Mac's stage of the chain need the interface of a stage's model, and what every stage's program writes through.
find_package(Threads REQUIRED)
add_library(ragon_stage_model STATIC src/advisor/stage_model.cpp src/advisor/stage_output.cpp src/advisor/stream_limits.cpp)
target_link_libraries(ragon_stage_model PUBLIC ragon_prefix_kv Threads::Threads)

# The CPU tests of the advisor and its link, and the GPU ones where the build has a GPU compiler. Those that something
# keeps out of this build are still in CTest, as Skipped, so that nobody reads a green run as complete; a build that never
# runs CTest names them when its configuration ends. tests/advisor_tests_named.py keeps the list whole.
set(_advisor_tests advisor_admission advisor_packed_load advisor_packed_ops advisor_packed_scripts advisor_pair
    advisor_pair_night advisor_pair_switch link_cable link_certificate link_probe_cli stage_link_service
    ragon-packed-chain-tests ragon-packed-half-tests ragon-packed-half-tests-long shared_memory_probe windows_memory)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND _advisor_tests advisor_pair_recovery)
endif()
if(RAGON_BACKEND STREQUAL "hip" OR CMAKE_CUDA_COMPILER)
  list(APPEND _advisor_tests advisor_packed_gpu advisor_packed_stderr ragon-packed-chain-gpu-tests ragon-packed-half-gpu-tests
       ragon-packed-half-gpu-tests-long)
endif()
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$")
  list(APPEND _advisor_tests advisor_packed_chat advisor_pair_cli advisor_pair_numeric_options link link_cable_verbs link_temp_dir
       stage_descriptors)
  if(NOT RAGON_BACKEND STREQUAL "hip")
    list(APPEND _advisor_tests mac_stage_chain mac_stage_chain_cli mac_stage_link_startup)
  endif()
endif()
if(RAGON_BACKEND STREQUAL "metal")
  list(APPEND _advisor_tests mac_stage_chain_metal)
endif()
function(ragon_show_left_out_advisor_tests)
  get_property(registered DIRECTORY PROPERTY TESTS)
  list(REMOVE_ITEM _advisor_tests ${registered})
  if(_advisor_tests)
    set(needs "OpenSSL 3, nlohmann_json 3, Python 3.11, ssh-keygen, PCRE2 and ICU")
    foreach(test IN LISTS _advisor_tests)
      add_test(NAME ${test} COMMAND ${CMAKE_COMMAND} -E echo "Left out of this build. The advisor's tests need ${needs}.")
    endforeach()
    set_tests_properties(${_advisor_tests} PROPERTIES LABELS check SKIP_REGULAR_EXPRESSION "Left out of this build")
    list(JOIN _advisor_tests " " names)
    message(WARNING "Advisor tests left out of this build: ${names}\nThey need ${needs}.")
  endif()
endfunction()
cmake_language(DEFER CALL ragon_show_left_out_advisor_tests)

# A build with the CUDA compiler is a release's or the test suite's: it fails without them.
set(_link_libraries QUIET)
if(CMAKE_CUDA_COMPILER)
  set(_link_libraries REQUIRED)
endif()
find_package(OpenSSL 3 ${_link_libraries})
find_package(nlohmann_json 3 ${_link_libraries})
if(NOT OpenSSL_FOUND OR NOT nlohmann_json_FOUND)
  return()
endif()
enable_testing()
add_library(ragon_link STATIC src/link/frame.cpp src/link/secure.cpp src/link/link.cpp src/link/standin.cpp
                              src/link/check.cpp src/link/port.cpp src/link/cable.cpp)
target_include_directories(ragon_link PUBLIC src)
target_compile_features(ragon_link PUBLIC cxx_std_20)
target_link_libraries(ragon_link PUBLIC OpenSSL::SSL OpenSSL::Crypto nlohmann_json::nlohmann_json Threads::Threads)
if(WIN32)
  target_compile_definitions(ragon_link PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
  target_link_libraries(ragon_link PUBLIC ws2_32)
endif()
# The direct cable of two DGX Sparks needs libibverbs' header here (package libibverbs-dev) and its library only where
# the cable is used. Without the header the build is complete and its link stays on TLS.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckIncludeFileCXX)
  check_include_file_cxx(infiniband/verbs.h RAGON_LINK_VERBS)
  if(RAGON_LINK_VERBS)
    target_compile_definitions(ragon_link PRIVATE RAGON_LINK_VERBS)
    target_link_libraries(ragon_link PUBLIC ${CMAKE_DL_LIBS})
  else()
    message(STATUS "The stage link is built without RDMA and its test link_cable_verbs: no infiniband/verbs.h")
  endif()
endif()
add_executable(ragon-link-certificate-tests tests/link_certificate_tests.cpp)  # on Windows too
target_link_libraries(ragon-link-certificate-tests PRIVATE ragon_link)
add_test(NAME link_certificate COMMAND ragon-link-certificate-tests)
add_executable(ragon-stage-link-service-tests tests/stage_link_service_tests.cpp)
target_link_libraries(ragon-stage-link-service-tests PRIVATE ragon_link)
add_test(NAME stage_link_service COMMAND ragon-stage-link-service-tests)
set_tests_properties(stage_link_service PROPERTIES TIMEOUT 90)
add_library(ragon_pair STATIC src/advisor/admission.cpp src/advisor/pair.cpp src/advisor/pair_run.cpp
                              src/advisor/reuse.cpp)
target_link_libraries(ragon_pair PUBLIC ragon_link ragon_stage_model)
# On Windows the test asks the system; elsewhere the stand-ins of its two headers answer.
add_executable(ragon-windows-memory-tests tests/windows_memory_tests.cpp)
target_link_libraries(ragon-windows-memory-tests PRIVATE ragon_pair)
target_include_directories(ragon-windows-memory-tests BEFORE PRIVATE tests/windows_memory_fixture)
if(WIN32)
  target_link_libraries(ragon-windows-memory-tests PRIVATE psapi)
else()
  target_include_directories(ragon-windows-memory-tests PRIVATE tests/advisor_fixture/windows)
endif()
add_test(NAME windows_memory COMMAND ragon-windows-memory-tests)
add_executable(ragon-shared-memory-probe-tests tests/shared_memory_probe_tests.cpp)  # the probe's source on a stand-in device
target_compile_features(ragon-shared-memory-probe-tests PRIVATE cxx_std_20)
target_include_directories(ragon-shared-memory-probe-tests BEFORE PRIVATE tests/shared_memory_probe_fixture)
add_test(NAME shared_memory_probe COMMAND ragon-shared-memory-probe-tests)
add_library(ragon_packed_half STATIC src/advisor/packed_half.cpp)
target_link_libraries(ragon_packed_half PUBLIC ragon_pair)
add_executable(ragon-packed-load-tests tests/packed_load_tests.cpp)
target_link_libraries(ragon-packed-load-tests PRIVATE ragon_packed_half)
add_executable(ragon-packed-ops-tests tests/packed_ops_tests.cpp)
target_link_libraries(ragon-packed-ops-tests PRIVATE ragon_packed_half)
add_test(NAME advisor_packed_ops COMMAND ragon-packed-ops-tests)
add_executable(ragon-packed-half-tests tests/packed_half_tests.cpp)
target_link_libraries(ragon-packed-half-tests PRIVATE ragon_packed_half)
add_executable(ragon-packed-chain-tests tests/packed_chain_tests.cpp)
target_link_libraries(ragon-packed-chain-tests PRIVATE ragon_packed_half)
if(RAGON_BACKEND STREQUAL "hip" OR CMAKE_CUDA_COMPILER)
  set(_packed_sources tools/ragon_advisor_packed.cu tests/packed_gpu_tests.cu tests/packed_half_gpu_tests.cu
      tests/packed_chain_gpu_tests.cu tests/shared_memory_probe.cu)
  if(RAGON_BACKEND STREQUAL "hip")
    set_source_files_properties(${_packed_sources} PROPERTIES LANGUAGE HIP)
  endif()
  add_executable(ragon-advisor-packed tools/ragon_advisor_packed.cu)
  add_executable(ragon-packed-gpu-tests tests/packed_gpu_tests.cu)
  add_executable(ragon-packed-half-gpu-tests tests/packed_half_gpu_tests.cu)
  add_executable(ragon-packed-chain-gpu-tests tests/packed_chain_gpu_tests.cu)
  add_executable(ragon-shared-memory-probe tests/shared_memory_probe.cu)  # scripts/advisor_shared_memory.ps1 runs it
  foreach(target ragon-advisor-packed ragon-packed-gpu-tests ragon-packed-half-gpu-tests ragon-packed-chain-gpu-tests
          ragon-shared-memory-probe)
    target_link_libraries(${target} PRIVATE ragon_packed_half)
    if(RAGON_BACKEND STREQUAL "hip")
      target_compile_definitions(${target} PRIVATE RAGON_BACKEND_HIP)
      set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
    endif()
  endforeach()
  if(WIN32 AND RAGON_BACKEND STREQUAL "hip")
    find_package(hip REQUIRED)
    foreach(target ragon-advisor-packed ragon-shared-memory-probe)
      target_sources(${target} PRIVATE src/backend/hip/mem_info.cpp)
      target_link_libraries(${target} PRIVATE hip::host dxgi gdi32 psapi advapi32)
    endforeach()
  endif()
  # The tokenizer's target comes later in CMakeLists.txt, and not in every build.
  target_link_libraries(ragon-advisor-packed PRIVATE $<TARGET_NAME_IF_EXISTS:ragon_tokenizer>)
  target_compile_definitions(ragon-advisor-packed PRIVATE $<$<TARGET_EXISTS:ragon_tokenizer>:RAGON_TOKENIZER>)
  add_test(NAME advisor_packed_gpu COMMAND ragon-packed-gpu-tests)
endif()
# One wait for each outage, against a link whose events come in a fixed order.
find_package(Python3 REQUIRED COMPONENTS Interpreter)  # a build without CUDA has not looked for it yet
set(_outage_wait ${CMAKE_CURRENT_BINARY_DIR}/outage_wait.hpp)
add_custom_command(OUTPUT ${_outage_wait}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py --outage-wait
          ${CMAKE_CURRENT_SOURCE_DIR}/src/advisor/pair.cpp ${_outage_wait}
  DEPENDS tests/route_text.py src/advisor/pair.cpp VERBATIM)
add_executable(ragon-pair-tests tests/pair_tests.cpp ${_outage_wait})
target_include_directories(ragon-pair-tests PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(ragon-pair-tests BEFORE PRIVATE tests/device_fixture)  # a host stand-in for the runtime's errors
target_link_libraries(ragon-pair-tests PRIVATE ragon_pair)
add_test(NAME advisor_pair COMMAND ragon-pair-tests)
set_tests_properties(advisor_pair PROPERTIES TIMEOUT 600)  # 90 s with ten side by side, 190 s with forty on 16 cores
add_executable(ragon-advisor-admission-tests tests/advisor_admission_tests.cpp)
target_link_libraries(ragon-advisor-admission-tests PRIVATE ragon_pair)
add_test(NAME advisor_admission COMMAND ragon-advisor-admission-tests)
find_package(Python3 3.11 QUIET COMPONENTS Interpreter)
if(Python3_FOUND)
  foreach(target ragon-packed-half-tests ragon-packed-half-gpu-tests)
    if(TARGET ${target})
      add_test(NAME ${target} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/packed_half.py
               $<TARGET_FILE:${target}>)
      # The long fixture's reference is computed on the spot, so it needs numpy and is skipped without it.
      # A box check runs it through scripts/advisor_packed_fixtures.ps1, where a skip fails.
      add_test(NAME ${target}-long COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/packed_half.py
               $<TARGET_FILE:${target}> --long)
      set_tests_properties(${target}-long PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endforeach()
  if(TARGET ragon-advisor-packed)
    add_test(NAME advisor_packed_stderr COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/packed_full_stderr.py $<TARGET_FILE:ragon-advisor-packed>)
  endif()
  add_test(NAME advisor_packed_load COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/packed_load.py
           $<TARGET_FILE:ragon-packed-load-tests>)
  add_test(NAME advisor_pair_switch COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_advisor_pair_launch.py)
  add_test(NAME advisor_pair_night COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_advisor_pair_night.py)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")  # its stand-in boxes read /proc
    add_test(NAME advisor_pair_recovery COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_advisor_pair_recovery.py)
    set_tests_properties(advisor_pair_recovery PROPERTIES TIMEOUT 600)  # 126 s on a Spark that also builds
  endif()
  add_executable(ragon-program-standin tests/program_standin.cpp)
  target_compile_features(ragon-program-standin PRIVATE cxx_std_20)
  add_test(NAME advisor_packed_scripts COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_advisor_packed_scripts.py $<TARGET_FILE:ragon-program-standin>)
  set_tests_properties(advisor_packed_scripts PROPERTIES SKIP_RETURN_CODE 77)  # no PowerShell
endif()
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$")
  # Exercise the actual CLI with a four-layer CPU model when its tokenizer dependencies are available.
  # Metal already provides the CPU tokenizer, including its ICU and PCRE2 dependencies.
  if(TARGET ragon_tokenizer)
    set(_pair_text ragon_tokenizer)
    set(_pair_text_sources)
  else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
      pkg_check_modules(PAIR_TEXT QUIET IMPORTED_TARGET libpcre2-8 icu-uc)
    endif()
    set(_pair_text PkgConfig::PAIR_TEXT)
    set(_pair_text_sources src/tokenizer/tokenizer.cpp src/tokenizer/chat_template.cpp)
  endif()
  if(TARGET ${_pair_text})
    add_executable(ragon-packed-chat-tests tests/packed_chat_tests.cpp ${_pair_text_sources})
    target_link_libraries(ragon-packed-chat-tests PRIVATE ragon_packed_half ${_pair_text})
    add_test(NAME advisor_packed_chat COMMAND ragon-packed-chat-tests
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/qwen38_text/tokenizer.json ${CMAKE_CURRENT_BINARY_DIR}/packed_chat)
  endif()
  find_program(PAIR_KEYGEN ssh-keygen)
  if(Python3_FOUND AND TARGET ${_pair_text} AND PAIR_KEYGEN)
    add_library(ragon-pair-cli-fixture OBJECT tools/ragon_glm53_pair.cpp src/core/glm53_config.cpp
                src/core/safetensors.cpp ${_pair_text_sources})
    target_include_directories(ragon-pair-cli-fixture BEFORE PUBLIC tests/advisor_fixture)
    target_link_libraries(ragon-pair-cli-fixture PUBLIC ragon_pair ${_pair_text})
    # The memory it reads is the test's own, not what other programs leave on the machine, and so is how long it waits for a reader.
    add_executable(ragon-pair-cli-tests tests/advisor_fixture/stage_memory.cpp tests/advisor_fixture/stream_limits.cpp)
    target_link_libraries(ragon-pair-cli-tests PRIVATE ragon-pair-cli-fixture)
    # Use the same CLI and Windows acquisition code, with only the OS and adapter calls replaced.
    add_executable(ragon-pair-cli-windows-tests tools/glm53_pair_memory_windows.cpp
                   tests/advisor_fixture/windows/own_memory.cpp tests/advisor_fixture/stream_limits.cpp)
    target_include_directories(ragon-pair-cli-windows-tests PRIVATE tests/advisor_fixture/windows)
    target_link_libraries(ragon-pair-cli-windows-tests PRIVATE ragon-pair-cli-fixture)
    add_test(NAME advisor_pair_cli COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/advisor_pair_cli.py $<TARGET_FILE:ragon-pair-cli-tests>
             ${PAIR_KEYGEN} $<TARGET_FILE:ragon-pair-cli-windows-tests>)
    add_test(NAME advisor_pair_numeric_options COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/advisor_pair_cli.py $<TARGET_FILE:ragon-pair-cli-tests>
             ${PAIR_KEYGEN} $<TARGET_FILE:ragon-pair-cli-windows-tests> PairNumericOptions)
    # Allow about half again the slowest quiet run (154 s) for a busy machine.
    set_tests_properties(advisor_pair_cli PROPERTIES TIMEOUT 240)
  endif()
  add_executable(ragon-stage-descriptor-tests tests/stage_descriptor_tests.cpp)
  target_link_libraries(ragon-stage-descriptor-tests PRIVATE ragon_link)
  add_test(NAME stage_descriptors COMMAND ragon-stage-descriptor-tests)
  set_tests_properties(stage_descriptors PROPERTIES TIMEOUT 10)

  add_executable(ragon-link-tests tests/link_tests.cpp)
  target_link_libraries(ragon-link-tests PRIVATE ragon_link)
  add_test(NAME link COMMAND ragon-link-tests)
  add_executable(ragon-link-cable-tests tests/link_cable_tests.cpp)
  target_link_libraries(ragon-link-cable-tests PRIVATE ragon_link)
  add_test(NAME link_cable COMMAND ragon-link-cable-tests)
  set_tests_properties(link_cable PROPERTIES TIMEOUT 120)
  if(RAGON_LINK_VERBS)
    add_library(ragon-standin-verbs SHARED tests/standin_verbs.cpp)
    set_target_properties(ragon-standin-verbs PROPERTIES OUTPUT_NAME ibverbs SOVERSION 1
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/standin_verbs)
    add_executable(ragon-link-cable-verbs-tests tests/link_cable_verbs_tests.cpp)
    target_link_libraries(ragon-link-cable-verbs-tests PRIVATE ragon_link ragon-standin-verbs)
    add_test(NAME link_cable_verbs COMMAND ragon-link-cable-verbs-tests)
    set_tests_properties(link_cable_verbs PROPERTIES TIMEOUT 30)
  else()
    add_test(NAME link_cable_verbs COMMAND ${CMAKE_COMMAND} -E echo "Left out of this build: no infiniband/verbs.h")
    set_tests_properties(link_cable_verbs PROPERTIES SKIP_REGULAR_EXPRESSION "Left out of this build")
  endif()
  add_executable(ragon-link-cable-bench bench/link_cable_bench.cpp)
  target_link_libraries(ragon-link-cable-bench PRIVATE ragon_link)
  add_test(NAME link_temp_dir COMMAND ${CMAKE_COMMAND} -DPROG=$<TARGET_FILE:ragon-link-tests> -DARG=keys
           -DWORK=${CMAKE_CURRENT_BINARY_DIR}/temp_dir_link -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/temp_dir_check.cmake)
endif()
add_executable(ragon-link-probe tools/ragon_link_probe.cpp)
target_link_libraries(ragon-link-probe PRIVATE ragon_link)
if(WIN32)
  set(LINK_KEYGEN ssh-keygen)  # on PATH: a 32-bit CMake, such as Visual Studio's, cannot see the one in System32
else()
  find_program(LINK_KEYGEN ssh-keygen)
endif()
if(Python3_FOUND AND LINK_KEYGEN)
  foreach(target ragon-packed-chain-tests ragon-packed-chain-gpu-tests)
    if(TARGET ${target})
      add_test(NAME ${target} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/packed_chain.py
               $<TARGET_FILE:${target}> ${LINK_KEYGEN})
      set_tests_properties(${target} PROPERTIES TIMEOUT 120)
    endif()
  endforeach()
  add_test(NAME link_probe_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/link_probe_cli.py
           $<TARGET_FILE:ragon-link-probe> ${LINK_KEYGEN})
  set_tests_properties(link_probe_cli PROPERTIES TIMEOUT 120)
endif()
