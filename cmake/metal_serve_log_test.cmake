# host only: the Metal server's own source (src/serve/metal_serve.mm) over a stand-in model (tests/metal_standin), and
# tests/server/test_cache_break.py, the drive tier's stop and restart (tests/metal_reopen_test.py), the request spans
# (tests/metal_request_span_test.py), the share scopes (tests/metal_share_scope_test.py) and the chat fields of the CUDA
# server's own test (tests/server/tiny_chat_fields.py) on it, and one test for each switch of the server. The CUDA build
# includes it, and a build without a CUDA compiler (a Mac's too) where PCRE2 and ICU are; a Mac runs the first test and
# the switches' tests on the real server. The two Objective-C words in the file are changed: @autoreleasepool is taken
# out, #import is #include, since GCC warns about it.
set(metal_serve ${CMAKE_CURRENT_BINARY_DIR}/metal_serve_log_test/metal_serve.cpp)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/src/serve/metal_serve.mm source)
string(REPLACE "@autoreleasepool {" "{" source "${source}")
string(REPLACE "#import " "#include " source "${source}")
file(CONFIGURE OUTPUT ${metal_serve} CONTENT "${source}" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/serve/metal_serve.mm)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/images.cmake)
set(metal_standin src/serve/api.cpp src/serve/session_store.cpp tests/metal_standin/host_memory.cpp src/serve/request_span.cpp
    src/core/sampling.cpp src/core/safetensors.cpp src/backend/metal/vision_weights.cpp src/link/port.cpp
    $<$<PLATFORM_ID:Linux>:${CMAKE_CURRENT_SOURCE_DIR}/tests/standin_listen.cpp>)
add_executable(ragon-metal-serve-standin ${metal_serve} ${metal_standin})
target_compile_definitions(ragon-metal-serve-standin PRIVATE RAGON_API_HOST_ONLY)
target_include_directories(ragon-metal-serve-standin BEFORE PRIVATE tests/metal_standin src)
target_link_libraries(ragon-metal-serve-standin PRIVATE ragon_tokenizer ragon_images)
# The engine with pictures in its prompts and the line of their requests: the server's source inside the test.
add_executable(ragon-metal-serve-pictures-standin tests/metal_serve_pictures_tests.cpp ${metal_standin})
target_compile_definitions(ragon-metal-serve-pictures-standin PRIVATE RAGON_API_HOST_ONLY METAL_SERVE_SOURCE="${metal_serve}")
target_include_directories(ragon-metal-serve-pictures-standin BEFORE PRIVATE tests/metal_standin src)
target_link_libraries(ragon-metal-serve-pictures-standin PRIVATE ragon_tokenizer ragon_images)
add_test(NAME metal_serve_pictures_standin COMMAND ragon-metal-serve-pictures-standin)
add_test(NAME metal_serve_log COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_serve_log_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_reopen COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_reopen_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_request_span COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_request_span_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_share_scope COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_share_scope_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
# Without the one case that needs the grammar library; tests/metal_chat_fields_test.py has it, on a Mac.
add_test(NAME metal_chat_fields_standin COMMAND ${CMAKE_COMMAND} -E env
         RAGON_SERVE_BIN=${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_standin/serve.py
         METAL_STANDIN_BIN=$<TARGET_FILE:ragon-metal-serve-standin>
         ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_chat_fields.py
         -k "not test_thinking_budget_then_a_grammar")
set_tests_properties(metal_chat_fields_standin PROPERTIES TIMEOUT 120)
add_test(NAME metal_dropped_tools_standin COMMAND ${CMAKE_COMMAND} -E env
         RAGON_SERVE_BIN=${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_standin/serve.py
         METAL_STANDIN_BIN=$<TARGET_FILE:ragon-metal-serve-standin>
         ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/tiny_dropped_tools.py)
set_tests_properties(metal_dropped_tools_standin PROPERTIES TIMEOUT 120)
add_test(NAME metal_admit_reserve COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_admit_reserve_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_start_plan COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_start_plan_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_start_wait COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_start_wait_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_ane COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_ane_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_spec_block COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_spec_block_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_chunk COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_chunk_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
# Only a build without the grammar library skips it: with --grammar a server that lacks the library fails the test.
set(_grammar)
if(RAGON_GRAMMAR)
  set(_grammar --grammar)
endif()
add_test(NAME metal_structured COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_structured_test.py
         $<TARGET_FILE:ragon-metal-serve-standin> ${_grammar})
set_tests_properties(metal_structured PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME metal_ports COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve_ports_test.py metal
         $<TARGET_FILE:ragon-metal-serve-standin>)
set_tests_properties(metal_ports PROPERTIES TIMEOUT 300)
add_test(NAME metal_pictures_standin COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_pictures_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
set_tests_properties(metal_pictures_standin PROPERTIES TIMEOUT 300)

add_test(NAME metal_parity COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_parity_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
