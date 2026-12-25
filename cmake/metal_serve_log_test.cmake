# host only: the Metal server's own source (src/serve/metal_serve.mm) over a stand-in model (tests/metal_standin), and
# tests/server/test_cache_break.py, the drive tier's stop and restart (tests/metal_reopen_test.py), the request spans
# (tests/metal_request_span_test.py) and the share scopes (tests/metal_share_scope_test.py) on it. The CUDA build includes
# it, for the libraries; a Mac runs the first on the
# real server. The two Objective-C words in the file are changed: @autoreleasepool is taken out, #import is #include, since
# GCC warns about it.
set(metal_serve ${CMAKE_CURRENT_BINARY_DIR}/metal_serve_log_test/metal_serve.cpp)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/src/serve/metal_serve.mm source)
string(REPLACE "@autoreleasepool {" "{" source "${source}")
string(REPLACE "#import " "#include " source "${source}")
file(CONFIGURE OUTPUT ${metal_serve} CONTENT "${source}" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/serve/metal_serve.mm)
add_executable(ragon-metal-serve-standin ${metal_serve} src/serve/api.cpp src/serve/session_store.cpp
               src/serve/host_memory.cpp src/serve/request_span.cpp src/core/sampling.cpp)
target_compile_definitions(ragon-metal-serve-standin PRIVATE RAGON_API_HOST_ONLY)
target_include_directories(ragon-metal-serve-standin BEFORE PRIVATE tests/metal_standin src)
target_link_libraries(ragon-metal-serve-standin PRIVATE ragon_tokenizer Threads::Threads)
add_test(NAME metal_serve_log COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_serve_log_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_reopen COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_reopen_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_request_span COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_request_span_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
add_test(NAME metal_share_scope COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_share_scope_test.py
         $<TARGET_FILE:ragon-metal-serve-standin>)
