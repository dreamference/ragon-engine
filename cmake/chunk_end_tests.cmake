# host only: what a prefill chunk that fails counts as read; Engine's own steps, cut out of engine.cpp. Included by the CUDA
# and the HIP build.
set(cut ${CMAKE_CURRENT_BINARY_DIR}/chunk_end_tests/cut_prefill.inc)
add_custom_command(OUTPUT ${cut}
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/core/engine.cpp -DOUT=${cut}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cut_prefill.cmake
  DEPENDS src/core/engine.cpp cmake/cut_prefill.cmake VERBATIM)
add_executable(ragon-chunk-end-tests tests/chunk_end_tests.cpp ${cut})
target_include_directories(ragon-chunk-end-tests PRIVATE src ${CMAKE_CURRENT_BINARY_DIR}/chunk_end_tests)
target_link_libraries(ragon-chunk-end-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME chunk_end COMMAND ragon-chunk-end-tests)
