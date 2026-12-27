# host only: ragon-serve's own main with --plan-only, on memory readings the test gives it. Included by the CUDA and the
# HIP build. The program is the server over the built-in HTTP front with tests/start_memory_readings.cpp linked before
# the libraries, so the libraries' own readers stay out of it on every linker; the product has no switch for this.
add_executable(ragon-start-memory-tests src/serve/main.cpp src/serve/mini_http.cpp src/link/port.cpp
               tests/start_memory_readings.cpp)
target_compile_definitions(ragon-start-memory-tests PRIVATE RAGON_MINI_HTTP=1)
target_link_libraries(ragon-start-memory-tests PRIVATE ragon_api Threads::Threads)
if(WIN32)
  target_link_libraries(ragon-start-memory-tests PRIVATE ws2_32)
endif()
add_test(NAME start_memory COMMAND ${CMAKE_COMMAND} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/start_memory
         -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/start_memory_tests.cmake $<TARGET_FILE:ragon-start-memory-tests>)
