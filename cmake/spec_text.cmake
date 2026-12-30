# add_spec_text(TARGET HEADER...): TARGET is built with the named headers, which tests/route_text.py cuts out of
# src/core/speculate.cpp. That file compiles only with the engine and its device; the parts cut out run anywhere, so the
# Metal build and the build without a GPU test the same text. One rule for every backend: the Metal build had none and
# could not compile tests/spec_tests.cpp.
function(add_spec_text target)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/spec_text)
  set(script ${CMAKE_CURRENT_SOURCE_DIR}/tests/route_text.py)
  list(TRANSFORM ARGN PREPEND ${out}/ OUTPUT_VARIABLE headers)
  add_custom_command(OUTPUT ${headers}
                     COMMAND ${Python3_EXECUTABLE} ${script} ${CMAKE_CURRENT_SOURCE_DIR}/src ${out} ${ARGN}
                     DEPENDS ${script} ${CMAKE_CURRENT_SOURCE_DIR}/src/core/speculate.cpp VERBATIM)
  target_sources(${target} PRIVATE ${headers})
  target_include_directories(${target} PRIVATE ${out})
endfunction()
