# Every registered test has its class (host, gpu or model) in tests/ctest_classes.txt, in every backend's build.
find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_EXECUTABLE)
  set(Python3_EXECUTABLE python3)  # without Python the test fails when it runs, and is not left out
endif()
add_test(NAME ctest_classes COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ctest_classes.py
         ${CMAKE_CURRENT_BINARY_DIR} ${RAGON_BACKEND})
set_tests_properties(ctest_classes PROPERTIES LABELS check)
# The target check builds the programs of all its tests. HIP and Metal builds have no such target.
if(TARGET check)
  cmake_file_api(QUERY API_VERSION 1 CODEMODEL 2)
  add_test(NAME check_programs COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_programs.py
           ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(check_programs PROPERTIES LABELS check)
endif()
# The classes of the HIP and Metal builds' tests, on a machine with neither.
if(RAGON_BACKEND STREQUAL "cuda" AND NOT WIN32)
  add_test(NAME ctest_classes_backends COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_classes_backends.py ${CMAKE_CURRENT_BINARY_DIR}/ctest_classes_backends)
  set_tests_properties(ctest_classes_backends PROPERTIES LABELS check TIMEOUT 120)
  add_test(NAME advisor_tests_named COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/advisor_tests_named.py ${CMAKE_CURRENT_BINARY_DIR}/advisor_tests_named)
  set_tests_properties(advisor_tests_named PROPERTIES LABELS check TIMEOUT 300)
  add_test(NAME serve_configure COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_serve_configure.py)
  set_tests_properties(serve_configure PROPERTIES LABELS check TIMEOUT 240)
endif()
