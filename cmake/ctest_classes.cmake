# Every registered test has its class (host, gpu or model) in tests/ctest_classes.txt, in every backend's build.
find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_EXECUTABLE)
  set(Python3_EXECUTABLE python3)  # without Python the test fails when it runs, and is not left out
endif()
add_test(NAME ctest_classes COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ctest_classes.py
         ${CMAKE_CURRENT_BINARY_DIR} ${RAGON_BACKEND})
set_tests_properties(ctest_classes PROPERTIES LABELS check)
# The same for the tests of the HIP and Metal builds, on a machine with neither.
if(RAGON_BACKEND STREQUAL "cuda" AND NOT WIN32)
  add_test(NAME ctest_classes_backends COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_classes_backends.py ${CMAKE_CURRENT_BINARY_DIR}/ctest_classes_backends)
  set_tests_properties(ctest_classes_backends PROPERTIES LABELS check TIMEOUT 120)
  add_test(NAME advisor_tests_named COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/advisor_tests_named.py ${CMAKE_CURRENT_BINARY_DIR}/advisor_tests_named)
  set_tests_properties(advisor_tests_named PROPERTIES LABELS check TIMEOUT 300)
endif()
