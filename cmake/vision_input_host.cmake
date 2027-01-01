# host only: the tests of the pictures' path without the engine, and the refusal of a server without a vision tower. Included
# by the Metal build and by a build without a CUDA compiler.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/images.cmake)
add_executable(ragon-vision-input-tests tests/vision_input_tests.cpp src/serve/host_memory.cpp)
target_link_libraries(ragon-vision-input-tests PRIVATE ragon_images ragon_api)
add_test(NAME vision_input COMMAND ragon-vision-input-tests)
