# host only: the check of the vision tower's weights that a Mac would load (src/backend/metal/vision_weights.cpp). Included by
# the Metal build and by the CUDA one. No server links the check yet: it has no option that turns pictures on.
add_executable(ragon-metal-vision-weights-tests tests/metal_vision_weights_tests.cpp src/backend/metal/vision_weights.cpp
               src/core/safetensors.cpp)
target_compile_features(ragon-metal-vision-weights-tests PRIVATE cxx_std_20)
target_include_directories(ragon-metal-vision-weights-tests PRIVATE src)
target_link_libraries(ragon-metal-vision-weights-tests PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME metal_vision_weights COMMAND ragon-metal-vision-weights-tests)
