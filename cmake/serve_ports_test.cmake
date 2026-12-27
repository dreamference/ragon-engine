# host only: the CUDA server's program as it is built, with its port taken. The CUDA runtime and driver are stand-ins that
# are preloaded (tests/cuda_standin.cpp), so it loads a small checkpoint without a GPU and gets as far as its port.
foreach(library cudart cuda)
  add_library(ragon-${library}-standin SHARED tests/cuda_standin.cpp)
  target_include_directories(ragon-${library}-standin PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endforeach()
target_compile_definitions(ragon-cuda-standin PRIVATE STANDIN_DRIVER)
target_sources(ragon-cuda-standin PRIVATE tests/standin_listen.cpp)
set_target_properties(ragon-cuda-standin PROPERTIES OUTPUT_NAME cuda-standin NO_SONAME ON)
set_target_properties(ragon-cudart-standin PROPERTIES OUTPUT_NAME cudart-standin NO_SONAME ON)
target_link_options(ragon-cudart-standin PRIVATE -Wl,-soname,libcudart.so.13
                    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_standin.map)
target_link_options(ragon-cuda-standin PRIVATE -Wl,-soname,libcuda.so.1)
add_test(NAME serve_ports COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve_ports_test.py $<IF:$<BOOL:${RAGON_SERVE_MINI_HTTP}>,mini,proxygen>
         $<TARGET_FILE:ragon-serve> $<TARGET_FILE:ragon-cudart-standin> $<TARGET_FILE:ragon-cuda-standin>)
set_tests_properties(serve_ports PROPERTIES TIMEOUT 600)
