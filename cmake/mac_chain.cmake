# The three-Mac advisor chain joined over the encrypted link (src/advisor/mac_stage_chain.hpp), for a build that has
# both the stage (ragon_mac_stage) and the link's runtime (ragon_pair).
add_library(ragon_mac_chain STATIC src/advisor/mac_stage_chain.cpp)
target_link_libraries(ragon_mac_chain PUBLIC ragon_mac_stage ragon_pair)
foreach(program ragon-mac-stage ragon-mac-stage-own-memory)  # Metal's (metal.cmake)
  if(TARGET ${program})
    target_compile_definitions(${program} PRIVATE RAGON_STAGE_LINK)
    set_property(TARGET ${program} PROPERTY LINK_LIBRARIES ragon_mac_chain ragon_tokenizer)  # the first brings ragon_mac_stage
  endif()
endforeach()
# Three stages in one process, then as three processes that are lost and come back. Their layers compute on the CPU, and
# where there is a built ragon-mac-stage once more on the GPU.
add_executable(ragon-mac-stage-chain-tests tests/mac_stage_chain_tests.cpp)
target_include_directories(ragon-mac-stage-chain-tests PRIVATE tests)
target_link_libraries(ragon-mac-stage-chain-tests PRIVATE ragon_mac_chain)
add_test(NAME mac_stage_chain COMMAND ragon-mac-stage-chain-tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
find_program(PAIR_KEYGEN ssh-keygen)
if(Python3_FOUND AND PAIR_KEYGEN AND TARGET ${_pair_text})  # the tokenizer, as the pair's own test has it (advisor.cmake)
  add_executable(ragon-mac-stage-chain-cli tests/mac_stage_chain_cli.cpp tests/advisor_fixture/stream_limits.cpp
                 ${_pair_text_sources})
  target_include_directories(ragon-mac-stage-chain-cli PRIVATE tests)
  target_link_libraries(ragon-mac-stage-chain-cli PRIVATE ragon_mac_chain ${_pair_text})
  set(_chain ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/mac_stage_chain_cli.py
      $<TARGET_FILE:ragon-mac-stage-chain-cli> ${PAIR_KEYGEN} ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_next)
  add_test(NAME mac_stage_link_startup COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/stage_link_startup.py $<TARGET_FILE:ragon-mac-stage-chain-cli>
           $<TARGET_FILE:ragon-stage-link-service-tests> ${PAIR_KEYGEN})
  set_tests_properties(mac_stage_link_startup PROPERTIES TIMEOUT 45)
  add_test(NAME mac_stage_chain_cli COMMAND ${_chain})
  set_tests_properties(mac_stage_chain_cli PROPERTIES TIMEOUT 1200)
  if(TARGET ragon-mac-stage-own-memory)
    add_test(NAME mac_stage_chain_metal COMMAND ${_chain} $<TARGET_FILE:ragon-mac-stage-own-memory>)
    set_tests_properties(mac_stage_chain_metal PROPERTIES TIMEOUT 1200)
  endif()
endif()
