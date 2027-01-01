# What ragon-glm53-admission-tests does with the free memory it is told of.
#   cmake -DCASE=<short|refused> -P tests/glm53_admission_memory.cmake <program> <config folder>
math(EXPR config "${CMAKE_ARGC} - 1")
math(EXPR program "${CMAKE_ARGC} - 2")
if(CASE STREQUAL "short")
  set(args 100)
  set(want 77)
  set(text "skipped: the test needs [0-9]+ MiB of free GPU memory and 100 MiB is free")
else()
  set(args 1000000 refuse)
  set(want 1)
  set(text "FAILED: glm53 model: session .*: out of memory")
endif()
execute_process(COMMAND "${CMAKE_ARGV${program}}" "${CMAKE_ARGV${config}}" free ${args}
                RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out TIMEOUT 100)
if(NOT rc STREQUAL want OR NOT out MATCHES "${text}")
  message(FATAL_ERROR "exit ${rc}, wanted ${want} and '${text}': ${out}")
endif()
