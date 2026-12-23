# cmake -DIN=src/core/engine.cpp -DOUT=FILE -P cut_prefill.cmake: the bodies of Engine's prefill steps, as they are, for
# tests/chunk_end_tests.cpp, which compiles them against an Engine without a GPU. A step it does not find is an error.
file(READ "${IN}" source)
string(REPLACE "\r\n" "\n" source "${source}")
set(cut "// Cut from src/core/engine.cpp by cmake/cut_prefill.cmake.\n")
foreach(step "bool Engine::prefill_chunk(" "bool Engine::joint_eligible(" "int Engine::joint_chunk_end("
             "std::vector<std::exception_ptr> Engine::prefill_joint(" "bool Engine::chunk_end("
             "void Engine::prefill_chunk_launch(" "bool Engine::prefill_chunk_finish(")
  string(FIND "${source}" "\n${step}" from)
  if(from EQUAL -1)
    message(FATAL_ERROR "cut_prefill: no '${step}' in ${IN}")
  endif()
  string(SUBSTRING "${source}" ${from} -1 rest)
  string(REGEX MATCH "^\n[^\n]*}\n" line "${rest}")  # a step of one line
  if(line STREQUAL "")
    string(FIND "${rest}" "\n}\n" to)
    if(to EQUAL -1)
      message(FATAL_ERROR "cut_prefill: no end of '${step}' in ${IN}")
    endif()
    math(EXPR to "${to} + 3")
    string(SUBSTRING "${rest}" 0 ${to} line)
  endif()
  string(APPEND cut "${line}")
endforeach()
file(WRITE "${OUT}" "${cut}")
