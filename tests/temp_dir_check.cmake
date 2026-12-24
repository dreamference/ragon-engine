# A test whose folder cannot be written ends with one line on stderr that names the path and the system's reason, and
# exit 1, not a crash or a silent exit. Runs PROG (with ARG, if given) with TMPDIR at a read-only folder, at a plain
# file, and at a folder that takes folders but no data: a file size limit of 0, which any user may set, stands in for
# the full drive. With SOCKET, also at a folder whose path is too long for a Unix socket. WORK is this check's own
# scratch folder.
#   cmake -DPROG=<test program> [-DARG=<argument>] [-DSOCKET=ON] -DWORK=<folder> -P tests/temp_dir_check.cmake
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}/read-only" "${WORK}/no-data")
file(WRITE "${WORK}/plain-file" "")
file(CHMOD "${WORK}/read-only" PERMISSIONS OWNER_READ OWNER_EXECUTE)

set(cases "${WORK}/plain-file|Not a directory" "${WORK}/no-data|File too large")
# root writes into a read-only folder: that case then proves nothing and is left out, the others still run
execute_process(COMMAND "${CMAKE_COMMAND}" -E touch "${WORK}/read-only/probe" RESULT_VARIABLE touched
                OUTPUT_QUIET ERROR_QUIET)
if(touched STREQUAL "0")
  message(STATUS "read-only folder is writable for this user, case left out")
else()
  list(PREPEND cases "${WORK}/read-only|Permission denied")
endif()

if(SOCKET)
  string(REPEAT "l" 108 long)  # sun_path has 108 bytes on Linux, 104 on macOS
  file(MAKE_DIRECTORY "${WORK}/${long}")
  list(APPEND cases "${WORK}/${long}|File name too long")
endif()

set(bad 0)
foreach(c IN LISTS cases)
  string(REPLACE "|" ";" c "${c}")
  list(GET c 0 tmpdir)
  list(GET c 1 reason)
  set(limit "")
  if(tmpdir STREQUAL "${WORK}/no-data")
    set(limit "trap '' XFSZ; ulimit -f 0; ")  # without the trap the signal would end the program
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env "TMPDIR=${tmpdir}" sh -c "${limit}exec \"$@\"" sh "${PROG}" ${ARG}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 60)
  string(REGEX REPLACE "\n$" "" line "${err}")
  file(GLOB left "${tmpdir}/*")
  set(why "")
  if(NOT rc STREQUAL "1")
    set(why "exit ${rc}, wanted 1")
  elseif(line STREQUAL "" OR line MATCHES "\n")
    set(why "stderr is not one line")
  elseif(left)
    set(why "left behind: ${left}")
  else()
    string(FIND "${line}" "${tmpdir}/" at_path)
    string(FIND "${line}" "${reason}" at_reason)
    if(at_path EQUAL -1 OR at_reason EQUAL -1)
      set(why "the line does not name ${tmpdir}/... and '${reason}'")
    endif()
  endif()
  if(why STREQUAL "")
    message(STATUS "ok, TMPDIR=${tmpdir}: ${line}")
  else()
    math(EXPR bad "${bad} + 1")
    string(LENGTH "${out}" n)
    if(n GREATER 300)
      math(EXPR from "${n} - 300")
      string(SUBSTRING "${out}" ${from} 300 out)
    endif()
    message("FAILED, TMPDIR=${tmpdir}: ${why}\n  exit: ${rc}\n  stderr: ${err}\n  stdout, last 300 bytes: ${out}")
  endif()
endforeach()
file(CHMOD "${WORK}/read-only" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
file(REMOVE_RECURSE "${WORK}")
if(bad GREATER 0)
  message(FATAL_ERROR "${bad} case(s) failed")
endif()
