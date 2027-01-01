# Lets a Linux machine configure the HIP and Metal builds, so that their tests are registered (never built):
# tests/ctest_classes_backends.py and tests/advisor_tests_named.py, which also names a library to be missing (ABSENT)
# and configures the CUDA build. HIP and Objective-C++ sources pass as C++, and the libraries they look for
# are empty targets, so that no test is left out for a library this machine lacks.
list(APPEND CMAKE_CXX_SOURCE_FILE_EXTENSIONS cu mm)
if(RAGON_BACKEND STREQUAL "metal")
  set(APPLE TRUE)
endif()

macro(enable_language language)
  if(NOT "${language}" MATCHES "^(CUDA|HIP|OBJCXX)$")
    _enable_language(${language} ${ARGN})
  endif()
endmacro()

macro(set_source_files_properties)
  set(_arguments ${ARGV})
  list(TRANSFORM _arguments REPLACE "^HIP$" "CXX")
  _set_source_files_properties(${_arguments})
endmacro()

macro(find_package package)
  set(_wanted ${ARGN})
  if("${package}" MATCHES "^(Python3|Threads|Sodium|fizz)$" OR ("${package}" STREQUAL "proxygen" AND DEFINED proxygen_DIR))
    _find_package(${package} ${ARGN})
  elseif("${package}" STREQUAL "${ABSENT}")
    set(${package}_FOUND FALSE)
    if("REQUIRED" IN_LIST _wanted)
      message(FATAL_ERROR "${package} is required and missing")
    endif()
  else()
    set(${package}_FOUND TRUE)
  endif()
endmacro()

macro(pkg_check_modules prefix)
  set(${prefix}_FOUND TRUE)
endmacro()

foreach(_target hip::host JPEG::JPEG PNG::PNG WebP::webp WebP::webpdecoder ICU::uc PCRE2::8BIT PkgConfig::PCRE2
                PkgConfig::PAIR_TEXT PkgConfig::IMAGE_LIBS OpenSSL::SSL OpenSSL::Crypto nlohmann_json::nlohmann_json
                CUDA::cudart CUDA::cuda_driver CUDA::nvtx3)
  if(NOT "${_target}" STREQUAL "${ABSENT}")
    add_library(${_target} INTERFACE IMPORTED)
  endif()
endforeach()
