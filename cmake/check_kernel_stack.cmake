if(DEFINED BINARY)
  set(INPUTS "${BINARY}")
endif()
if(NOT INPUTS)
  message(FATAL_ERROR "No CUDA artifacts to scan")
endif()

set(maximum 0)
foreach(input IN LISTS INPUTS)
  execute_process(
    COMMAND "${CUOBJDUMP}" -res-usage "${input}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE usage
    ERROR_VARIABLE diagnostic)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "cuobjdump failed for ${input}: ${result} ${diagnostic}")
  endif()
  string(REGEX MATCHALL "STACK:[ \t]*[0-9]+" frames "${usage}")
  if(NOT frames)
    # A source whose kernels every BASALT_CUDA_CC guard compiles out still yields an empty
    # fatbin: cuobjdump parses it (Fatbin elf/ptx code, arch line) and reports no function,
    # so there is no stack size to read (prefill_mxfp8 on sm_86, proven with cuobjdump 13.1:
    # rc 0, one fatbin, zero functions). Skip that archive out loud. Anything else without a
    # stack size is a broken scan and stays fatal: device functions with no stack size, or
    # output that parsed no fatbin at all.
    if(usage MATCHES "Function " OR NOT usage MATCHES "Fatbin (elf|ptx) code:")
      message(FATAL_ERROR "No kernel stack sizes in ${input}")
    endif()
    message(STATUS "No device functions in ${input} for this build's architecture; skipped")
  endif()
  foreach(frame IN LISTS frames)
    string(REGEX REPLACE "^STACK:[ \t]*" "" bytes "${frame}")
    if(bytes GREATER maximum)
      set(maximum ${bytes})
    endif()
  endforeach()
endforeach()
if(maximum EQUAL 0)
  message(FATAL_ERROR "No kernel stack sizes in any input")
endif()

if(DEFINED OUTPUT)
  math(EXPR limit "((${maximum} + 15) / 16) * 16")
  file(WRITE "${OUTPUT}" "#pragma once\nnamespace basalt::models::qwen4exp {\n"
    "inline constexpr unsigned kKernelStackLimitBytes = ${limit};\n}\n")
else()
  file(READ "${HEADER}" header)
  string(REGEX MATCH "kKernelStackLimitBytes = ([0-9]+);" match "${header}")
  if(NOT match)
    message(FATAL_ERROR "No kernel stack limit in ${HEADER}")
  endif()
  set(limit "${CMAKE_MATCH_1}")
  if(maximum GREATER limit)
    message(FATAL_ERROR "Largest kernel stack is ${maximum} bytes, above the ${limit}-byte limit")
  endif()
endif()
message(STATUS "Largest kernel stack is ${maximum} bytes (limit ${limit})")
