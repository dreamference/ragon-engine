# ragon-serve's start plan through its real main, with --plan-only: which memory it judges by, and what a refusal says.
# The program takes its memory readings from the test (tests/start_memory_readings.cpp). WORK is a scratch folder; it
# gets a checkpoint with the 27B's shapes, no weights and a one-token tokenizer, so a start needs 10 GB and what is kept.
#   cmake -DWORK=<folder> -P tests/start_memory_tests.cmake <program>
math(EXPR last "${CMAKE_ARGC} - 1")
set(prog "${CMAKE_ARGV${last}}")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
string(REPEAT "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\", " 15 layers)
file(WRITE "${WORK}/config.json" "{\"text_config\": {\"hidden_size\": 5120, \"intermediate_size\": 17408,
  \"num_hidden_layers\": 64, \"num_attention_heads\": 24, \"num_key_value_heads\": 4, \"head_dim\": 256,
  \"max_position_embeddings\": 262144, \"vocab_size\": 248320, \"linear_num_key_heads\": 16,
  \"linear_num_value_heads\": 48, \"linear_key_head_dim\": 128, \"linear_value_head_dim\": 128,
  \"linear_conv_kernel_dim\": 4, \"layer_types\": [${layers}
  \"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"]}}")
file(WRITE "${WORK}/tokenizer.json" "{\"model\": {\"type\": \"BPE\", \"vocab\": {\"a\": 0}, \"merges\": []},
  \"added_tokens\": [], \"normalizer\": null,
  \"pre_tokenizer\": {\"type\": \"Split\", \"pattern\": {\"Regex\": \"a\"}}}")
set(integers RAGON_HOST_RESERVE_MB RAGON_ADMIT_RESERVE_MB RAGON_AUTO_SIZE RAGON_FAIR_PAIRING RAGON_FANOUT_PLAIN_ABOVE
             RAGON_FANOUT_GANG_ABOVE RAGON_FANOUT_DEFAULT RAGON_FANOUT_DRAFT_BLOCK)
foreach(v ${integers} RAGON_KV_PAGES RAGON_PREFIX_KV_MB RAGON_DECODE_FLOOR RAGON_KEEPALIVE_SECONDS)  # the caller's would change the start
  unset(ENV{${v}})
endforeach()

set(bad 0)
# start(NAME GPU HOST EXIT [SIZED] [ENV NAME=VALUE ...] [ARGS ...] [HAS TEXT ...] [NOT TEXT ...]): HAS and NOT are
# looked for in stderr and stdout. SIZED leaves the sessions and the context to the start.
function(start name gpu host want)
  cmake_parse_arguments(PARSE_ARGV 4 c "SIZED" "" "ENV;ARGS;HAS;NOT")
  set(size --sessions 1 --max-context 16384)
  if(c_SIZED)
    set(size "")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env "TEST_GPU_MEMORY=${gpu}" "TEST_HOST_MEMORY=${host}" ${c_ENV} "${prog}"
                          --model "${WORK}" --vision off ${size} --plan-only ${c_ARGS}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 60)
  set(why "")
  if(NOT rc STREQUAL want)
    list(APPEND why "exit ${rc}, wanted ${want}")
  endif()
  if((want EQUAL 0 AND NOT out MATCHES "\"planned_bytes\":") OR (NOT want EQUAL 0 AND NOT out STREQUAL ""))
    list(APPEND why "stdout is not the plan of a start, or not empty for a refusal")
  endif()
  foreach(text IN LISTS c_HAS)
    string(FIND "${err}${out}" "${text}" at)
    if(at EQUAL -1)
      list(APPEND why "does not say '${text}'")
    endif()
  endforeach()
  foreach(text IN LISTS c_NOT)
    string(FIND "${err}${out}" "${text}" at)
    if(NOT at EQUAL -1)
      list(APPEND why "says '${text}'")
    endif()
  endforeach()
  if(why STREQUAL "")
    message(STATUS "ok, ${name}")
  else()
    math(EXPR n "${bad} + 1")
    set(bad ${n} PARENT_SCOPE)
    list(JOIN why ", " why)
    message("FAILED, ${name}: ${why}\n  stderr: ${err}\n  stdout: ${out}")
  endif()
endfunction()

set(by_gpu "memory: the GPU's own memory available")
set(by_host "memory: host memory available")
set(refused "ragon-serve: refused to start: ")
set(unread "could not be read")

# A GPU without memory of its own (GB10): host memory, as ever.
start("shared memory, free" "0 0" "110000 127139" 0 HAS "${by_host}" NOT "${unread}")
start("shared memory, busy" "0 0" "20000 127139" 3
      HAS "${refused}" "20000 MB of host memory is available" "16384 MB of it is kept free" NOT "GPU's own" "${unread}")
start("shared memory, a small machine" "0 0" "17000 20000" 3
      HAS "${refused}This machine has 19.5 GiB of memory" "Use a machine with more memory." "ragon-serve: detail: "
      "17000 MB of host memory is available" NOT "GPU's own" "${unread}")
# 96 GiB set aside for the GPU: that memory, whatever the host has.
start("96 GiB, free" "98110 98128" "15300 32406" 0 HAS "${by_gpu}" NOT "${unread}")
start("96 GiB, another model in it" "20000 98304" "110000 131072" 3
      HAS "${refused}" "20000 MB of the GPU's own memory is available" "12288 MB of it is kept free" NOT "host memory")
start("96 GiB, another model in it, a pool by hand" "20000 98304" "110000 131072" 3 ARGS --kv-pool-mb 2048
      HAS "${refused}" "20000 MB of the GPU's own memory is available" "keep 12288 MB free" NOT "host memory")
# What is in use is not known, or not even the size: no start, although the host has room for it.
foreach(host "110000 131072" "15300 32406")
  start("96 GiB, use unread, host ${host}" "-1 98128" "${host}" 3
        HAS "${refused}" "the GPU's own memory (95.8 GiB)" "${unread}" NOT "host memory" "This machine has")
  start("size unread, host ${host}" "-1 -1" "${host}" 3
        HAS "${refused}" "the size of the GPU's own memory ${unread}" NOT "host memory" "This machine has")
endforeach()
# 512 MB set aside: the GPU borrows the machine's memory, which decides, whether or not the 512 MB could be read.
foreach(gpu "490 512" "-1 512")
  start("512 MB, ${gpu}, host free" "${gpu}" "110000 131072" 0 HAS "${by_host}" NOT "${unread}")
  start("512 MB, ${gpu}, host busy" "${gpu}" "20000 131072" 3
        HAS "${refused}" "20000 MB of host memory is available" NOT "GPU's own" "${unread}")
  start("512 MB, ${gpu}, a small machine" "${gpu}" "17000 20000" 3
        HAS "This machine has 19.5 GiB of memory" "Use a machine with more memory." NOT "GPU's own" "${unread}")
endforeach()
# --host-reserve-mb 0 judges nothing.
foreach(gpu "20000 98304" "-1 98128" "-1 -1")
  start("no reserve, ${gpu}" "${gpu}" "1000 32406" 0 ARGS --host-reserve-mb 0 HAS "kept free none" NOT "${unread}")
endforeach()

# The settings that come from the environment.
set(roomy "0 0" "110000 127139")
start("RAGON_HOST_RESERVE_MB, none" "0 0" "1000 127139" 0 ENV RAGON_HOST_RESERVE_MB=0 HAS "kept free none")
start("RAGON_HOST_RESERVE_MB, too much" ${roomy} 3 ENV RAGON_HOST_RESERVE_MB=105000
      HAS "${refused}" "105000 MB of it is kept free")
start("RAGON_ADMIT_RESERVE_MB" ${roomy} 0 ENV RAGON_ADMIT_RESERVE_MB=12345 HAS "requests refused below 12345 MB")
start("sized" ${roomy} 0 SIZED HAS " sessions (auto)" NOT "--auto-size 0")
start("RAGON_AUTO_SIZE=0" ${roomy} 0 SIZED ENV RAGON_AUTO_SIZE=0
      HAS "size: 2 sessions (default, --auto-size 0)" "context 65536 (default, --auto-size 0)")
start("--auto-size 0" ${roomy} 0 SIZED ARGS --auto-size 0
      HAS "size: 2 sessions (default, --auto-size 0)" "context 65536 (default, --auto-size 0)")
start("RAGON_KV_PAGES=1 over --kv-flat" ${roomy} 0 ENV RAGON_KV_PAGES=1 ARGS --kv-flat HAS "KV: paged" NOT "flat slots")
start("RAGON_KV_PAGES=1" ${roomy} 0 ENV RAGON_KV_PAGES=1 HAS "KV: paged (the default)" NOT "flat slots")
start("RAGON_KV_PAGES=0" ${roomy} 0 ENV RAGON_KV_PAGES=0
      HAS "KV: flat slots (RAGON_KV_PAGES=0), 1 x 16384 positions" NOT "KV: paged")
start("RAGON_KV_PAGES=0 with a pool" ${roomy} 2 ENV RAGON_KV_PAGES=0 ARGS --kv-pool-mb 2048
      HAS "--kv-pool-mb needs the page pool")
start("RAGON_PREFIX_KV_MB" ${roomy} 0 ENV RAGON_PREFIX_KV_MB=3072 HAS ", prefix KV store 3.2 GB")
start("RAGON_PREFIX_KV_MB=0" ${roomy} 0 ENV RAGON_PREFIX_KV_MB=0 HAS "KV: paged" NOT "prefix KV store")
foreach(v ${integers})
  start("${v}, no number" ${roomy} 2 ENV ${v}=many HAS "${v} must be an integer")
endforeach()
start("RAGON_DECODE_FLOOR, no number" ${roomy} 2 ENV RAGON_DECODE_FLOOR=high
      HAS "RAGON_DECODE_FLOOR must be a number, on or off")
start("RAGON_KEEPALIVE_SECONDS, no number" ${roomy} 2 ENV RAGON_KEEPALIVE_SECONDS=soon
      HAS "RAGON_KEEPALIVE_SECONDS must be an integer")
start("--jpeg-decoder, unknown" ${roomy} 2 ARGS --jpeg-decoder disk HAS "--jpeg-decoder is gpu or cpu")
start("--pretokenizer, unknown" ${roomy} 2 ARGS --pretokenizer none HAS "--pretokenizer is production or checkpoint")
foreach(n 1 10)
  start("--max-loras-per-batch ${n}" ${roomy} 2 ARGS --lora-library "${WORK}" --max-loras-per-batch ${n}
        HAS "--max-loras-per-batch is 2 to 9")
endforeach()
start("--max-loaded-loras 0" ${roomy} 2 ARGS --lora-library "${WORK}" --max-loaded-loras 0
      HAS "--max-loaded-loras at least 1")
foreach(v on off 12.5)
  start("RAGON_DECODE_FLOOR=${v}" ${roomy} 0 ENV RAGON_DECODE_FLOOR=${v} NOT "RAGON_DECODE_FLOOR")
endforeach()
# And the options beside them that no plan shows.
start("RAGON_DECODE_FLOOR, negative" ${roomy} 2 ENV RAGON_DECODE_FLOOR=-1 HAS "must not be negative")
foreach(option --decode-floor --prefill-max-hold --floor-side-chunk)
  start("${option}, negative" ${roomy} 2 ARGS ${option} -1 HAS "must not be negative")
endforeach()
start("--api-key-file, no such file" ${roomy} 2 ARGS --api-key-file "${WORK}/none" HAS "none: no key in it")

file(REMOVE_RECURSE "${WORK}")
if(bad GREATER 0)
  message(FATAL_ERROR "${bad} case(s) failed")
endif()
