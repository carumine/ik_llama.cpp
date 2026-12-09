#llama_add_compile_flags()

add_executable(test-z6-caldi test-z6-caldi.cpp)
target_link_libraries(test-z6-caldi PRIVATE common)
add_executable(test-z6-software test-z6-software.cpp)
target_link_libraries(test-z6-software PRIVATE common)
# IK_Z6_CAMPIONA_VELOCE=3: scansione a soglia + ripristino degli id modificati (funzioni pure in
# common/z6-campiona.h) contro il percorso normale replicato con le llama_sample_*_impl di src/.
add_executable(test-z6-campiona test-z6-campiona.cpp)
target_include_directories(test-z6-campiona PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-z6-campiona PRIVATE common)
add_test(NAME test-z6-campiona COMMAND $<TARGET_FILE:test-z6-campiona>)
add_executable(test-z6-logits test-z6-logits.cpp)
target_link_libraries(test-z6-logits PRIVATE common)
# Bench del parser del chat durante lo streaming (compito 04): misura il costo di common_chat_parse +
# compute_diffs a ogni passo di streaming su uscite sintetiche nel formato del template di produzione.
# Solo CPU, nessun modello: il template jinja si legge da disco (argomento, default z6-parser/*.jinja).
add_executable(test-z6-chat-parse-bench test-z6-chat-parse-bench.cpp)
target_link_libraries(test-z6-chat-parse-bench PRIVATE common)
# Test del gate "rianalizza o no" (IK_Z6_PARSER_INCREMENTALE, esempi/server/z6-parse-gate.h): percorsi
# a confronto, messaggio finale e diff concatenati identici. CPU solo, nessun modello.
add_executable(test-z6-chat-parse-incr test-z6-chat-parse-incr.cpp)
target_link_libraries(test-z6-chat-parse-incr PRIVATE common)
# Q4_K two rows per vector and 16-row Q8 panel (GGML_Z6_Q4K_COPPIE, GGML_Z6_Q8_PANNELLO16): kernels against the
# reference, CPU only, no model. They include the kernel sources: same architecture flags as the library.
find_package(Threads REQUIRED)
foreach(z6_kernel_test test-z6-q4k-coppie test-z6-q8-pannello16)
    add_executable(${z6_kernel_test} ${z6_kernel_test}.cpp)
    target_include_directories(${z6_kernel_test} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
    target_compile_definitions(${z6_kernel_test} PRIVATE GGML_USE_IQK_MULMAT)
    if (GGML_NATIVE AND NOT MSVC)
        target_compile_options(${z6_kernel_test} PRIVATE -march=native)
    endif()
    target_link_libraries(${z6_kernel_test} PRIVATE ggml Threads::Threads)
endforeach()
# esperti freddi di due microbatch come nodi gemelli (GGML_Z6_PP_GEMELLI): solo CPU, senza modello
add_executable(test-z6-gemelli test-z6-gemelli.cpp)
target_link_libraries(test-z6-gemelli PRIVATE ggml)
# maschera del thread 0 fra i grafi CPU (GGML_Z6_AFFINITA_STABILE): solo CPU, senza modello, due CPU
add_executable(test-z6-affinita test-z6-affinita.cpp)
target_link_libraries(test-z6-affinita PRIVATE ggml)
add_executable(test-z6-glm-pair test-z6-glm-pair.cpp test-z6-glm-layout.cpp)
target_include_directories(test-z6-glm-pair PRIVATE ../src)
target_link_libraries(test-z6-glm-pair PRIVATE common)
# logica della cache dei pool DSA di GLM (GGML_Z6_DSA_POOL_CACHE): solo CPU, senza modello
add_executable(test-z6-kpool test-z6-kpool.cpp)
target_include_directories(test-z6-kpool PRIVATE ../src)
# speculative drafts with images (IK_Z6_SPEC_MTMD): no model
add_executable(test-z6-bozze-mtmd test-z6-bozze-mtmd.cpp)
target_link_libraries(test-z6-bozze-mtmd PRIVATE common)
# bias dei pool della DSA di GLM in F16 (GGML_Z6_DSA_BIAS_F16): somma e top-k identici, sulla GPU, senza modello
if (GGML_CUDA)
    add_executable(test-z6-dsa-bias test-z6-dsa-bias.cpp)
    target_link_libraries(test-z6-dsa-bias PRIVATE ggml)
endif()
# riordino IQ3_S a 4 bit (GGML_Z6_IQ3S_LUT): kernel a 1-8 colonne, conversione Q8 e inverso, bit per bit; solo CPU.
# Include i sorgenti dei kernel: stessi flag di architettura della libreria.
add_executable(test-z6-iq3s-lut test-z6-iq3s-lut.cpp)
target_include_directories(test-z6-iq3s-lut PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_definitions(test-z6-iq3s-lut PRIVATE GGML_USE_IQK_MULMAT)
if (GGML_NATIVE AND NOT MSVC)
    target_compile_options(test-z6-iq3s-lut PRIVATE -march=native)
endif()
target_link_libraries(test-z6-iq3s-lut PRIVATE ggml Threads::Threads)
if (GGML_CUDA)
    add_executable(test-z6-parallelo test-z6-parallelo.cpp)
    target_link_libraries(test-z6-parallelo PRIVATE common)
    # grafo CUDA rilanciato dopo che il suo buffer è stato liberato e riallocato allo stesso indirizzo
    # (GGML_Z6_GRAFI_EPOCA): una GPU, senza modello
    add_executable(test-z6-grafi-epoca test-z6-grafi-epoca.cpp)
    target_link_libraries(test-z6-grafi-epoca PRIVATE ggml)
    add_executable(test-z6-grafi-tp test-z6-grafi-tp.cpp)
    target_link_libraries(test-z6-grafi-tp PRIVATE ggml)
    # lista delle celle della DSA di GLM dal top-k (GGML_Z6_DSA_IDX_DIRETTO): identità con la strada della maschera, sulla GPU
    add_executable(test-z6-dsa-indice test-z6-dsa-indice.cpp)
    target_link_libraries(test-z6-dsa-indice PRIVATE ggml)
    # lista delle celle della DSA di GLM dalle posizioni, senza maschera causale (GGML_Z6_DSA_CAUSALE_COMPATTA): sulla GPU
    add_executable(test-z6-dsa-causale test-z6-dsa-causale.cpp)
    target_link_libraries(test-z6-dsa-causale PRIVATE ggml)
    # timer dell'host sul lancio dei grafi CUDA (GGML_Z6_TEMPI, B3): uscita identica senza e con la variabile
    add_executable(test-z6-tempi test-z6-tempi.cpp)
    target_link_libraries(test-z6-tempi PRIVATE ggml)
    # livello MoE senza caldi come gruppo con zero caldi (GGML_Z6_FREDDI_SENZA_CALDI) contro il percorso normale
    add_executable(test-z6-senza-caldi test-z6-senza-caldi.cpp)
    target_link_libraries(test-z6-senza-caldi PRIVATE ggml)
    # coppia della pipeline MTP con i lanci nascosti (GGML_Z6_MTP_LANCI_NASCOSTI) contro la coppia di oggi
    add_executable(test-z6-lanci-nascosti test-z6-lanci-nascosti.cpp)
    target_link_libraries(test-z6-lanci-nascosti PRIVATE ggml)
endif()
# attenzione MLA di GLM-5.3-Flash con K == V (GGML_Z6_FA_MLA_RIUSO, GGML_Z6_FA_DECODE_SM): una GPU, senza modello
if (GGML_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-z6-fa-mla test-z6-fa-mla.cpp)
    target_link_libraries(test-z6-fa-mla PRIVATE ggml)
endif()
# attenzione sparsa di Qwen con K/V q8_0: conversione in f16 delle sole celle elencate (GGML_Z6_FA_SPARSA_SCELTE)
if (GGML_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-z6-fa-sparsa-scelte test-z6-fa-sparsa-scelte.cpp)
    target_link_libraries(test-z6-fa-sparsa-scelte PRIVATE ggml)
endif()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE common)
    install(TARGETS ${TEST_TARGET} RUNTIME)
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_target_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    install(TARGETS ${TEST_TARGET} RUNTIME)
    target_link_libraries(${TEST_TARGET} PRIVATE common)
    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

llama_build(test-sampling-history.cpp)
llama_test(test-sampling-history)

llama_build(test-ngram-cache.cpp)
llama_test(test-ngram-cache)

llama_build(test-mamba2.cpp)
llama_test(test-mamba2)

# build test-tokenizer-0 target once and add many tests
add_executable(test-tokenizer-0 test-tokenizer-0.cpp)
target_link_libraries(test-tokenizer-0 PRIVATE common)
install(TARGETS test-tokenizer-0 RUNTIME)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-starcoder.gguf)

if (LLAMA_LLGUIDANCE)
    llama_target_and_test(test-grammar-llguidance.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf)
endif ()

if (NOT WIN32)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API
    #llama_target_and_test(test-sampling.cpp)
    #llama_target_and_test(test-grammar-parser.cpp)
    #llama_target_and_test(test-grammar-integration.cpp)
    #llama_target_and_test(test-llama-grammar.cpp)
    #llama_target_and_test(test-chat.cpp)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    #if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
    #    llama_target_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
    #    target_include_directories(test-json-schema-to-grammar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../examples/server)
    #endif()


    # build test-tokenizer-1-bpe target once and add many tests
    # add_executable(test-tokenizer-1-bpe test-tokenizer-1-bpe.cpp)
    # target_link_libraries(test-tokenizer-1-bpe PRIVATE common)
    # install(TARGETS test-tokenizer-1-bpe RUNTIME)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    # add_executable(test-tokenizer-1-spm test-tokenizer-1-spm.cpp)
    # target_link_libraries(test-tokenizer-1-spm PRIVATE common)
    # install(TARGETS test-tokenizer-1-spm RUNTIME)

    # llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-baichuan.gguf)

    # llama_target_and_test(test-double-float.cpp) # SLOW
endif()

#llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp )
llama_build_and_test(test-json-partial.cpp )
llama_build_and_test(test-cpu-affinity.cpp )
llama_build_and_test(test-nanbeige-loop.cpp )
#llama_build_and_test(test-log.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)
llama_build_and_test(test-regex-partial.cpp)

llama_build_and_test(test-iq4-ks-kt-decode.cpp)
target_include_directories(test-iq4-ks-kt-decode PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# llama_target_and_test(test-opt.cpp) # SLOW

llama_target_and_test(test-model-load-cancel.cpp  LABEL "model")
llama_target_and_test(test-autorelease.cpp        LABEL "model")


# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

add_executable(test-moe-cache-shares test-moe-cache-shares.cpp)
target_link_libraries(test-moe-cache-shares PRIVATE llama)
target_include_directories(test-moe-cache-shares PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
if (GGML_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-z6-numa-pinned test-z6-numa-pinned.cpp)
    target_link_libraries(test-z6-numa-pinned PRIVATE ggml)
endif()
add_test(NAME test-moe-cache-shares COMMAND $<TARGET_FILE:test-moe-cache-shares>)
