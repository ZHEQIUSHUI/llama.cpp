# ggml-axera has two runtimes behind core/ax_rt.h:
#   native - AX8860 board, AX_SYS CMM + AX_ENGINE (the published behavior)
#   axcl   - x86 host + AX8860 card, opaque device memory plus host shadows and explicit H2D/D2H/D2D
set(GGML_AXERA_RT "native" CACHE STRING "ggml: Axera runtime backend (native or axcl)")
set_property(CACHE GGML_AXERA_RT PROPERTY STRINGS native axcl)

set(AXERA_RUNTIME_SOURCES)
if (GGML_AXERA_RT STREQUAL "native")
    if (NOT GGML_AXERA_BSP_DIR)
        message(FATAL_ERROR "GGML_AXERA_RT=native requires GGML_AXERA_BSP_DIR (Axera BSP with include/ax_engine_api.h and lib/)")
    endif()
    find_path(AXERA_INCLUDE_DIR ax_engine_api.h PATHS ${GGML_AXERA_BSP_DIR}/include NO_DEFAULT_PATH REQUIRED)
    find_library(AXERA_ENGINE_LIB ax_engine PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
    find_library(AXERA_INTERPRETER_LIB ax_interpreter PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
    find_library(AXERA_SYS_LIB ax_sys PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
    message(STATUS "Axera BSP: ${GGML_AXERA_BSP_DIR} (native runtime)")
    list(APPEND AXERA_RUNTIME_SOURCES core/ax_rt_native.cpp)
    set(AXERA_RUNTIME_INCLUDES ${AXERA_INCLUDE_DIR})
    set(AXERA_RUNTIME_LIBS ${AXERA_ENGINE_LIB} ${AXERA_INTERPRETER_LIB} ${AXERA_SYS_LIB})
elseif (GGML_AXERA_RT STREQUAL "axcl")
    if (NOT GGML_AXERA_AXCL_INCLUDE_DIR OR NOT EXISTS "${GGML_AXERA_AXCL_INCLUDE_DIR}/axcl_rt.h")
        message(FATAL_ERROR "GGML_AXERA_RT=axcl requires GGML_AXERA_AXCL_INCLUDE_DIR with axcl_rt.h")
    endif()
    message(STATUS "AXCL SDK: ${GGML_AXERA_AXCL_INCLUDE_DIR} (shadow runtime)")
    list(APPEND AXERA_RUNTIME_SOURCES core/ax_rt_axcl.cpp)
    set(AXERA_RUNTIME_INCLUDES ${GGML_AXERA_AXCL_INCLUDE_DIR})
    set(AXERA_RUNTIME_LIBS)
    if (GGML_AXERA_AXCL_STUBS OR NOT GGML_AXERA_AXCL_LIB_DIR)
        list(APPEND AXERA_RUNTIME_SOURCES core/axcl_stubs.cpp)
        message(STATUS "AXCL: using x86 link stubs")
    else()
        find_library(AXCL_RT_LIB axcl_rt PATHS ${GGML_AXERA_AXCL_LIB_DIR} NO_DEFAULT_PATH REQUIRED)
        find_library(AXCL_ENGINE_LIB axcl_engine PATHS ${GGML_AXERA_AXCL_LIB_DIR} NO_DEFAULT_PATH REQUIRED)
        set(AXERA_RUNTIME_LIBS ${AXCL_RT_LIB} ${AXCL_ENGINE_LIB})
    endif()
else()
    message(FATAL_ERROR "GGML_AXERA_RT must be native or axcl (got '${GGML_AXERA_RT}')")
endif()

ggml_add_backend_library(ggml-axera
                         ggml-axera.cpp
                         ${AXERA_RUNTIME_SOURCES}
                         core/affinity.cpp
                         core/runtime.cpp
                         core/manifest.cpp
                         core/quant.cpp
                         core/params.cpp
                         core/npu_sampling.cpp
                         core/argmax_state.cpp
                         core/seqstate.cpp
                         core/kv_state.cpp
                         core/patch_embed.cpp
                         ops/ops.cpp
                         ops/llm.cpp
                         ops/gdn_bank.cpp
                         ops/gdn_mtp.cpp
                         ops/gdn_state.cpp
                         models/model.cpp
                         models/qwen38_27b/qwen38_27b.cpp
                         models/qwen35_fused/qwen35_fused.cpp
                         models/qwen35_whole/qwen35_whole.cpp
                         models/minicpm_ocr/minicpm_ocr_vit_full.cpp
                         models/minicpmv4_7/minicpmv4_7_vit.cpp
                         models/qwen35_moe_sgl/qwen35_moe_sgl.cpp
                         models/moe_gqa/moe_gqa.cpp
                         models/qwen3/qwen3.cpp
                         models/llama_dense/llama_dense.cpp
                         models/qwen3_asr/qwen3_asr.cpp
                         models/qwen3_tts/qwen3_tts.cpp
                         models/qwen3_tts/codec.cpp
                         models/phase_dense/phase_dense.cpp
                         models/voxcpm2/vox_acoustic.cpp
                         models/qwen35_vit/qwen35_vit.cpp
                         models/qwen35_vit/qwen35_vit_full.cpp
                         models/q3vl30/q3vl30_vit_full.cpp
                         models/lightnav/lightnav.cpp
                         models/lightnav/lightnav_vit_full.cpp
                         models/qwen3vl4b/qwen3vl4b.cpp
                         models/qwen3vl4b/qwen3vl4b_vit_full.cpp
                         ggml-axera-buffer.cpp
                        )


if (GGML_AXERA_RT STREQUAL "native")
    target_compile_definitions(ggml-axera PRIVATE AXERA_RT_NATIVE=1)
else()
    target_compile_definitions(ggml-axera PRIVATE AXERA_RT_AXCL=1)
endif()
target_include_directories(ggml-axera PRIVATE ${AXERA_RUNTIME_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor)
target_link_libraries(ggml-axera PRIVATE ${AXERA_RUNTIME_LIBS})
# the BSP libraries depend on further board libraries (/opt/lib) that are only resolved at run time
target_link_options(ggml-axera PUBLIC -Wl,--allow-shlib-undefined)
