if (NOT GGML_AXERA_BSP_DIR)
    message(FATAL_ERROR "GGML_AXERA requires GGML_AXERA_BSP_DIR (Axera BSP or AXCL SDK with include/ax_engine_api.h and lib/)")
endif()

find_path(AXERA_INCLUDE_DIR ax_engine_api.h PATHS ${GGML_AXERA_BSP_DIR}/include NO_DEFAULT_PATH REQUIRED)
# Support both on-board BSP (libax_engine / libax_sys / libax_interpreter) and host AXCL SDK (libaxcl_engine / libaxcl_sys / libaxcl_rt).
find_library(AXERA_ENGINE_LIB NAMES ax_engine axcl_engine PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(AXERA_SYS_LIB NAMES ax_sys axcl_sys PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(AXERA_INTERPRETER_LIB NAMES ax_interpreter PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH)
find_library(AXERA_AXCL_RT_LIB NAMES axcl_rt PATHS ${GGML_AXERA_BSP_DIR}/lib NO_DEFAULT_PATH)
message(STATUS "Axera BSP/SDK: ${GGML_AXERA_BSP_DIR} (engine=${AXERA_ENGINE_LIB}, sys=${AXERA_SYS_LIB})")

ggml_add_backend_library(ggml-axera
                         ggml-axera.cpp
                         core/affinity.cpp
                         core/axcl_runtime.cpp
                         core/comm.cpp
                         core/multichip_sched.cpp
                         core/runtime.cpp
                         core/manifest.cpp
                         core/quant.cpp
                         core/params.cpp
                         core/npu_sampling.cpp
                         core/argmax_state.cpp
                         core/dflash_bridge.cpp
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
                         models/qwen4exp/qwen4exp.cpp
                         models/qwen4exp/qwen4exp_layers.cpp
                         models/qwen4exp/qwen4exp_state.cpp
                         models/minicpm5_moe/minicpm5_moe.cpp
                         models/deepseek_v4_1_flash/dsv41_plan.cpp
                         models/deepseek_v4_1_flash/dsv41_quant.cpp
                         models/deepseek_v4_1_flash/dsv41_engine.cpp
                         models/deepseek_v4_1_flash/dsv41_weights.cpp
                         models/deepseek_v4_1_flash/dsv41_mtp.cpp
                         models/deepseek_v4_1_flash/dsv41_prefill.cpp
                         models/deepseek_v4_1_flash/dsv41_mp.cpp
                         models/deepseek_v4_1_flash/dsv41_flash.cpp
                         models/qwen35_fused/qwen35_fused.cpp
                         models/qwen35_whole/qwen35_whole.cpp
                         models/minicpm_ocr/minicpm_ocr_vit_full.cpp
                         models/minicpmv4_7/minicpmv4_7_vit.cpp
                         models/qwen35_moe_sgl/qwen35_moe_sgl.cpp
                         models/dflash/dflash.cpp
                         models/moe_gqa/moe_gqa.cpp
                         models/unlimited_svg/unlimited_svg.cpp
                         models/unlimited_svg/unlimited_svg_vit.cpp
                         models/qwen3/qwen3.cpp
                         models/llama_dense/llama_dense.cpp
                         models/qwen3_asr/qwen3_asr.cpp
                         models/fun_asr_nano/fun_asr_nano.cpp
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

set(AXERA_EXTRA_LIBS "")
if (AXERA_INTERPRETER_LIB)
    list(APPEND AXERA_EXTRA_LIBS ${AXERA_INTERPRETER_LIB})
endif()
if (AXERA_AXCL_RT_LIB)
    list(APPEND AXERA_EXTRA_LIBS ${AXERA_AXCL_RT_LIB})
endif()
if (UNIX AND NOT APPLE)
    list(APPEND AXERA_EXTRA_LIBS rt)
endif()

target_include_directories(ggml-axera PRIVATE ${AXERA_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor)
target_link_libraries(ggml-axera PRIVATE ${AXERA_ENGINE_LIB} ${AXERA_SYS_LIB} ${AXERA_EXTRA_LIBS} ${CMAKE_DL_LIBS})
# the BSP/AXCL libraries depend on further runtime libraries resolved at run time
target_link_options(ggml-axera PUBLIC -Wl,--allow-shlib-undefined)
