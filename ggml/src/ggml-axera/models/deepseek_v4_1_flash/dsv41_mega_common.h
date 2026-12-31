#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../../core/axcl_runtime.h"

namespace axera {

struct dsv41_rank_weights;
struct dsv41_persistent_kv_pool;

// Shared Mega-NVFP4 template loading, SIG_IMM instantiation,
// and canonical IO binding helpers used by both Multibatch Verify
// and Unified 20L CED / Full-40L Prefill.

size_t dsv41_mega_kernel_input_bytes(const mc_kernel_handle * kh, const char * name);

bool dsv41_mega_read_template_pair(const std::string &    base_dir,
                                   const std::string &    axmodel_rel,
                                   const std::string &    patch_table_rel,
                                   bool                   is_host_sim,
                                   std::vector<uint8_t> & out_blob,
                                   std::string &          out_table);

bool dsv41_mega_instantiate_handle(mc_device_runtime &          rt,
                                   int                          local_rank,
                                   int                          global_rank,
                                   const std::string &          role_name,
                                   const std::string &          label_path,
                                   const std::vector<uint8_t> & tmpl_blob,
                                   const std::string &          patch_table_text,
                                   int                          expected_sites,
                                   uint16_t                     sig_base,
                                   mc_kernel_handle &           out_handle);

void dsv41_mega_attach_layer_weights(std::map<std::string, mc_io_tensor> & in_map,
                                     const dsv41_rank_weights *            rw,
                                     int                                   layer,
                                     bool                                  use_tp4_attn);

void dsv41_mega_attach_sym_and_kv_io(const mc_kernel_handle &              kh,
                                     const mc_device_runtime &             rt,
                                     const dsv41_persistent_kv_pool &      kv_pool,
                                     int                                   layer,
                                     void *                                dummy_ptr,
                                     std::map<std::string, mc_io_tensor> & in_map,
                                     std::map<std::string, mc_io_tensor> & out_map);

}  // namespace axera
