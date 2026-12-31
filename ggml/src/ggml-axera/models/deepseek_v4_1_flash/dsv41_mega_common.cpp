#include "dsv41_mega_common.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#include "dsv41_engine.h"

namespace axera {

namespace {

std::string join_mega_path(const std::string & base, const std::string & rel) {
    if (rel.empty() || rel[0] == '/' || base.empty()) return rel;
    return (base.back() == '/') ? (base + rel) : (base + "/" + rel);
}

void attach_attn_weight_map(const std::map<std::string, mc_buffer> & src,
                            std::map<std::string, mc_io_tensor> &    in_map) {
    for (const auto & [wn, wb] : src) {
        if (!wb.ptr) continue;
        if (wn == "hc")        in_map["a_hc"]   = { wb.ptr, wb.bytes };
        else if (wn == "base") in_map["a_base"] = { wb.ptr, wb.bytes };
        else if (wn == "gain") in_map["a_gain"] = { wb.ptr, wb.bytes };
        else if (wn == "norm") in_map["a_norm"] = { wb.ptr, wb.bytes };
        else                   in_map[wn]       = { wb.ptr, wb.bytes };
    }
}

void attach_kv_pool_io(const dsv41_persistent_kv_pool &      kv_pool,
                       int                                   layer,
                       std::map<std::string, mc_io_tensor> & in_map,
                       std::map<std::string, mc_io_tensor> & out_map) {
    if (layer < 0 || layer >= DSV41_LAYERS || !kv_pool.allocated) return;
    const auto & e = kv_pool.layers[layer];
    auto bind_kv = [&](const char * n_dat, const char * n_sc, const mc_buffer & dat, const mc_buffer & sc) {
        if (!dat.ptr) return;
        in_map[n_dat]  = { dat.ptr, dat.bytes };
        out_map[n_dat] = { dat.ptr, dat.bytes };
        in_map[n_sc]   = { sc.ptr, sc.bytes };
        out_map[n_sc]  = { sc.ptr, sc.bytes };
    };
    bind_kv("swa",   "swa_scale",   e.swa,   e.swa_scale);
    bind_kv("main",  "main_scale",  e.main,  e.main_scale);
    bind_kv("index", "index_scale", e.index, e.index_scale);
    if (e.swa_start.ptr) {
        in_map["swa_start_addr"]       = { e.swa_start.ptr, e.swa_start.bytes };
        in_map["swa_scale_start_addr"] = { e.swa_scale_start.ptr, e.swa_scale_start.bytes };
    }
    if (e.main_start.ptr) {
        in_map["main_start_addr"]       = { e.main_start.ptr, e.main_start.bytes };
        in_map["main_scale_start_addr"] = { e.main_scale_start.ptr, e.main_scale_start.bytes };
    }
    if (e.index_start.ptr) {
        in_map["index_start_addr"]       = { e.index_start.ptr, e.index_start.bytes };
        in_map["index_scale_start_addr"] = { e.index_scale_start.ptr, e.index_scale_start.bytes };
    }
}

}  // namespace

size_t dsv41_mega_kernel_input_bytes(const mc_kernel_handle * kh, const char * name) {
    if (!kh || !name) return 0;
    for (size_t i = 0; i < kh->input_names.size() && i < kh->input_bytes.size(); ++i) {
        if (kh->input_names[i] == name) return kh->input_bytes[i];
    }
    return 0;
}

bool dsv41_mega_read_template_pair(const std::string &    base_dir,
                                   const std::string &    axmodel_rel,
                                   const std::string &    patch_table_rel,
                                   bool                   is_host_sim,
                                   std::vector<uint8_t> & out_blob,
                                   std::string &          out_table) {
    const std::string full_path = join_mega_path(base_dir, axmodel_rel);
    std::ifstream     in(full_path, std::ios::binary | std::ios::ate);
    if (!in.good()) {
        if (!is_host_sim) {
            std::fprintf(stderr, "[dsv41-mega] ERROR: failed opening template '%s'\n", full_path.c_str());
            return false;
        }
        out_blob = { 1u, 2u, 3u, 4u };
        out_table.clear();
        return true;
    }
    const std::streamsize sz = in.tellg();
    if (sz <= 0) return false;
    in.seekg(0, std::ios::beg);
    out_blob.resize(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char *>(out_blob.data()), sz)) return false;

    const std::string tbl_path = join_mega_path(base_dir, patch_table_rel);
    std::ifstream     tf(tbl_path);
    if (!tf.good()) {
        std::fprintf(stderr, "[dsv41-mega] ERROR: failed opening patch_table '%s'\n", tbl_path.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << tf.rdbuf();
    out_table = oss.str();
    return true;
}

bool dsv41_mega_instantiate_handle(mc_device_runtime &          rt,
                                   int                          local_rank,
                                   int                          global_rank,
                                   const std::string &          role_name,
                                   const std::string &          label_path,
                                   const std::vector<uint8_t> & tmpl_blob,
                                   const std::string &          patch_table_text,
                                   int                          expected_sites,
                                   uint16_t                     sig_base,
                                   mc_kernel_handle &           out_handle) {
    std::vector<uint8_t> patched = tmpl_blob;
    if (!patch_table_text.empty()) {
        const int exp = (expected_sites >= 0) ? expected_sites : 0;
        if (!patch_neulink_axmodel_blob(patched, patch_table_text, global_rank,
                                        rt.shmem_patch_addrs(false), exp,
                                        &rt.shmem_patch_addrs(true), sig_base)) {
            std::fprintf(stderr, "[dsv41-mega] ERROR: patch failed role='%s' rank=%d sig_base=%u\n",
                         role_name.c_str(), global_rank, static_cast<unsigned>(sig_base));
            return false;
        }
    }
    return rt.load_kernel_from_mem(local_rank, role_name, label_path,
                                   patched.data(), patched.size(), /*neulink_fused=*/true, out_handle);
}

void dsv41_mega_attach_layer_weights(std::map<std::string, mc_io_tensor> & in_map,
                                     const dsv41_rank_weights *            rw,
                                     int                                   layer,
                                     bool                                  use_tp4_attn) {
    if (!rw || layer < 0 || layer >= DSV41_LAYERS) return;
    attach_attn_weight_map(rw->attn[layer], in_map);
    if (use_tp4_attn) attach_attn_weight_map(rw->attn_tp4[layer], in_map);

    // Blueprint canonical MoE IO aliases (hc is BF16 with no m_hc_scale).
    for (const auto & [wn, wb] : rw->moe[layer]) {
        if (!wb.ptr) continue;
        if (wn == "hc")                         in_map["m_hc"]                 = { wb.ptr, wb.bytes };
        else if (wn == "base")                  in_map["m_base"]               = { wb.ptr, wb.bytes };
        else if (wn == "gain")                  in_map["m_gain"]               = { wb.ptr, wb.bytes };
        else if (wn == "norm")                  in_map["m_norm"]               = { wb.ptr, wb.bytes };
        else if (wn == "router_bf16")           in_map["router"]               = { wb.ptr, wb.bytes };
        else if (wn == "router_shared_gate_up") in_map["shared_gate_up"]       = { wb.ptr, wb.bytes };
        else if (wn == "router_shared_scale")   in_map["shared_gate_up_scale"] = { wb.ptr, wb.bytes };
        else                                    in_map[wn]                     = { wb.ptr, wb.bytes };
    }
}

void dsv41_mega_attach_sym_and_kv_io(const mc_kernel_handle &              kh,
                                     const mc_device_runtime &             rt,
                                     const dsv41_persistent_kv_pool &      kv_pool,
                                     int                                   layer,
                                     void *                                dummy_ptr,
                                     std::map<std::string, mc_io_tensor> & in_map,
                                     std::map<std::string, mc_io_tensor> & out_map) {
    auto bind_sym = [&](const char * nm, void * ptr, size_t cap_bytes) {
        if (!ptr || cap_bytes == 0) return;
        in_map[nm]  = { ptr, cap_bytes };
        out_map[nm] = { ptr, cap_bytes };
    };
    bind_sym("attn_u8",      rt.shmem_mega_attn_pkt(), rt.shmem_mega_attn_pkt_bytes());
    bind_sym("attn_bf16",    rt.shmem_mega_attn_pkt(), rt.shmem_mega_attn_pkt_bytes());
    bind_sym("attn_fp32",    rt.shmem_mega_attn_pkt(), rt.shmem_mega_attn_pkt_bytes());
    bind_sym("attn_i32",     rt.shmem_mega_attn_pkt(), rt.shmem_mega_attn_pkt_bytes());
    bind_sym("moe_x",        rt.shmem_mega_moe_pkt(),  rt.shmem_mega_moe_pkt_bytes());
    bind_sym("moe_i32",      rt.shmem_mega_moe_pkt(),  rt.shmem_mega_moe_pkt_bytes());
    bind_sym("sync_buf",     rt.shmem_mega_sync_buf(), rt.shmem_mega_sync_buf_bytes());
    bind_sym("attn_partial",    rt.shmem_attn_partial(),  rt.shmem_partial_bytes());
    bind_sym("moe_partial",     rt.shmem_moe_partial(),   rt.shmem_moe_partial_bytes());
    bind_sym("moe_partial_ddr", rt.shmem_moe_partial(),   rt.shmem_moe_partial_bytes());

    attach_kv_pool_io(kv_pool, layer, in_map, out_map);

    if (!dummy_ptr) return;
    // Only NeuLink hardware signal placeholders may auto-bind to dummy_ptr so any real missing IO fails fast.
    auto is_neulink_sig = [](const std::string & nm) -> bool {
        static constexpr const char * kSigs[18] = {
            "even_s1_a", "even_s1_b", "even_s2_a", "even_s2_b",
            "odd_s1_a",  "odd_s1_b",  "odd_s2_a",  "odd_s2_b",
            "v2_cw_0",   "v2_ccw_0",  "v2_cw_1",   "v2_ccw_1",   "v2_cw_2", "v2_ccw_2",
            "pf_ag1_r1_cw", "pf_ag1_r1_ccw", "pf_ag1_r2_cw", "pf_ag1_r2_ccw",
        };
        for (const char * s : kSigs) {
            if (nm == s) return true;
        }
        return false;
    };
    for (size_t i = 0; i < kh.input_names.size() && i < kh.input_bytes.size(); ++i) {
        if (in_map.find(kh.input_names[i]) == in_map.end() && is_neulink_sig(kh.input_names[i])) {
            in_map[kh.input_names[i]] = { dummy_ptr, kh.input_bytes[i] };
        }
    }
    for (size_t i = 0; i < kh.output_names.size() && i < kh.output_bytes.size(); ++i) {
        if (out_map.find(kh.output_names[i]) == out_map.end() && is_neulink_sig(kh.output_names[i])) {
            out_map[kh.output_names[i]] = { dummy_ptr, kh.output_bytes[i] };
        }
    }
}

}  // namespace axera
