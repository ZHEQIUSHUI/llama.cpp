// Axera NPU backend: DeepSeek-V4.1-Flash 4-chip TP4+EP4 + CED + DSpark planner and executor.
#include "dsv41_plan.h"
#include <mutex>

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif
#include <future>
#include <unordered_map>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace axera {

dsv41_layer_spec dsv41_describe_layer(int layer) {
    dsv41_layer_spec s;
    s.layer         = layer;
    s.is_dspark_tap = (layer >= 37 && layer <= 39);
    if (layer < 2) {
        s.mode = dsv41_layer_mode::SWA;
        return s;
    }
    if (layer < 20) {
        s.ratio = 2;
        if (layer == 2 || layer == 8 || layer == 14) {
            s.mode             = dsv41_layer_mode::FULL;
            s.kv_source        = layer;
            s.selection_source = layer;
        } else {
            s.mode             = dsv41_layer_mode::REUSE_R2;
            s.kv_source        = layer < 8 ? 2 : (layer < 14 ? 8 : 14);
            s.selection_source = s.kv_source;
        }
        return s;
    }
    s.ratio     = 1;
    s.kv_source = 20;
    if (layer == 20) {
        s.mode             = dsv41_layer_mode::PUBLISH;
        s.selection_source = 20;
    } else if (layer == 24 || layer == 28 || layer == 32 || layer == 36) {
        s.mode             = dsv41_layer_mode::REINDEX;
        s.selection_source = layer;
    } else {
        s.mode             = dsv41_layer_mode::REUSE_R1;
        s.selection_source = layer < 24 ? 20 : (layer < 28 ? 24 : (layer < 32 ? 28 : (layer < 36 ? 32 : 36)));
    }
    return s;
}

const char * dsv41_layer_role_prefix(dsv41_layer_mode mode) {
    switch (mode) {
        case dsv41_layer_mode::SWA:      return "attn_swa";
        case dsv41_layer_mode::FULL:     return "attn_full";
        case dsv41_layer_mode::REUSE_R2: return "attn_reuse_r2";
        case dsv41_layer_mode::PUBLISH:  return "attn_publish";
        case dsv41_layer_mode::REINDEX:  return "attn_reindex";
        case dsv41_layer_mode::REUSE_R1: return "attn_reuse_r1";
    }
    return "attn_swa";
}


vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world) {
    vocab_shard_top1 best = rank_top1[0];
    for (int r = 1; r < world; ++r) {
        if (rank_top1[r].val > best.val) {
            best = rank_top1[r];
        }
    }
    return best;
}


int dsv41_load_threads() {
    if (const char * env = std::getenv("GGML_AXERA_LOAD_THREADS")) {
        const int v = std::atoi(env);
        if (v >= 1 && v <= 64) return v;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(hw > 0 ? static_cast<int>(hw) : 4, 1, 12);
}

int dsv41_bucket_index(int rows) {
    if (rows <= 8) return 0;
    if (rows <= 16) return 1;
    if (rows <= 32) return 2;
    if (rows <= 64) return 3;
    if (rows <= 128) return 4;
    return 5;
}

int dsv41_exact_bucket_index(int rows) {
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (DSV41_BUCKET_ROWS[bi] == rows) return bi;
    }
    return dsv41_bucket_index(rows);
}

dsv41_tribucket_plan dsv41_plan_tribucket_steps(int  start_pos,
                                                int  n_tokens,
                                                int  context_len,
                                                int  max_bucket,
                                                bool zero_replay_carry,
                                                int  max_final_bucket) {
    dsv41_tribucket_plan plan;
    plan.start_pos   = start_pos;
    plan.n_tokens    = n_tokens;
    plan.context_len = context_len;
    if (context_len <= 0 || start_pos < 0 || n_tokens <= 0 || start_pos + n_tokens > context_len) {
        plan.ok = false;
        return plan;
    }
    int cap = 32;
    if (max_bucket <= 8) cap = 8;
    else if (max_bucket <= 16) cap = 16;
    else if (max_bucket <= 32) cap = 32;
    else if (max_bucket <= 64) cap = 64;
    else if (max_bucket <= 128) cap = 128;
    else cap = 256;

    const int final_cap = (max_final_bucket > 0 && max_final_bucket < cap) ? max_final_bucket : cap;

    int cur_pos   = start_pos;
    int remaining = n_tokens;
    while (remaining > 0) {
        const int carry      = zero_replay_carry ? 0 : (cur_pos & 1);
        const int step_start = cur_pos - carry;
        const int max_new    = cap - carry;
        int       take       = std::min(remaining, max_new);
        if (take == remaining && carry + take > final_cap && remaining > (final_cap - carry)) {
            const int leave = std::max(1, std::min(final_cap - carry, 32));
            const int big   = remaining - leave;
            if (big > 0) {
                take = std::min(big, max_new);
            }
        }
        const int total_rows = carry + take;
        const int bi         = dsv41_bucket_index(total_rows);

        dsv41_tribucket_step st;
        st.start_pos      = step_start;
        st.valid_tokens   = take;
        st.replay_tokens  = carry;
        st.bucket_idx     = bi;
        st.bucket_rows    = DSV41_BUCKET_ROWS[bi];
        plan.steps.push_back(st);

        cur_pos   += take;
        remaining -= take;
    }
    plan.end_pos           = cur_pos;
    plan.end_carry_pending = ((cur_pos & 1) != 0);
    plan.ok                = true;
    return plan;
}

namespace {

bool extract_json_string_after(const std::string & text, size_t start, const char * key, std::string & val, size_t limit) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat, start);
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find('"', pos + 1);
    if (pos == std::string::npos || pos >= limit) return false;
    const size_t end = text.find('"', pos + 1);
    if (end == std::string::npos || end >= limit) return false;
    val = text.substr(pos + 1, end - pos - 1);
    return true;
}

bool extract_json_bool_after(const std::string & text, size_t start, const char * key, bool & val, size_t limit) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat, start);
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= limit) return false;
    ++pos;
    while (pos < limit && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
        ++pos;
    }
    if (pos + 4 <= limit && text.compare(pos, 4, "true") == 0) {
        val = true;
        return true;
    }
    if (pos + 5 <= limit && text.compare(pos, 5, "false") == 0) {
        val = false;
        return true;
    }
    return false;
}

bool extract_json_int_after(const std::string & text, size_t start, const char * key, int & val, size_t limit) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat, start);
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= limit) return false;
    ++pos;
    while (pos < limit && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
        ++pos;
    }
    if (pos >= limit || (text[pos] != '-' && (text[pos] < '0' || text[pos] > '9'))) return false;
    val = std::atoi(text.c_str() + pos);
    return true;
}

std::string map_attn_mode_suffix(const std::string & mode_val) {
    if (mode_val.rfind("swa_", 0) == 0) return "swa";
    if (mode_val.rfind("full_", 0) == 0) return "full";
    if (mode_val == "reuse_L03") return "reuse_r2";
    if (mode_val.rfind("publish_", 0) == 0) return "publish";
    if (mode_val == "reuse_L21") return "reuse_r1";
    if (mode_val.rfind("reindex_", 0) == 0) return "reindex";
    return {};
}

bool extract_json_int(const std::string & text, const char * key, int & val) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat);
    if (pos == std::string::npos) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == '[')) {
        ++pos;
    }
    if (pos >= text.size() || (text[pos] != '-' && (text[pos] < '0' || text[pos] > '9'))) return false;
    val = std::atoi(text.c_str() + pos);
    return true;
}

bool parse_kv_token(const std::string & entry_key, const std::string & field, std::string & out) {
    const std::string pat = field + "=";
    size_t            pos = 0;
    while (pos < entry_key.size()) {
        size_t next = entry_key.find('|', pos);
        if (next == std::string::npos) next = entry_key.size();
        if (next - pos >= pat.size() && entry_key.compare(pos, pat.size(), pat) == 0) {
            out = entry_key.substr(pos + pat.size(), next - pos - pat.size());
            return true;
        }
        pos = next + 1;
    }
    return false;
}

bool parse_rank_suffix(const std::string & k, const std::string & prefix, int & rank_out) {
    if (k.size() <= prefix.size() || k.compare(0, prefix.size(), prefix) != 0) return false;
    const std::string tail = k.substr(prefix.size());
    for (char c : tail) {
        if (c < '0' || c > '9') return false;
    }
    rank_out = std::atoi(tail.c_str());
    return true;
}

std::string normalize_mega_verify_arch(const std::string & raw) {
    if (raw == "swa_l0" || raw == "swa" || raw == "full" || raw == "reuse_r2" ||
        raw == "publish" || raw == "reindex" || raw == "reuse_r1" || raw == "reuse_r1_finish") {
        return raw;
    }
    if (raw == "swa_moe_mega_verify_l0")              return "swa_l0";
    if (raw == "swa_moe_mega_verify")                 return "swa";
    if (raw == "csa_full_moe_fused_verify")           return "full";
    if (raw == "csa_reuse_r2_moe_mega_verify")        return "reuse_r2";
    if (raw == "csa_publish_moe_mega_verify")         return "publish";
    if (raw == "csa_reindex_moe_mega_verify")         return "reindex";
    if (raw == "csa_reuse_r1_moe_mega_verify")        return "reuse_r1";
    if (raw == "csa_reuse_r1_finish_moe_mega_verify") return "reuse_r1_finish";
    return {};
}

std::string normalize_mega_prefill_arch(const std::string & raw) {
    if (raw == "swa_l0" || raw == "swa" || raw == "full" || raw == "reuse_r2" ||
        raw == "publish" || raw == "publish_kv" || raw == "reindex" || raw == "reuse_r1") {
        return raw;
    }
    if (raw == "swa_attn_mega_prefill_l0")         return "swa_l0";
    if (raw == "swa_attn_mega_prefill")            return "swa";
    if (raw == "csa_full_attn_mega_prefill")       return "full";
    if (raw == "csa_reuse_r2_attn_mega_prefill")   return "reuse_r2";
    if (raw == "csa_publish_attn_mega_prefill")    return "publish";
    if (raw == "csa_publish_kv_only_mega_prefill" ||
        raw == "csa_publish_kv_attn_mega_prefill") return "publish_kv";
    if (raw == "csa_reindex_attn_mega_prefill")    return "reindex";
    if (raw == "csa_reuse_r1_attn_mega_prefill")   return "reuse_r1";
    return {};
}

// Parse Mega-NVFP4 Verify (`B in {2,4,8,16}`) and Prefill (`T=1024/2048/4096`) manifest entries.
bool try_parse_mega_entry(const std::string &              entry_key,
                          const std::string &              k_val,
                          int                              rows,
                          int                              world,
                          const std::string &              filename,
                          const dsv41_neulink_patch_meta & nl_meta,
                          dsv41_aot_manifest &             out) {
    const size_t rpos = k_val.rfind("_r");
    if (rpos == std::string::npos || rpos + 2 >= k_val.size()) return false;
    int rank = -1;
    if (!parse_rank_suffix(k_val, k_val.substr(0, rpos + 2), rank) || rank < 0 || rank >= world) {
        return false;
    }
    std::string stem = k_val.substr(0, rpos);
    auto store_mega = [&](const std::string & role, bool is_prefill) {
        dsv41_neulink_patch_meta m = nl_meta;
        m.neulink_fused            = true;
        if (m.parity.empty())   m.parity   = "mega";
        if (m.sym_slot.empty()) m.sym_slot = "mega";
        if (m.patch_table.empty()) m.patch_table = filename + ".patch_table.txt";
        out.mega_rank_roles[(size_t) rank][role]        = filename;
        out.mega_rank_neulink_meta[(size_t) rank][role] = std::move(m);
        out.has_neulink_fused = true;
        if (is_prefill) out.has_mega_prefill = true;
        else            out.has_mega_verify  = true;
        ++out.mapped_entries;
    };

    // 1. Mega-Prefill MoE (T=2048) and DDR-Accumulate MoE v2 (T=4096 / T=8192 / T=16384)
    if ((stem == "mega_prefill_moe" || stem == "moe_mega_prefill") && (rows == 2048 || rows == 0)) {
        store_mega("mega_prefill_moe", /*is_prefill=*/true);
        return true;
    }
    if ((stem == "mega_prefill_moe" || stem == "moe_mega_prefill" || stem == "moe_mega_prefill_v2") && rows == 4096) {
        store_mega("mega_prefill_moe_4096", /*is_prefill=*/true);
        return true;
    }
    if ((stem == "mega_prefill_moe" || stem == "moe_mega_prefill" || stem == "moe_mega_prefill_v2") && rows == 8192) {
        store_mega("mega_prefill_moe_8192", /*is_prefill=*/true);
        return true;
    }
    if ((stem == "mega_prefill_moe" || stem == "moe_mega_prefill" || stem == "moe_mega_prefill_v2") && rows == 16384) {
        store_mega("mega_prefill_moe_16384", /*is_prefill=*/true);
        return true;
    }
    // 2. Mega-Prefill Attn (T=1024)
    if (stem.rfind("mega_prefill_attn_", 0) == 0) {
        const std::string arch = normalize_mega_prefill_arch(stem.substr(18));
        if (!arch.empty()) {
            store_mega("mega_prefill_attn_" + arch, /*is_prefill=*/true);
            return true;
        }
    }
    if (const std::string arch = normalize_mega_prefill_arch(stem); !arch.empty()) {
        store_mega("mega_prefill_attn_" + arch, /*is_prefill=*/true);
        return true;
    }
    // 3. Mega-Verify (B in {2,4,8,16}, req_rows in {4,8} -> T = B * req_rows in {8,16,32,64,128}).
    // Canonical keys from compile_master_mega_aot.py: k={stem}_r{rank}|B={B}|T={B*req_rows}.
    int         batch_b  = 0;
    int         req_rows = 0;
    std::string kv_val;
    if (parse_kv_token(entry_key, "B", kv_val)) batch_b  = std::atoi(kv_val.c_str());
    if (parse_kv_token(entry_key, "R", kv_val)) req_rows = std::atoi(kv_val.c_str());
    auto valid_b = [](int b) { return b == 2 || b == 4 || b == 8 || b == 16; };
    auto resolve_req_rows = [&](int b, bool stem_v8) -> int {
        if (req_rows == 4 || req_rows == 8) return req_rows;
        if (b > 0 && rows > 0 && (rows % b) == 0 && (rows / b == 4 || rows / b == 8)) return rows / b;
        return stem_v8 ? 8 : 4;
    };
    auto make_verify_role = [](const std::string & arch, int b, int rr) {
        return "mega_verify_" + arch + "_b" + std::to_string(b) + (rr == 8 ? "_v8" : "");
    };
    {
        std::string sub     = (stem.rfind("mega_verify_", 0) == 0) ? stem.substr(12) : stem;
        bool        stem_v8 = false;
        auto strip_ver = [&]() {
            if (sub.size() > 3 && (sub.compare(sub.size() - 3, 3, "_v8") == 0 || sub.compare(sub.size() - 3, 3, "_r8") == 0)) {
                stem_v8 = true;
                sub.resize(sub.size() - 3);
            } else if (sub.size() > 3 && (sub.compare(sub.size() - 3, 3, "_v4") == 0 || sub.compare(sub.size() - 3, 3, "_r4") == 0)) {
                sub.resize(sub.size() - 3);
            }
        };
        strip_ver();
        for (int cand_b : { 16, 8, 4, 2 }) {
            const std::string bsfx = "_b" + std::to_string(cand_b);
            if (sub.size() > bsfx.size() && sub.compare(sub.size() - bsfx.size(), bsfx.size(), bsfx) == 0) {
                if (batch_b == 0) batch_b = cand_b;
                sub.resize(sub.size() - bsfx.size());
                break;
            }
        }
        strip_ver();
        if (batch_b == 0 && rows > 0) {
            const int div = stem_v8 ? 8 : 4;
            if ((rows % div) == 0 && valid_b(rows / div)) batch_b = rows / div;
        }
        const int         rr   = resolve_req_rows(batch_b, stem_v8);
        const std::string arch = normalize_mega_verify_arch(sub);
        if (!arch.empty() && valid_b(batch_b) && (rr == 4 || rr == 8)) {
            store_mega(make_verify_role(arch, batch_b, rr), /*is_prefill=*/false);
            return true;
        }
    }
    return false;
}

}  // namespace

bool dsv41_parse_aot_manifest_json(const std::string & json_text, int world, dsv41_aot_manifest & out) {
    out = {};
    if (world <= 0) world = 1;
    out.rank_roles.resize((size_t) world);
    out.rank_neulink_meta.resize((size_t) world);
    out.mega_rank_roles.resize((size_t) world);
    out.mega_rank_neulink_meta.resize((size_t) world);

    extract_json_int(json_text, "schema_version", out.schema_version);
    extract_json_int(json_text, "contexts", out.context_len);
    out.dspark_v2 = (json_text.find("\"dspark_v2\": true") != std::string::npos) ||
                    (json_text.find("\"dspark_v2\":true") != std::string::npos);

    const size_t entries_key = json_text.find("\"entries\"");
    if (entries_key == std::string::npos) return false;
    const size_t entries_open = json_text.find('{', entries_key);
    if (entries_open == std::string::npos) return false;

    // Locate matching closing brace of "entries" object.
    int    depth       = 0;
    size_t entries_end = std::string::npos;
    for (size_t i = entries_open; i < json_text.size(); ++i) {
        if (json_text[i] == '{') ++depth;
        else if (json_text[i] == '}') {
            if (--depth == 0) {
                entries_end = i;
                break;
            }
        }
    }
    if (entries_end == std::string::npos) return false;

    size_t pos = entries_open + 1;
    while (pos < entries_end) {
        const size_t q0 = json_text.find("\"k=", pos);
        if (q0 == std::string::npos || q0 >= entries_end) break;
        const size_t q1 = json_text.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= entries_end) break;
        const std::string entry_key = json_text.substr(q0 + 1, q1 - q0 - 1);

        const size_t obj_open = json_text.find('{', q1 + 1);
        if (obj_open == std::string::npos || obj_open >= entries_end) break;
        const size_t obj_close = json_text.find('}', obj_open + 1);
        if (obj_close == std::string::npos || obj_close > entries_end) break;

        std::string filename;
        if (extract_json_string_after(json_text, obj_open, "filename", filename, obj_close)) {
            dsv41_neulink_patch_meta nl_meta;
            bool                     is_nl_fused = false;
            if (extract_json_bool_after(json_text, obj_open, "neulink_fused", is_nl_fused, obj_close) && is_nl_fused) {
                nl_meta.neulink_fused = true;
                extract_json_string_after(json_text, obj_open, "neulink_parity", nl_meta.parity, obj_close);
                extract_json_string_after(json_text, obj_open, "neulink_sym_slot", nl_meta.sym_slot, obj_close);
                extract_json_string_after(json_text, obj_open, "patch_table", nl_meta.patch_table, obj_close);
                extract_json_int_after(json_text, obj_open, "patch_sites", nl_meta.patch_sites, obj_close);
            }
            extract_json_int_after(json_text, obj_open, "slot_cap", nl_meta.slot_cap, obj_close);
            auto record_nl_meta = [&](int rank_idx, const std::string & role_name, const std::string & fallback_parity) {
                if (!nl_meta.neulink_fused) return;
                dsv41_neulink_patch_meta m = nl_meta;
                if (m.parity.empty()) m.parity = fallback_parity;
                if (m.sym_slot.empty()) m.sym_slot = (m.parity == "both") ? "both" : ((m.parity == "odd") ? "moe" : "attn");
                if (rank_idx >= 0 && rank_idx < world) {
                    out.rank_neulink_meta[(size_t) rank_idx][role_name] = std::move(m);
                } else {
                    out.shared_neulink_meta[role_name] = std::move(m);
                }
                out.has_neulink_fused = true;
            };

            std::string k_val, t_val, mode_val;
            if (parse_kv_token(entry_key, "k", k_val)) {
                const int rows = parse_kv_token(entry_key, "T", t_val) ? std::atoi(t_val.c_str()) : 0;
                if (try_parse_mega_entry(entry_key, k_val, rows, world, filename, nl_meta, out)) {
                    pos = obj_close + 1;
                    continue;
                }
            }
            if (parse_kv_token(entry_key, "k", k_val) && parse_kv_token(entry_key, "T", t_val)) {
                const int rows = std::atoi(t_val.c_str());
                if (rows == 2048) {
                    int         rank = -1;
                    std::string parity_val;
                    if (parse_rank_suffix(k_val, "moe_prefill_opt_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["moe_t2048"] = filename;
                        record_nl_meta(rank, "moe_t2048", "odd");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "moe_prefill_sp4_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["moe_sp4_t2048"] = filename;
                        record_nl_meta(rank, "moe_sp4_t2048", "odd");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "neulink_add_even_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "neulink_add_even_t2048";
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "even");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "neulink_add_r", rank) && rank >= 0 && rank < world &&
                               parse_kv_token(entry_key, "parity", parity_val) && parity_val == "even") {
                        const std::string role = "neulink_add_even_t2048";
                        if (!out.rank_roles[(size_t) rank].count(role)) {
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    }
                } else if (rows == 1024) {
                    int rank = -1;
                    if (parse_rank_suffix(k_val, "moe_prefill_sp4_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["moe_sp4_t1024"] = filename;
                        record_nl_meta(rank, "moe_sp4_t1024", "odd");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "neulink_add_even_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["neulink_add_even_t1024"] = filename;
                        record_nl_meta(rank, "neulink_add_even_t1024", "even");
                        ++out.mapped_entries;
                    }
                } else if (rows == 5 || rows == 7 || rows == 20 || rows == 40) {
                    const std::string tsfx = "_t" + std::to_string(rows);
                    int rank = -1;
                    if (parse_rank_suffix(k_val, "mtp_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_3l_super_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_3l_super" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_batched_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_batched_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_batched8_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_batched8_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_head_mxfp8_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["mtp_head_mxfp8" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_head_fused_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["mtp_head_fused" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_head_mxfp8") {
                        out.shared_roles["mtp_head_mxfp8" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_head_fused") {
                        out.shared_roles["mtp_head_fused" + tsfx] = filename;
                        ++out.mapped_entries;
                    }
                } else if (rows == 1 || rows == 4 || rows == 6 || rows == 8 || rows == 16 || rows == 56 || rows == 32 || rows == 64 || rows == 128 || rows == 256 || rows == 280 || rows == 512) {
                    const std::string tsfx = "_t" + std::to_string(rows);
                    int               rank = -1;
                    std::string       parity_val;
                    if (parse_rank_suffix(k_val, "moe_prefill_opt_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "moe" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "odd");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "moe_opt_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "moe" + tsfx;
                            if (out.rank_roles[(size_t) rank].find(role) == out.rank_roles[(size_t) rank].end() ||
                                nl_meta.neulink_fused) {
                                out.rank_roles[(size_t) rank][role] = filename;
                                record_nl_meta(rank, role, "odd");
                            }
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "layer_fused_r", rank) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (rank >= 0 && rank < world && !ms.empty()) {
                            const std::string role = "layer_fused_" + ms + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "both");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "layer_fused_carry_r", rank) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (rank >= 0 && rank < world && mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "layer_fused_carry_full" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "both");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (k_val.rfind("sb_", 0) == 0) {
                        static const char * kSbNames[7] = {
                            "sb_swa2", "sb_full_r2", "sb_carry_full_r2",
                            "sb_reuse3_r2", "sb_pub_r3", "sb_reidx_r3", "sb_reidx_r3_tap",
                        };
                        for (const char * sb : kSbNames) {
                            const std::string pfx = std::string(sb) + "_r";
                            if (parse_rank_suffix(k_val, pfx, rank) && rank >= 0 && rank < world) {
                                const std::string role = std::string(sb) + tsfx;
                                out.rank_roles[(size_t) rank][role] = filename;
                                record_nl_meta(rank, role, "both");
                                if (std::string(sb) == "sb_carry_full_r2") out.has_batched_attn_carry = true;
                                if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                                ++out.mapped_entries;
                                break;
                            }
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_even_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_even" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_odd_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_odd" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "odd");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "sp4_c2c_shift_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "sp4_c2c_shift" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "sp4_c2c_ag_320k_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "sp4_c2c_ag_320k" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "sp4_c2c_r3_to_r0_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "sp4_c2c_r3_to_r0" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "sp4_c2c_r3_to_all_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "sp4_c2c_r3_to_all" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_r", rank) &&
                               parse_kv_token(entry_key, "parity", parity_val) &&
                               (parity_val == "even" || parity_val == "odd")) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_" + parity_val + tsfx;
                            // Explicit neulink_add_even_r*/neulink_add_odd_r* entries
                            // take precedence over legacy neulink_add_r*|parity=* entries regardless of JSON key order.
                            if (!out.rank_roles[(size_t) rank].count(role)) {
                                out.rank_roles[(size_t) rank][role] = filename;
                                record_nl_meta(rank, role, parity_val);
                                ++out.mapped_entries;
                            }
                        }
                    } else if (parse_rank_suffix(k_val, "lm_head_fused_mxfp8_r", rank) ||
                               parse_rank_suffix(k_val, "lmh_mxfp8_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["lm_head_fused_mxfp8" + tsfx] = filename;
                            out.has_mxfp8_lm_head = true;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "lm_head_fused_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            std::string prec_val;
                            parse_kv_token(entry_key, "prec", prec_val);
                            if (prec_val == "mxfp8") {
                                out.rank_roles[(size_t) rank]["lm_head_fused_mxfp8" + tsfx] = filename;
                                out.has_mxfp8_lm_head = true;
                            } else {
                                out.rank_roles[(size_t) rank]["lm_head_fused" + tsfx] = filename;
                            }
                            ++out.mapped_entries;
                        }
                    } else if ((k_val == "attention_batched_opt_carry" || k_val == "attention_prefill_opt_carry") &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "attn_batched_carry_full" + tsfx;
                            out.shared_roles[role]    = filename;
                            record_nl_meta(-1, role, "even");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((parse_rank_suffix(k_val, "attention_batched_opt_carry_r", rank) ||
                                parse_rank_suffix(k_val, "attention_prefill_opt_carry_r", rank)) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (rank >= 0 && rank < world && mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "attn_batched_carry_full" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((k_val == "attention_batched_opt" || k_val == "attention_prefill_opt") &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (!ms.empty()) {
                            const std::string role = "attn_batched_" + ms + tsfx;
                            out.shared_roles[role] = filename;
                            record_nl_meta(-1, role, "even");
                            out.has_batched_attn   = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((parse_rank_suffix(k_val, "attention_batched_opt_r", rank) ||
                                parse_rank_suffix(k_val, "attention_prefill_opt_r", rank)) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (rank >= 0 && rank < world && !ms.empty()) {
                            const std::string role = "attn_batched_" + ms + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            out.has_batched_attn = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "mtp_attn_batched8" || k_val == "dspark_mtp_attn_batched8_c4") {
                        out.shared_roles["dspark_mtp_attn_batched8" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_attn_batched" || k_val == "dspark_mtp_attn_batched_c4") {
                        out.shared_roles["dspark_mtp_attn_batched" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "dspark_main_proj" || k_val == "dspark_main_proj_c4") {
                        out.shared_roles["dspark_main_proj" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "sp4_emb_bcast4") {
                        out.shared_roles["sp4_emb_bcast4" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "sp4_kv_append" && parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (!ms.empty()) {
                            out.shared_roles["sp4_kv_append_" + ms + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "sp4_attn_rep_carry" && parse_kv_token(entry_key, "mode", mode_val)) {
                        if (mode_val.rfind("full_", 0) == 0) {
                            out.shared_roles["sp4_attn_rep_carry_full" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "sp4_attn_rep" && parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (!ms.empty()) {
                            out.shared_roles["sp4_attn_rep_" + ms + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "dspark_mtp_attn_c4") {
                        out.shared_roles["dspark_mtp_attn" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_moe_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_moe" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "mtp_head_mxfp8_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_head_mxfp8" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "mtp_head_fused_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_head_fused" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    }
                }
            }
        }
        pos = obj_close + 1;
    }

    const bool has_explicit_2d_false =
        (json_text.find("\"rep_weights_2d\": false") != std::string::npos) ||
        (json_text.find("\"rep_weights_2d\":false") != std::string::npos);
    out.mega_rep_weights_2d = out.has_mega_prefill && !has_explicit_2d_false;
    return out.mapped_entries > 0;
}

dsv41_lm_head_fmt dsv41_resolve_lm_head_fmt_from_env() {
    if (const char * e = std::getenv("GGML_AXERA_LM_HEAD_FMT")) {
        if (std::strcmp(e, "mxfp8") == 0 || std::strcmp(e, "MXFP8") == 0) return dsv41_lm_head_fmt::MXFP8;
        if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) return dsv41_lm_head_fmt::BF16;
    }
    return dsv41_lm_head_fmt::AUTO;
}

dsv41_weight_precision dsv41_resolve_precision_from_env() {
    if (const char * e = std::getenv("GGML_AXERA_DSV41_PRECISION")) {
        if (std::strcmp(e, "native") == 0 || std::strcmp(e, "NATIVE") == 0) return dsv41_weight_precision::NATIVE;
        if (std::strcmp(e, "mxfp4") == 0 || std::strcmp(e, "MXFP4") == 0) return dsv41_weight_precision::MXFP4;
        if (std::strcmp(e, "hybrid4") == 0 || std::strcmp(e, "HYBRID4") == 0) return dsv41_weight_precision::HYBRID4;
        if (std::strcmp(e, "nvfp4") == 0 || std::strcmp(e, "NVFP4") == 0) return dsv41_weight_precision::NVFP4;
    }
    return dsv41_weight_precision::NVFP4;
}

bool dsv41_mb_mega_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MB_MEGA");
    return e && e[0] == '1' && e[1] == '\0';
}

int dsv41_mb_mega_req_rows_env() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MB_REQ_ROWS");
    if (!e || !e[0]) return 0;
    const int v = std::atoi(e);
    return (v == 4 || v == 8) ? v : 0;
}

int dsv41_fixed_draft_k_env() {
    const char * e = std::getenv("GGML_AXERA_DSV41_FIXED_DRAFT_K");
    if (!e || !e[0]) return 0;
    const int v = std::atoi(e);
    return (v == 3 || v == 5 || v == 7) ? v : 0;
}

bool dsv41_mega_prefill_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL");
    return e && e[0] == '1' && e[1] == '\0';
}

bool dsv41_mega_prefill_t4096_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL_T4096");
    if (!e || !e[0]) return true;
    return e[0] != '0';
}

bool dsv41_mega_prefill_t8192_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    return e && e[0] == '1' && e[1] == '\0';
}

bool dsv41_mega_prefill_t16384_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
    return e && e[0] == '1' && e[1] == '\0';
}

bool dsv41_ced_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_CED");
    if (!e || !e[0]) return true;
    return e[0] != '0';
}

std::string dsv41_resolve_mega_dir(const std::string & base_dir) {
    if (const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_DIR"); e && e[0]) {
        return std::string(e);
    }
    if (!base_dir.empty()) {
        const std::string sub = (base_dir.back() == '/') ? (base_dir + "mega_nvfp4") : (base_dir + "/mega_nvfp4");
        std::ifstream probe(sub + "/manifest.json");
        if (probe.good()) return sub;
    }
    return {};
}

int dsv41_adaptive_draft_k(int active_seqs, int user_n_max, bool mb_mega_active,
                           int mb_req_rows, int mb_max_seqs) {
    if (active_seqs <= 1) {
        const int max_cap = (user_n_max > DSV41_DSPARK_BLOCK_SIZE) ? 7 : DSV41_DSPARK_BLOCK_SIZE;
        int       k       = std::clamp(user_n_max, 0, max_cap);
        const int fixed_k = dsv41_fixed_draft_k_env();
        if (fixed_k > 0) k = std::min(k, fixed_k);
        return k;
    }
    if (mb_mega_active) {
        const int seq_cap = std::max(8, mb_max_seqs);
        if (active_seqs > seq_cap) return 0;
        const int rr = (mb_req_rows >= 8) ? 8 : 4;
        return std::clamp(user_n_max, 0, rr - 1);
    }
    if (active_seqs > 8) return 0;
    const int base_max = std::clamp(user_n_max, 0, DSV41_DSPARK_BLOCK_SIZE);
    // Legacy SB Pareto (N=2..8): {5, 3, 0}.
    const std::array<int, 3> tbl = { 5, 3, 0 };
    const int tier = (active_seqs == 2) ? 0 : (active_seqs <= 4 ? 1 : 2);
    return std::min(base_max, tbl[(size_t) tier]);
}

namespace {
std::mutex                    g_dspark_cb_mu;
dsv41_dspark_draft_callbacks  g_dspark_cbs;

int dspark_c_available() {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    if (!g_dspark_cbs.available || !g_dspark_cbs.user_data) return 0;
    return g_dspark_cbs.available(g_dspark_cbs.user_data);
}

int dspark_c_draft(int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                   int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (!cbs.draft || !cbs.user_data) return 0;
    return cbs.draft(cbs.user_data, seq_id, prompt_tokens, n_prompt, anchor_token, anchor_pos, n_max, out_drafts);
}

void dspark_c_on_accept(int32_t seq_id, int32_t n_accepted) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.on_accept && cbs.user_data) {
        cbs.on_accept(cbs.user_data, seq_id, n_accepted);
    }
}

void dspark_c_on_reset(int32_t seq_id, int32_t pos_from) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.on_reset && cbs.user_data) {
        cbs.on_reset(cbs.user_data, seq_id, pos_from);
    }
}

void dspark_c_draft_batch(int32_t n_seqs,
                          const int32_t * seq_ids,
                          const int32_t * const * prompt_tokens,
                          const int32_t * n_prompts,
                          const int32_t * anchor_tokens,
                          const int32_t * anchor_pos,
                          const int32_t * n_max_per_seq,
                          int32_t * const * out_drafts,
                          int32_t * out_n_drafts) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.draft_batch && cbs.user_data) {
        cbs.draft_batch(cbs.user_data, n_seqs, seq_ids, prompt_tokens, n_prompts,
                        anchor_tokens, anchor_pos, n_max_per_seq, out_drafts, out_n_drafts);
        return;
    }
    if (!cbs.draft || !cbs.user_data || !out_n_drafts) return;
    for (int32_t i = 0; i < n_seqs; ++i) {
        out_n_drafts[i] = cbs.draft(cbs.user_data, seq_ids[i],
                                    prompt_tokens ? prompt_tokens[i] : nullptr,
                                    n_prompts ? n_prompts[i] : 0,
                                    anchor_tokens[i], anchor_pos[i],
                                    n_max_per_seq[i], out_drafts[i]);
    }
}

struct dsv41_dspark_c_vtable {
    int  (*available)(void);
    int  (*draft)(int32_t, const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t *);
    void (*on_accept)(int32_t, int32_t);
    void (*on_reset)(int32_t, int32_t);
    void (*draft_batch)(int32_t, const int32_t *, const int32_t * const *, const int32_t *,
                        const int32_t *, const int32_t *, const int32_t *,
                        int32_t * const *, int32_t *);
};
const dsv41_dspark_c_vtable g_dspark_c_api = {
    /* .available   = */ dspark_c_available,
    /* .draft       = */ dspark_c_draft,
    /* .on_accept   = */ dspark_c_on_accept,
    /* .on_reset    = */ dspark_c_on_reset,
    /* .draft_batch = */ dspark_c_draft_batch,
};
}  // namespace

void dsv41_register_dspark_draft_callbacks(const dsv41_dspark_draft_callbacks & cbs) {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    g_dspark_cbs = cbs;
}

void dsv41_unregister_dspark_draft_callbacks(void * user_data) {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    if (g_dspark_cbs.user_data == user_data) {
        g_dspark_cbs = {};
    }
}

const void * dsv41_dspark_draft_c_api() {
    return &g_dspark_c_api;
}

std::vector<dsv41_ready_step_group> dsv41_pack_ready_step_groups(
    const std::vector<dsv41_ready_step_desc> & steps,
    int                                        max_sb_rows,
    int                                        max_mega_seqs,
    int                                        max_sb_slots) {
    std::vector<dsv41_ready_step_group> out;
    if (steps.empty()) return out;

    // Keep fallback 12-SB slot cap (e.g. 8) decoupled from Mega-Verify batch cap (e.g. B=16).
    const int sb_slot_cap = std::max(1, max_sb_slots);
    const int sb_cap      = std::max(1, max_sb_rows);
    const int mega_cap    = std::clamp(max_mega_seqs, 0, DSV41_MAX_SLOTS);

    std::vector<int> mega_idx;
    std::vector<int> sb_idx;
    mega_idx.reserve(steps.size());
    sb_idx.reserve(steps.size());
    for (int i = 0; i < (int) steps.size(); ++i) {
        if (steps[(size_t) i].mega_eligible) mega_idx.push_back(i);
        else sb_idx.push_back(i);
    }

    // Only peel out Mega-Verify groups when >= 2 eligible sequences can batch together.
    if (mega_cap < 2 || mega_idx.size() < 2u) {
        mega_idx.clear();
        sb_idx.clear();
        for (int i = 0; i < (int) steps.size(); ++i) sb_idx.push_back(i);
    }

    for (size_t off = 0; off < mega_idx.size(); ) {
        const size_t rem = mega_idx.size() - off;
        if (rem < 2u) {
            sb_idx.push_back(mega_idx[off++]);
            break;
        }
        const size_t take = std::min<size_t>((size_t) mega_cap, rem);
        dsv41_ready_step_group g;
        g.use_mega = true;
        g.indices.reserve(take);
        for (size_t k = 0; k < take; ++k) {
            const int idx = mega_idx[off + k];
            g.indices.push_back(idx);
            g.span_rows += steps[(size_t) idx].valid_tokens;
        }
        out.push_back(std::move(g));
        off += take;
    }

    for (size_t off = 0; off < sb_idx.size(); ) {
        dsv41_ready_step_group g;
        g.use_mega = false;
        while (off < sb_idx.size()) {
            const int idx = sb_idx[off];
            const int act = steps[(size_t) idx].valid_tokens;
            if (!g.indices.empty() && (g.span_rows + act > sb_cap || (int) g.indices.size() >= sb_slot_cap)) break;
            g.indices.push_back(idx);
            g.span_rows += act;
            ++off;
        }
        out.push_back(std::move(g));
    }
    return out;
}

dsv41_mega_wave_choice dsv41_select_mega_prefill_wave(
    int                          pos_now,
    int                          rem_now,
    int                          reserve_tail,
    bool                         need_logits,
    bool                         use_ced_macro,
    bool                         can_dec_tail,
    int                          ced_margin,
    int                          pos_lim_ced,
    int                          pos_lim_full,
    const dsv41_mega_wave_caps & caps,
    int                          max_pipe_wave) {
    dsv41_mega_wave_choice out{};
    if ((pos_now & 1) != 0 || rem_now < 2048 + reserve_tail) return out;

    auto try_wave = [&](int rows, bool ready_ced, bool ready_full, int flag) -> bool {
        if (rows > max_pipe_wave || rem_now < rows + reserve_tail) return false;
        const bool ced = can_dec_tail || (use_ced_macro && (!need_logits || rem_now >= rows + ced_margin));
        const int  lim = ced ? pos_lim_ced : pos_lim_full;
        if (pos_now + rows > lim) return false;
        if (!(ced ? ready_ced : ready_full)) return false;
        out.wave_rows     = rows;
        out.ced_enc_only  = ced;
        out.sp4_size_flag = flag;
        return true;
    };

    if (try_wave(16384, caps.ready_16384_ced, caps.ready_16384_full, DSV41_SP4_FLAG_MEGA_T16384)) return out;
    if (try_wave(8192,  caps.ready_8192_ced,  caps.ready_8192_full,  DSV41_SP4_FLAG_MEGA_T8192))  return out;
    if (try_wave(4096,  caps.ready_4096_ced,  caps.ready_4096_full,  DSV41_SP4_FLAG_MEGA_T4096))  return out;
    (void) try_wave(2048, /*ready_ced=*/true, /*ready_full=*/true, 0);
    return out;
}

dsv41_macro_tail_plan dsv41_plan_macro_partial_tail(
    int  start_pos,
    int  n_tok,
    int  consumed,
    int  reserve_tail,
    bool need_logits,
    bool use_ced_macro,
    bool can_dec_tail,
    bool mega_full40_ready,
    bool dspark_ready,
    int  pos_lim_ced,
    int  pos_lim_full,
    int  k_sp4_partial_min,
    int  k_ced_dec_tail_rows) {
    dsv41_macro_tail_plan plan{};
    const int pos_now   = start_pos + consumed;
    const int pos_lim_p = use_ced_macro ? pos_lim_ced : pos_lim_full;
    const int rem       = std::min(n_tok - consumed - reserve_tail, std::max(0, pos_lim_p - pos_now));
    if (can_dec_tail) {
        if (rem >= std::max(k_sp4_partial_min, k_ced_dec_tail_rows) && rem < 2048) {
            plan.partial_n     = rem;
            plan.ced_enc_only  = true;
            plan.is_dec_tail   = true;
            plan.dec_tail_rows = k_ced_dec_tail_rows;
        }
        return plan;
    }
    if (rem < k_sp4_partial_min || rem >= 2048) return plan;

    const int  ced_rem  = n_tok - consumed - DSV41_CED_REPLAY_ROWS;
    const bool use_pced = use_ced_macro && (!need_logits || ced_rem >= k_sp4_partial_min);
    const int  p_lim    = std::max(0, (use_pced ? pos_lim_ced : pos_lim_full) - pos_now);
    const int  rem_p    = std::min(rem, p_lim);

    (void) mega_full40_ready;
    int partial_n = 0;
    if (use_pced) {
        partial_n = (std::min(rem_p, need_logits ? ced_rem : rem_p) / 2) * 2;
    } else {
        // Both 40L Mega-Prefill and 40L SP4 mask arbitrary even n_valid per token via valid_mask +
        // per-chunk trash write slots; leave k_ced_dec_tail_rows for 1x T=8 DSpark seed + logits.
        const int avail = (need_logits && dspark_ready)
            ? std::min(rem_p, std::max(0, n_tok - consumed - k_ced_dec_tail_rows))
            : rem_p;
        partial_n = (avail / 2) * 2;
    }
    const int min_partial = use_pced ? k_sp4_partial_min : std::max(2, k_sp4_partial_min - k_ced_dec_tail_rows);
    if (partial_n < min_partial) return plan;
    plan.partial_n    = partial_n;
    plan.ced_enc_only = use_pced;
    return plan;
}

int dsv41_kv_pool_capacity(int context_len, int max_bucket, int ratio) {
    const int eff_ratio = std::max(1, ratio);
    // Exact power-of-2 sizing avoids 2x KV pool over-allocation on 64K/128K/256K contexts.
    if (context_len >= 65536 && (context_len & (context_len - 1)) == 0) {
        return std::max(8, context_len / eff_ratio);
    }
    const int compressed = std::max(1, (std::max(0, context_len) + std::max(0, max_bucket)) / eff_ratio);
    int       bits       = 0;
    int       v          = compressed - 1;
    while (v > 0) {
        ++bits;
        v >>= 1;
    }
    const int shift = std::max(3, bits);
    return 1 << shift;
}

dsv41_batched_attn_meta dsv41_build_batched_attn_meta(const std::vector<dsv41_batched_seq_item> & items,
                                                      int                                         bucket_rows,
                                                      int                                         context_len,
                                                      int                                         max_bucket,
                                                      bool                                        use_carry_pool,
                                                      int                                         pool_slots,
                                                      int                                         carry_pool_slots) {
    dsv41_batched_attn_meta out;
    const int  ps       = std::clamp(pool_slots, 1, DSV41_MAX_SLOTS);
    const int  cp_ps    = (carry_pool_slots > 0) ? carry_pool_slots : ps;
    const bool remap_cp = (cp_ps < ps);
    const int T         = std::max(1, bucket_rows);
    const int swa_trash = ps * DSV41_SWA_RING_SLOTS;
    out.bucket_rows     = T;
    const int solo_sl = (items.size() == 1) ? std::clamp(items[0].slot_id, 0, ps - 1) : 0;
    out.positions.assign((size_t) T, 0);
    out.swa_base.assign((size_t) T, solo_sl * DSV41_SWA_RING_SLOTS);
    out.swa_write_dest.assign((size_t) T, swa_trash);
    out.valid_mask.assign((size_t) T, 0u);

    std::vector<int> row_slot((size_t) T, -1);
    for (const auto & it : items) {
        const int sl = std::clamp(it.slot_id, 0, ps - 1);
        for (int k = 0; k < it.active_rows; ++k) {
            const int r = it.dst_row_off + k;
            if (r < 0 || r >= T) continue;
            const int p                    = std::max(0, it.start_pos + k);
            out.positions[(size_t) r]      = p;
            out.swa_base[(size_t) r]       = sl * DSV41_SWA_RING_SLOTS;
            out.swa_write_dest[(size_t) r] = sl * DSV41_SWA_RING_SLOTS + (p % DSV41_SWA_RING_SLOTS);
            out.valid_mask[(size_t) r]     = 1u;
            row_slot[(size_t) r]           = sl;
        }
    }

    for (int ratio = 1; ratio <= 2; ++ratio) {
        auto &    rm    = out.ratio_meta[(size_t) ratio];
        const int cap   = dsv41_kv_pool_capacity(context_len, max_bucket, ratio);
        const int trash = ps * cap;
        const int M     = (ratio == 2 && use_carry_pool) ? T : std::max(1, T / ratio);
        rm.n_pairs      = M;
        rm.main_base.assign((size_t) T, solo_sl * cap);
        rm.valid_lengths.assign((size_t) T, 0);
        rm.block_counts.assign((size_t) T, 0);
        rm.pair_a_idx.assign((size_t) M, 0);
        rm.pair_b_idx.assign((size_t) M, 0);
        rm.main_write_dest.assign((size_t) M, trash);
        rm.pair_rope_pos.assign((size_t) M, 0);

        for (int r = 0; r < T; ++r) {
            if (out.valid_mask[(size_t) r] == 0u || row_slot[(size_t) r] < 0) continue;
            const int sl                 = row_slot[(size_t) r];
            const int vl                 = std::min(cap, (out.positions[(size_t) r] + 1) / ratio);
            rm.main_base[(size_t) r]     = sl * cap;
            rm.valid_lengths[(size_t) r] = vl;
            rm.block_counts[(size_t) r]  = std::min(std::max(1, cap / 8), (vl + 7) / 8);
        }

        if (ratio == 1) {
            for (int r = 0; r < M && r < T; ++r) {
                rm.pair_a_idx[(size_t) r] = r;
                rm.pair_b_idx[(size_t) r] = r;
                if (out.valid_mask[(size_t) r] != 0u && row_slot[(size_t) r] >= 0) {
                    const int p                    = out.positions[(size_t) r];
                    const int idx_in_slot          = std::clamp(p, 0, cap - 1);
                    rm.main_write_dest[(size_t) r] = row_slot[(size_t) r] * cap + idx_in_slot;
                    rm.pair_rope_pos[(size_t) r]   = p;
                }
            }
        } else if (use_carry_pool) {
            // Hardware carry_pool (attention_batched_opt_carry): M == T, all_val = concat(carry_pool[0..cp_ps-1], new[0..T-1]).
            // When pool_slots > compiled carry_pool_slots (e.g. -np 16 on 8-slot 12-SB), item ii maps to scratch carry_pool[ii].
            int m = 0;
            for (size_t ii = 0; ii < items.size(); ++ii) {
                const auto & it         = items[ii];
                const int    sl         = std::clamp(it.slot_id, 0, ps - 1);
                const int    carry_slot = remap_cp ? std::min<int>((int) ii, cp_ps - 1) : sl;
                for (int k = 0; k < it.active_rows && m < M; ++k) {
                    const int r = it.dst_row_off + k;
                    if (r < 0 || r >= T) continue;
                    const int p = out.positions[(size_t) r];
                    if (((p + 1) % 2) == 0) {
                        rm.pair_a_idx[(size_t) m]      = (k == 0) ? carry_slot : (cp_ps + r - 1);
                        rm.pair_b_idx[(size_t) m]      = cp_ps + r;
                        rm.main_write_dest[(size_t) m] = sl * cap + std::clamp(p / 2, 0, cap - 1);
                        rm.pair_rope_pos[(size_t) m]   = std::max(0, p - 1);
                        ++m;
                    }
                }
            }
        } else {
            // Legacy even-aligned batched attention: every sequence starts on an even start_pos, pairs are intra-seq (r, r+1).
            int m = 0;
            for (const auto & it : items) {
                const int sl = std::clamp(it.slot_id, 0, ps - 1);
                for (int k = 0; k + 1 < it.active_rows && m < M; k += 2) {
                    const int ra = it.dst_row_off + k;
                    const int rb = ra + 1;
                    if (ra < 0 || rb >= T) continue;
                    const int pos_b                = out.positions[(size_t) rb];
                    const int idx_in_slot          = std::clamp(pos_b / 2, 0, cap - 1);
                    rm.pair_a_idx[(size_t) m]      = ra;
                    rm.pair_b_idx[(size_t) m]      = rb;
                    rm.main_write_dest[(size_t) m] = sl * cap + idx_in_slot;
                    rm.pair_rope_pos[(size_t) m]   = std::max(0, pos_b + 1 - 2);
                    ++m;
                }
            }
        }
    }
    return out;
}

bool dsv41_load_aot_manifest_file(const std::string & path, int world, dsv41_aot_manifest & out) {
    std::ifstream ifs(path);
    if (!ifs.good()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return dsv41_parse_aot_manifest_json(oss.str(), world, out);
}

bool dsv41_merge_mega_manifest_file(const std::string & mega_dir, int world, dsv41_aot_manifest & inout) {
    if (mega_dir.empty()) return false;
    const std::string mpath = (mega_dir.back() == '/')
        ? (mega_dir + "manifest.json")
        : (mega_dir + "/manifest.json");
    dsv41_aot_manifest sub;
    if (!dsv41_load_aot_manifest_file(mpath, world, sub)) return false;
    if (!sub.has_mega_verify && !sub.has_mega_prefill) return false;
    if ((int) inout.mega_rank_roles.size() < world) inout.mega_rank_roles.resize((size_t) world);
    if ((int) inout.mega_rank_neulink_meta.size() < world) inout.mega_rank_neulink_meta.resize((size_t) world);
    for (int r = 0; r < world; ++r) {
        if (r < (int) sub.mega_rank_roles.size()) {
            for (const auto & [role, fn] : sub.mega_rank_roles[(size_t) r]) {
                inout.mega_rank_roles[(size_t) r][role] = fn;
            }
        }
        if (r < (int) sub.mega_rank_neulink_meta.size()) {
            for (const auto & [role, meta] : sub.mega_rank_neulink_meta[(size_t) r]) {
                inout.mega_rank_neulink_meta[(size_t) r][role] = meta;
            }
        }
    }
    inout.mega_dir            = mega_dir;
    inout.has_mega_verify     = inout.has_mega_verify || sub.has_mega_verify;
    inout.has_mega_prefill    = inout.has_mega_prefill || sub.has_mega_prefill;
    inout.mega_rep_weights_2d = inout.mega_rep_weights_2d || sub.mega_rep_weights_2d;
    inout.has_neulink_fused   = true;
    return true;
}


void dsv41_write_output_logits_row(float * row_logits,
                                   int32_t vocab_size,
                                   int32_t best_id,
                                   float   best_val,
                                   bool    clear_background) {
    if (!row_logits || vocab_size <= 0) return;
    if (clear_background) {
        std::fill(row_logits, row_logits + vocab_size, -1e9f);
    }
    if (best_id >= 0 && best_id < vocab_size) {
        row_logits[best_id] = best_val;
    }
}

void dsv41_write_output_logits_row_topk(float *                row_logits,
                                        int32_t                vocab_size,
                                        const dsv41_row_topk & topk,
                                        int32_t                best_id,
                                        float                  best_val,
                                        bool                   clear_background) {
    if (!row_logits || vocab_size <= 0) return;
    if (clear_background) {
        std::fill(row_logits, row_logits + vocab_size, -1e9f);
    }
    if (topk.valid) {
        const int nr = std::clamp(topk.n_ranks, 0, 4);
        for (int r = 0; r < nr; ++r) {
            for (int k = 0; k < DSV41_LM_TOPK_PER_RANK; ++k) {
                const int32_t gid = topk.idx[r][k];
                if (gid < 0 || gid >= vocab_size) continue;
                const uint32_t bits = static_cast<uint32_t>(topk.val[r][k]) << 16;
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                if (std::isfinite(v)) row_logits[gid] = v;
            }
        }
    }
    if (best_id >= 0 && best_id < vocab_size && std::isfinite(best_val)) {
        row_logits[best_id] = best_val;
    }
}


}  // namespace axera
