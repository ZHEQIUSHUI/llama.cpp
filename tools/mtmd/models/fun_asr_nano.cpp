#include "models.h"

#include <cmath>

// Fun-ASR-Nano-2512 audio encoder (SenseVoiceEncoderSmall 70L SAN-M + 2L Transformer Adaptor).
// Input inp_raw: [560, T_lfr, 1] F32 (already scaled by sqrt(512) + sinusoidal PE by preprocessor).
// Output: [1024, n_aud] F32 (sliced to low_frame_rate_len(T_lfr) when use_low_frame_rate=true).

ggml_cgraph * clip_graph_fun_asr_nano::build() {
    ggml_tensor * inp = build_inp_raw(1);
    GGML_ASSERT(inp->type == GGML_TYPE_F32);

    const auto & f = model.fun_asr_nano;
    const int64_t in_dim   = inp->ne[0]; // 560
    const int64_t n_frames = inp->ne[1]; // T_lfr
    const int64_t d_model  = hparams.n_embd; // 512
    const int64_t n_heads  = hparams.n_head; // 4
    const int64_t d_head   = d_model / n_heads; // 128
    const int64_t fsmn_k   = hparams.fun_asr_fsmn_kernel_size; // 11
    const int64_t fsmn_pad = (fsmn_k - 1) / 2; // 5
    const int64_t n_enc    = hparams.fun_asr_num_blocks - 1; // 49
    const int64_t n_tp     = hparams.fun_asr_tp_blocks; // 20
    const int64_t adp_dim  = hparams.projection_dim; // 1024
    const int64_t adp_h    = hparams.fun_asr_adp_heads; // 8
    const int64_t adp_dh   = adp_dim / adp_h; // 128
    const float   eps_enc  = hparams.eps; // 1e-5
    const float   eps_adp  = 1e-12f;

    GGML_ASSERT(in_dim == hparams.fun_asr_input_size);
    GGML_ASSERT((int64_t) f.layers.size() == n_enc + n_tp);

    ggml_tensor * cur = ggml_reshape_2d(ctx0, inp, in_dim, n_frames);

    auto build_ln = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
        x = ggml_norm(ctx0, x, eps);
        x = ggml_mul(ctx0, x, w);
        x = ggml_add(ctx0, x, b);
        return x;
    };

    auto build_linear = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
        x = ggml_mul_mat(ctx0, w, x);
        if (b) {
            x = ggml_add(ctx0, x, b);
        }
        return x;
    };

    auto build_sanm_block = [&](ggml_tensor * x, const clip_model::fun_asr_sanm_block & b, bool attn_residual) {
        ggml_tensor * h = build_ln(x, b.ln1_w, b.ln1_b, eps_enc);
        ggml_tensor * qkv = build_linear(h, b.qkv_w, b.qkv_b); // [1536, T]

        ggml_tensor * Q = ggml_view_2d(ctx0, qkv, d_model, n_frames, qkv->nb[1], 0);
        ggml_tensor * K = ggml_view_2d(ctx0, qkv, d_model, n_frames, qkv->nb[1], d_model * qkv->nb[0]);
        ggml_tensor * V = ggml_view_2d(ctx0, qkv, d_model, n_frames, qkv->nb[1], 2 * d_model * qkv->nb[0]);

        // 11-tap symmetric depthwise FSMN on V: [512, T] + sum_{k=0..10} V_shifted * fsmn_w[:, k]
        ggml_tensor * v_cont = ggml_cont(ctx0, V); // [512, T]
        ggml_tensor * fsmn_acc = v_cont;
        for (int64_t k = 0; k < fsmn_k; ++k) {
            const int64_t shift = k - fsmn_pad; // -5..+5
            const int64_t len   = n_frames - std::abs(shift);
            if (len <= 0) {
                continue;
            }
            const int64_t src_off = shift > 0 ? shift : 0;
            const int64_t dst_off = shift < 0 ? -shift : 0;
            ggml_tensor * wk = ggml_view_1d(ctx0, b.fsmn_w, d_model, (size_t) k * b.fsmn_w->nb[1]);
            ggml_tensor * vs = ggml_view_2d(ctx0, v_cont, d_model, len, v_cont->nb[1], (size_t) src_off * v_cont->nb[1]);
            ggml_tensor * prod = ggml_mul(ctx0, vs, wk);
            if (len == n_frames) {
                fsmn_acc = ggml_add(ctx0, fsmn_acc, prod);
            } else {
                // Zero-pad [512, len] to [512, T] at dst_off via pad_ext
                ggml_tensor * padded = ggml_pad_ext(ctx0, prod, 0, 0, (int) dst_off, (int) (n_frames - dst_off - len), 0, 0, 0, 0);
                fsmn_acc = ggml_add(ctx0, fsmn_acc, padded);
            }
        }

        // Multi-head self-attention (4 heads x 128)
        ggml_tensor * Qr = ggml_permute(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, Q), d_head, n_heads, n_frames), 0, 2, 1, 3); // [d_head, T, n_heads]
        ggml_tensor * Kr = ggml_permute(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, K), d_head, n_heads, n_frames), 0, 2, 1, 3); // [d_head, T, n_heads]
        ggml_tensor * Vr = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v_cont, d_head, n_heads, n_frames), 1, 2, 0, 3)); // [T, d_head, n_heads]

        ggml_tensor * kq = ggml_mul_mat(ctx0, Kr, Qr); // [T_k, T_q, n_heads]
        kq = ggml_soft_max_ext(ctx0, kq, nullptr, 1.0f / std::sqrt((float) d_head), 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx0, Vr, kq); // [d_head, T_q, n_heads]
        ggml_tensor * att = ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3)); // [d_head, n_heads, T_q]
        att = ggml_reshape_2d(ctx0, att, d_model, n_frames);
        att = build_linear(att, b.out_w, b.out_b);
        att = ggml_add(ctx0, att, fsmn_acc);

        ggml_tensor * x1 = attn_residual ? ggml_add(ctx0, x, att) : att;

        // FFN (ReLU, always residual)
        ggml_tensor * fn = build_ln(x1, b.ln2_w, b.ln2_b, eps_enc);
        fn = build_linear(fn, b.ffn_up_w, b.ffn_up_b);
        fn = ggml_relu(ctx0, fn);
        fn = build_linear(fn, b.ffn_down_w, b.ffn_down_b);
        return ggml_add(ctx0, x1, fn);
    };

    // encoders0.0 (560 -> 512, no attn residual)
    cur = build_sanm_block(cur, f.enc0, false);

    // encoders.0..48 (49 layers)
    for (int64_t il = 0; il < n_enc; ++il) {
        cur = build_sanm_block(cur, f.layers[il], true);
    }
    cur = build_ln(cur, f.after_ln_w, f.after_ln_b, eps_enc);

    // tp_encoders.0..19 (20 layers)
    for (int64_t il = 0; il < n_tp; ++il) {
        cur = build_sanm_block(cur, f.layers[n_enc + il], true);
    }
    cur = build_ln(cur, f.tp_ln_w, f.tp_ln_b, eps_enc);

    // Adaptor MLP: linear1 (512->2048) + ReLU + linear2 (2048->1024)
    cur = build_linear(cur, model.mm_1_w, model.mm_1_b);
    cur = ggml_relu(ctx0, cur);
    cur = build_linear(cur, model.mm_2_w, model.mm_2_b);

    // Adaptor Transformer blocks (2 layers, H=1024, 8 heads x 128, LN eps=1e-12, FFN=256 ReLU)
    for (const auto & b : f.adp_blocks) {
        ggml_tensor * h = build_ln(cur, b.ln1_w, b.ln1_b, eps_adp);
        ggml_tensor * Q = build_linear(h, b.q_w, b.q_b);
        ggml_tensor * K = build_linear(h, b.k_w, b.k_b);
        ggml_tensor * V = build_linear(h, b.v_w, b.v_b);

        ggml_tensor * Qr = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Q, adp_dh, adp_h, n_frames), 0, 2, 1, 3);
        ggml_tensor * Kr = ggml_permute(ctx0, ggml_reshape_3d(ctx0, K, adp_dh, adp_h, n_frames), 0, 2, 1, 3);
        ggml_tensor * Vr = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, V, adp_dh, adp_h, n_frames), 1, 2, 0, 3));

        ggml_tensor * kq = ggml_mul_mat(ctx0, Kr, Qr);
        kq = ggml_soft_max_ext(ctx0, kq, nullptr, 1.0f / std::sqrt((float) adp_dh), 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx0, Vr, kq);
        ggml_tensor * att = ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3));
        att = ggml_reshape_2d(ctx0, att, adp_dim, n_frames);
        att = build_linear(att, b.out_w, b.out_b);
        cur = ggml_add(ctx0, cur, att);

        ggml_tensor * fn = build_ln(cur, b.ln2_w, b.ln2_b, eps_adp);
        fn = build_linear(fn, b.ffn_up_w, b.ffn_up_b);
        fn = ggml_relu(ctx0, fn);
        fn = build_linear(fn, b.ffn_down_w, b.ffn_down_b);
        cur = ggml_add(ctx0, cur, fn);
    }

    const int64_t n_aud = img.fun_asr_nano_tokens(hparams.fun_asr_use_low_frame_rate);
    GGML_ASSERT(n_aud > 0 && n_aud <= n_frames);
    if (n_aud < n_frames) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, adp_dim, n_aud, cur->nb[1], 0));
    }

    cb(cur, "fun_asr_nano_out", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
