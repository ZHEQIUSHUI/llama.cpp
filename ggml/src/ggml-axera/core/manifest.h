// Axera NPU backend core: the kernel directory's manifest.json and its kernels
//
// The manifest is the only contract between the kernels (ax-dsl-kernels, tools/manifest) and this backend:
//   model     the model adapter that runs the directory (models/<model>)
//   context   the KV cells the attention kernels hold
//   params    per kind (gdn, attn, experts, <kind>_bf16), each layer parameter the kernels take: its GGUF tensor
//             (within blk.<i>.), the conversion from it and its kernel form; kernel inputs and pack members name
//             theirs (param, kind)
//   kernels   by role, the kernels of the model's path: file, IO table, packs and their members (packed kernels)
// Every kernel listed is loaded at the runtime's start; nothing else in the directory is read. A missing file, an IO
// table that differs from the manifest's or a role the adapter asks for and the manifest lacks stops the process.
#pragma once

#include "runtime.h"

#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace axera {

struct io_desc {
    std::string          name;
    std::string          param, kind;  // a layer parameter input: the parameter and its kind (params), else empty
    size_t               bytes = 0;
    int                  dtype = 0;  // AX_ENGINE_DATA_TYPE_T
    std::vector<int64_t> shape;
};

// a parameter in a pack: [offset, offset + bytes) of pack `pack`, layer `layer` of the kernel's layers (-1: one layer)
struct pack_member {
    std::string name, pack, param, kind;  // kind: of params
    int         layer = -1;
    size_t      offset = 0, bytes = 0;
    // column strips: the [rows][cols] parameter stored as strips of width w, one after another
    int64_t strip_rows = 0, strip_cols = 0, strip_w = 0;
    // column blocks: byte ranges [a, b) of each row (row_bytes each, rows of them), each range for all rows in turn
    size_t                                   blk_rows = 0, blk_row_bytes = 0;
    std::vector<std::pair<size_t, size_t>>   ranges;
};

struct param_desc {
    std::string          gguf;     // tensor name within blk.<i>.
    std::string          convert;  // tensor, mxfp8, mxfp8_scales, mxfp4, mxfp4_scales, log_neg, bf16_taps_reversed,
                                   // mxfp4_planar_codes, mxfp4_planar_scales
    size_t               bytes = 0;
    int                  dtype = 0;
    std::vector<int64_t> shape;
    std::string          vperm;    // after the conversion, value heads from GGUF's tiled order to HF's grouped one:
                                   // "rows:<r0>:<VH>:<KH>" (rows from r0 on: VH head blocks), "cols:<VH>:<KH>" (each
                                   // row: VH column blocks); none: as converted
};

struct kernel_desc {
    std::string                   role, file;
    std::vector<io_desc>          in, out;
    std::map<std::string, size_t> packs;  // pack input -> bytes
    std::vector<pack_member>      members;
};

// ABI v2.1: one compile-time history window of an attention role key.  hist=0 is the full-bank fallback.
struct attn_role_tier {
    int         hist = 0;
    std::string role;
};

// Optional per-role prefill schedule.  Absence keeps the fused whole-model path.
struct layered_desc {
    bool                     present = false;
    int                      version = 1;
    int                      page_rows = 0;
    std::string              attn_front;  // v1.3: one whole-bank attention role
    // v2.0: four single-layer/single-slot roles selected by full_layer x use_messages (l/lm/g/gm).
    // Non-empty selects the v2.0 attention path; attn_front is then unused.
    // v2.1: each key lists one or more history windows; hist=0 is the full-bank fallback.  The old
    // map<key,role> form parses as one hist=0 tier per key and keeps the compact KV layout.
    std::map<std::string, std::vector<attn_role_tier>> attn_roles;
    std::string              attn_post;
    // Optional batched post: one call covers `post_batch_pages` pages (T = pages*page_rows).  Empty keeps
    // the historical one-page ink_attn_post call.
    std::string              post_batch;
    int                      post_batch_pages = 0;
    std::vector<std::string> moe;
    std::vector<int>         moe_rows;
    std::string              head;
    // Optional 1-row head for generation-style prefill (only the last requested row is computed).
    std::string              head1;
    int                      slots = 0;
    int                      layers = 0;
    int                      loop_start_app = 6;
    int                      loop_end_app = 42;
    int                      loop_period = 12;
    int                      loop_passes = 3;
};

// NPU calls run with AX_ENGINE_RunSync by default. GGML_AXERA_ASYNC=1 sends them through the runtime's asynchronous
// Task-ID API (AX_ENGINE_RunAsync / WaitAsync, SDK >= V0.6.0); GGML_AXERA_SYNC=1 forces synchronous calls. A runtime
// without the API, or a kernel the runtime refuses to run asynchronously, runs synchronously (one warning).
// Outputs are completed without a cache invalidate, as with RunSync: a caller invalidates what it reads.
bool axera_npu_async();

// a loaded kernel
struct kernel {
    const kernel_desc *   desc   = nullptr;
    AX_ENGINE_HANDLE      handle = nullptr;
    AX_ENGINE_IO_INFO_T * info   = nullptr;
    std::vector<char>     model;  // the axmodel's bytes, kept for the handle's lifetime
    // the async contexts of the handle: a context runs one call at a time, so a batch of n calls in flight on this
    // kernel takes n of them (made on demand)
    mutable std::vector<AX_ENGINE_CONTEXT_T> actx;
    mutable bool                             async_refused = false;  // the runtime refused it: synchronous calls
    mutable std::mutex                       amu;  // actx, async_refused
    ~kernel();
    int  input(const std::string & name) const;   // index, aborts if absent
    int  output(const std::string & name) const;  // index, aborts if absent
    int  find_input(const std::string & name) const;  // index, -1 if absent
    int  find_output(const std::string & name) const;  // index, -1 if absent
    size_t in_bytes(const std::string & name) const { return info->pInputs[input(name)].nSize; }
    size_t out_bytes(const std::string & name) const { return info->pOutputs[output(name)].nSize; }
    // one call; aborts with `what` and the IO on failure
    void run(std::vector<AX_ENGINE_IO_BUFFER_T> & in, std::vector<AX_ENGINE_IO_BUFFER_T> & out, const char * what) const;
};

// dependent calls submitted together and waited for once (async; each call runs after the one before it, as the
// runtime runs a process's tasks in submission order); synchronous mode runs each call at add(). The IO descriptors
// are copied, the buffers must stay as they are until wait(); the host must not touch a call's buffers before then.
class axera_npu_batch {
  public:
    axera_npu_batch();
    ~axera_npu_batch();  // waits
    axera_npu_batch(const axera_npu_batch &)             = delete;
    axera_npu_batch & operator=(const axera_npu_batch &) = delete;
    void   add(const kernel & k, std::vector<AX_ENGINE_IO_BUFFER_T> & in, std::vector<AX_ENGINE_IO_BUFFER_T> & out,
               const char * what);
    void   wait();
    size_t size() const;

  private:
    struct impl;
    impl * p;
};

struct manifest {
    std::string dir, model;
    int64_t     context = 0;
    int         cores   = 0;
    int         phases  = 4;  // prefill weight-bank groups (Qwen3: 4 by default, 2 for the 8B bank)
    std::map<std::string, std::map<std::string, param_desc>> params;  // layer kind -> parameter -> description
    std::map<std::string, kernel_desc>                       kernels;  // role -> description
    layered_desc                                             layered;

    // the role's kernel (loaded at the runtime's start); aborts if the manifest has no such role
    kernel & get(const std::string & role) const;
    bool     has(const std::string & role) const { return kernels.count(role) > 0; }
    const param_desc & param(const std::string & kind, const std::string & name) const;

    // a kernel from bytes (an optional helper the adapter ships, e.g. the NPU token embedding): the runtime's IO
    // table, no manifest entry
    kernel & load_memory(const std::string & role, std::vector<char> model) const;

    mutable std::map<std::string, std::unique_ptr<kernel>> loaded;
    mutable std::vector<std::unique_ptr<kernel_desc>>     extra_desc;
};

// the manifest of GGML_AXERA_KERNEL_DIR, its kernels loaded; nullptr if the variable is unset or the directory has no
// manifest.json
const manifest * kernels();

}  // namespace axera
