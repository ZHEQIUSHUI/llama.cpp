#pragma once

#include "common.h"
#include "llama.h"

#include <string>
#include <unordered_set>
#include <list>
#include <map>
#include <condition_variable>
#include <functional>
#include <memory>
#include <deque>
#include <mutex>
#include <thread>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_TTS,
    SERVER_TASK_TYPE_FORCED_ALIGN,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT,
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    std::string        control_action;
    std::string        control_cmpl_id;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format      = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    // ASR streams start with "language <language><asr_text>"; buffer just enough
    // text to decide whether that marker is present before forwarding deltas.
    bool        asr_prefix_resolved = false;
    std::string asr_prefix_buffer;
    std::string asr_language;

    task_result_state(common_chat_session session = {});

    std::string filter_asr_delta(const std::string & delta);
    std::string flush_asr_prefix();

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // PERF1112_PROF=1: request timestamps (us) used only by the server-side timeline log. Zero when not set.
    int64_t perf_http_us      = 0; // the HTTP handler received the request
    int64_t perf_template_us  = 0; // the chat template / body conversion finished
    int64_t perf_tokenized_us = 0; // the prompt was tokenized and queued
    int64_t perf_cache_us     = 0; // time spent saving/loading the prompt cache in get_available_slot()

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // used by SERVER_TASK_TYPE_TTS
    struct tts_params {
        std::string prompt;
        std::string voice;
        std::string instructions;
        std::string language;
        std::string ref_text;
        raw_buffer  ref_audio;
        bool        has_ref_audio = false;
        bool        cosyvoice3 = false;
        std::string response_format = "wav";

        bool     top_k_set = false;
        int32_t  top_k = 0;
        bool     top_p_set = false;
        float    top_p = 0.0f;
        bool     seed_set = false;
        uint32_t seed = LLAMA_DEFAULT_SEED;
        int32_t  max_frames = 512;
    };
    tts_params tts;

    struct forced_align_params {
        std::string transcript;
        std::string language = "English";
        int32_t     segment_ms = 80;
        raw_buffer  audio;
        std::string response_format = "json";
    };
    forced_align_params forced_align;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < order.size(); i++) {
                if (order[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // for a joint head: one value per prompt token, see llama_batch_ext_set_decision_order()
        // the scores are the first n_scores rows of the embeddings
        std::vector<int32_t> order;
        int32_t              n_scores = 0;
    };
    decision decision;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.order.empty();
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.find_message_spans(session.message_delimiters());
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    common_chat_input content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()
    std::string        asr_language;

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        common_chat_input added = content;
        if (stream && res_type == TASK_RESPONSE_TYPE_OAI_ASR) {
            added.text = state.flush_asr_prefix();
            added.tokens.assign(added.text.size(), LLAMA_TOKEN_NULL);
        }
        oaicompat_msg = state.update_chat_msg(added, false, oaicompat_msg_diffs);
        asr_language = state.asr_language;

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

struct server_task_result_tts : server_task_result {
    raw_buffer  data;
    std::string content_type;
    int32_t     n_frames = 0;
    int32_t     sample_rate = 0;
    int64_t     n_samples = 0;
    double      t_prompt_s = 0.0;
    double      t_gen_s = 0.0;
    double      t_vocoder_s = 0.0;
    double      t_total_s = 0.0;

    virtual json to_json() override;
};

struct server_task_result_align : server_task_result {
    std::string data;
    int32_t     input_tokens = 0;
    int32_t     audio_tokens = 0;
    double      t_forward_s = 0.0;

    virtual json to_json() override;
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_prompt {
    server_tokens tokens;

    std::list<common_prompt_checkpoint> checkpoints;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
        };
    }
};

struct server_prompt_data {
    std::vector<uint8_t> main;
    std::vector<uint8_t> drft;
    std::list<common_prompt_checkpoint> checkpoints;

    // disk-only tier: the state is a range of the mapped cache file instead of main / drft, so saving or restoring
    // a prompt never holds a second copy of it in host memory
    void *      map           = nullptr;
    size_t      map_size      = 0;
    uint8_t *   map_main      = nullptr;
    uint8_t *   map_drft      = nullptr;
    size_t      map_main_size = 0;
    size_t      map_drft_size = 0;
    std::string map_tmp;  // a file still being written (store_disk() gives it its final name)
    // the state was gotten with LLAMA_STATE_SEQ_FLAGS_DEFERRED: finish() calls it
    std::function<void()> flush;
    // checkpoint payloads the mapping has yet to receive (the slot gave them up; the cache thread copies them)
    struct map_payload {
        std::vector<uint8_t> bytes;
        uint8_t *            dst = nullptr;
    };
    std::vector<map_payload> map_pending;
    std::mutex               map_mutex;
    // the mapping is complete on return (any thread); call before it is named or unmapped
    void finish();
    // only the checkpoint payloads (the deferred backend part stays on its way)
    void finish_payloads();

    server_prompt_data() = default;
    server_prompt_data(const server_prompt_data &) = delete;
    server_prompt_data & operator=(const server_prompt_data &) = delete;
    ~server_prompt_data();

    uint8_t * main_data() { return map ? map_main : main.data(); }
    uint8_t * drft_data() { return map ? map_drft : drft.data(); }
    size_t    main_size() const { return map ? map_main_size : main.size(); }
    size_t    drft_size() const { return map ? map_drft_size : drft.size(); }

    // host memory held
    size_t size() const {
        size_t res = main.size() + drft.size();
        for (const auto & ckpt : checkpoints) {
            res += ckpt.size();
        }
        return res;
    }
};

struct server_prompt_cache_state {
    uint64_t id = 0;
    server_prompt prompt;
    std::shared_ptr<server_prompt_data> data;

    // disk tier: file name (inside the cache directory), current/estimated file size and write completion
    std::string file;
    size_t file_size = 0;
    bool disk_ready = false;
    bool keep_ram = false;

    size_t size() const {
        return data ? data->size() : 0;
    }
};

struct server_prompt_cache_identity {
    std::string model_path;
    uint64_t    model_size     = 0;
    std::string mmproj_path;
    uint64_t    mmproj_size    = 0;
    int32_t     n_ctx          = 0;
    std::string kernel_manifest_md5;
    bool        has_draft      = false;
};

struct server_prompt_cache {
    server_prompt_cache(
            int32_t limit_size_mib,
            size_t limit_tokens,
            const std::string & disk_path = "",
            int32_t limit_disk_mib = 0,
            bool has_mtmd = false,
            const server_prompt_cache_identity & identity = {}) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->limit_disk   = 1024ull*1024ull*(limit_disk_mib < 0 ? 0 : limit_disk_mib);
        this->ram_enabled  = limit_size_mib != 0;
        this->has_mtmd     = has_mtmd;
        this->identity     = identity;

        if (!disk_path.empty() && limit_disk_mib != 0) {
            init_disk(disk_path);
        }
    }

    ~server_prompt_cache();

    std::list<std::shared_ptr<server_prompt_cache_state>> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in bytes, 0 = no limit
    size_t limit_disk = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // whether the RAM tier and disk tier are active
    bool ram_enabled = false;

    bool disk_enabled() const { return !disk_dir.empty(); }

    static constexpr uint64_t INVALID_STATE_ID = UINT64_MAX;

    static bool is_better_match(
            int lcp_best, float f_keep_best, float f_sim_best,
            int lcp_cur,  float f_keep_cur,  float f_sim_cur) {
        if (f_keep_cur < 0.25f) {
            return false;
        }
        if (f_sim_cur <= f_sim_best) {
            return false;
        }
        if (f_keep_cur > f_keep_best) {
            return true;
        }
        // Returning from a shorter sub-agent slot (high f_keep on few tokens) to a longer
        // cached main-thread prompt that reuses substantially more prefix tokens.
        return f_keep_cur >= 0.5f && lcp_cur >= lcp_best + 256;
    }

    size_t size() const;

    size_t disk_size() const;

    size_t n_tokens() const;

    // returns the state id of the best matching cached prompt that beats `prompt`, or INVALID_STATE_ID
    uint64_t find_best_match(const server_prompt & prompt, const server_tokens & tokens_new) const;

    server_prompt_cache_state * alloc(server_prompt & prompt, size_t state_size_main, size_t state_size_drft, uint64_t protect_id = INVALID_STATE_ID);

    bool store_disk(const server_prompt_cache_state & state);

    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();

    // every state still being written is in its file on return (before the context goes away)
    void finish_disk();

private:
    struct job {
        enum type {
            SAVE,
            COMMIT,  // a state written into its mapped file: wait for the deferred part, then name the file
            REMOVE,
        } type;

        uint64_t id = 0;
        std::string filepath;
        std::shared_ptr<server_prompt_data> data;
    };

    void init_disk(const std::string & disk_path);
    void load_index();
    void write_index() const;
    void remove_state(std::list<std::shared_ptr<server_prompt_cache_state>>::iterator it);
    void enqueue(job && j);
    void worker_loop();
    bool save_file(const job & j) const;
    bool commit_locked(std::list<std::shared_ptr<server_prompt_cache_state>>::iterator it);

    size_t size_locked() const;
    size_t disk_size_locked() const;
    size_t n_tokens_locked() const;

    std::string disk_dir;
    std::string disk_index;
    bool has_mtmd = false;
    uint64_t next_id = 0;
    server_prompt_cache_identity identity;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<job> jobs;
    std::thread worker;
    bool stop = false;
};

std::string server_file_md5(const std::string & path);

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
