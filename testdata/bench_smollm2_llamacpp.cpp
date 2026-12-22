// FP32 SmolLM2 worker for the same workloads as TestDenseLlamaCheckpoint.
// Build against the public llama.cpp headers and released shared libraries.
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

struct Workload {
    int rows;
    int prefix;

    std::string name() const {
        if (rows == 0) return "tg32";
        auto result = "pp" + std::to_string(rows);
        if (prefix) result += "_ctx" + std::to_string(prefix);
        return result;
    }
};

static Batch make_batch(llama_context *ctx, const Tokens &tokens, int pos, int count, bool all_outputs = false) {
    Batch batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch || tokens.empty()) throw std::runtime_error("invalid token batch");
    for (int j = 0; j < count; ++j) {
        llama_pos position = pos + j;
        auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[position % tokens.size()]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &position) ||
            !llama_batch_ext_set_output_logits(batch.get(), idx, all_outputs || j + 1 == count)) {
            throw std::runtime_error("could not prepare batch");
        }
    }
    return batch;
}

static void forward(llama_context *ctx, const Batch &batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        throw std::runtime_error("decoder forward failed");
    llama_synchronize(ctx);
}

static const float *logits(llama_context *ctx) {
    const float *out = llama_get_logits_ith(ctx, -1);
    if (!out) throw std::runtime_error("missing output logits");
    return out;
}

// Keep only the prompt-end row and each subsequent teacher-forced row.
static void trace_continuation(llama_context *ctx, const Tokens &ids, int vocab, int held, std::vector<float> &tail) {
    const int prefix = static_cast<int>(ids.size()) - held;
    for (int pos = 0; pos < prefix;) {
        const int count = std::min(prefix - pos, static_cast<int>(llama_n_batch(ctx)));
        forward(ctx, make_batch(ctx, ids, pos, count));
        pos += count;
    }
    std::copy_n(logits(ctx), vocab, tail.data());
    for (int i = 0; i < held; ++i) {
        forward(ctx, make_batch(ctx, ids, prefix + i, 1));
        std::copy_n(logits(ctx), vocab, tail.data() + static_cast<size_t>(i + 1) * vocab);
    }
}

// A negative continuation count requests every prompt row. Otherwise score
// just the prompt end and each fixed continuation in a separate decode step.
static void trace_prompts(llama_context *ctx, int vocab, const std::vector<Tokens> &prompts,
                          const std::filesystem::path &directory, int repetitions, int continuation) {
    std::ofstream samples(directory / "samples.csv");
    samples.exceptions(std::ios::badbit | std::ios::failbit);
    samples << "case,sample,ns\n";
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto &ids = prompts[i];
        Batch batch(nullptr, llama_batch_ext_free);
        std::vector<float> tail;
        if (continuation < 0) {
            batch = make_batch(ctx, ids, 0, static_cast<int>(ids.size()), true);
        } else {
            tail.resize(static_cast<size_t>(continuation + 1) * vocab);
        }
        const auto elements = continuation < 0 ? ids.size() * static_cast<size_t>(vocab) : tail.size();
        for (int rep = 0; rep <= repetitions; ++rep) {
            llama_memory_clear(llama_get_memory(ctx), continuation >= 0);
            const auto start = Clock::now();
            const float *values;
            if (continuation < 0) {
                forward(ctx, batch);
                values = llama_get_logits(ctx);
            } else {
                trace_continuation(ctx, ids, vocab, continuation, tail);
                values = tail.data();
            }
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (!values) throw std::runtime_error("missing prompt logits");
            if (rep == 0) {
                std::ofstream raw(directory / ("case-" + std::to_string(i) + ".f32"), std::ios::binary);
                raw.exceptions(std::ios::badbit | std::ios::failbit);
                raw.write(reinterpret_cast<const char *>(values), elements * sizeof(float));
                raw.close();
            } else {
                samples << i << ',' << rep << ',' << ns << '\n';
            }
        }
    }
    samples.close();
}

static int benchmark(const char *libdir, const char *path, const char *prompt_file,
                     const std::filesystem::path &directory, const std::string &mode, int cpu_workers, int repetitions, bool trace_rows, int ubatch, int continuation, const std::string &kv_type) {
    if (mode != "auto" && mode != "off" && mode != "on") throw std::invalid_argument("Flash Attention mode must be auto, off or on");
    if (kv_type != "f32" && kv_type != "f16") throw std::invalid_argument("KV type must be f32 or f16");
    ggml_backend_load_all_from_path(libdir);
    auto mp = llama_model_default_params();
    const bool cpu = cpu_workers > 0;
    if (trace_rows && !cpu && !llama_supports_gpu_offload())
        throw std::runtime_error("GPU reference requested but no GPU offload backend is available");
    ggml_backend_dev_t no_offload[] = {nullptr};
    if (cpu) mp.devices = no_offload;
    mp.n_gpu_layers = cpu ? 0 : 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) throw std::runtime_error("could not load model");

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::ifstream fi(prompt_file);
    std::vector<Tokens> prompts;
    for (const auto &row : nlohmann::json::parse(fi)) prompts.push_back((trace_rows ? row : row.at("ids")).get<Tokens>());
    if (prompts.empty()) throw std::invalid_argument("empty prompts");
    int longest = 0;
    for (const auto &ids : prompts) {
        if (ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::invalid_argument("prompt too long");
        if (continuation >= static_cast<int>(ids.size())) throw std::invalid_argument("continuation must leave a nonempty prompt");
        longest = std::max(longest, static_cast<int>(ids.size()));
        if (ids.empty() || *std::min_element(ids.begin(), ids.end()) < 0 ||
            *std::max_element(ids.begin(), ids.end()) >= vocab) throw std::invalid_argument("invalid token ID");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = trace_rows ? longest : 256;
    if (ubatch > 0) cp.n_ubatch = std::min(cp.n_ubatch, static_cast<uint32_t>(ubatch));
    cp.n_threads = cp.n_threads_batch = cpu ? cpu_workers : 8;
    if (continuation >= 0) cp.n_batch = cp.n_ubatch;
    if (trace_rows) cp.n_outputs_max_per_seq = continuation < 0 ? longest : 1;
    if (cpu) {
        cp.offload_kqv = false;
        cp.op_offload = false;
    }
    cp.type_k = cp.type_v = kv_type == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (mode == "off") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (mode == "on") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> owner(llama_init_from_model(model.get(), cp), llama_free);
    if (!owner) throw std::runtime_error("could not initialize context");
    auto *ctx = owner.get();
    auto mem = llama_get_memory(ctx);
    std::filesystem::create_directories(directory);
    if (trace_rows) {
        trace_prompts(ctx, vocab, prompts, directory, repetitions, continuation);
        std::ofstream manifest(directory / "reference.json");
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        nlohmann::json metadata{{"model", path}, {"inputs", prompts}, {"vocab", vocab},
                                  {"requested_gpu_layers", mp.n_gpu_layers}, {"context", llama_n_ctx_seq(ctx)}, {"kv_type", kv_type},
                                  {"microbatch", llama_n_ubatch(ctx)}, {"flash_attention", mode}};
        if (continuation >= 0) metadata["continuation_tokens"] = continuation;
        manifest << metadata << '\n';
        manifest.close();
        return 0;
    }
    std::ofstream trace(directory/"traces.csv"), raw(directory/"logits.f32", std::ios::binary);
    std::ofstream samples(directory/"samples.csv");
    trace.exceptions(std::ios::badbit | std::ios::failbit);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    samples.exceptions(std::ios::badbit | std::ios::failbit);
    trace << "prompt,prompt_tokens,greedy_ids,prefix_tokens\n";
    samples << "workload,sample,ns_per_forward\n";
    std::vector<Workload> work = {{1,0},{8,0},{17,0},{32,0},{64,0},{128,0},{17,32},{32,64},{64,128}};
    std::map<std::string,std::vector<float>> reference;
    for (size_t i = 0; i < prompts.size(); ++i) {
        for (auto shape : work) {
            llama_memory_clear(mem, false);
            if (shape.prefix) forward(ctx, make_batch(ctx, prompts[i], 0, shape.prefix));
            forward(ctx, make_batch(ctx, prompts[i], shape.prefix, shape.rows));
            const float *values = logits(ctx);
            raw.write(reinterpret_cast<const char *>(values), vocab * sizeof(float));
            if (!i) reference[shape.name()] = std::vector<float>(values, values + vocab);
            trace << i << ',' << shape.rows << ',';
            for (int j = 0; j < 16; ++j) {
                auto token = static_cast<llama_token>(std::max_element(values, values + vocab) - values);
                if (j) trace << ' ';
                trace << token;
                if (j < 15) {
                    forward(ctx, make_batch(ctx, Tokens{token}, shape.prefix + shape.rows + j, 1));
                    values = logits(ctx);
                }
            }
            trace << ',' << shape.prefix << '\n';
        }
    }
    work.insert(work.begin() + 6, {0,0});
    for (auto shape : work) {
        Batch prefix(nullptr, llama_batch_ext_free);
        if (shape.prefix) prefix = make_batch(ctx, prompts[0], 0, shape.prefix);
        std::vector<Batch> batches;
        if (shape.rows) batches.push_back(make_batch(ctx, prompts[0], shape.prefix, shape.rows));
        else for (int j = 0; j < 32; ++j) batches.push_back(make_batch(ctx, prompts[0], j, 1));
        auto timed = [&]() {
            llama_memory_clear(mem, false);
            if (prefix) forward(ctx, prefix);
            const auto start = Clock::now();
            for (const auto &b : batches) forward(ctx, b);
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        };
        const auto warm = Clock::now();
        for (int j = 0; j < 2 || Clock::now()-warm < std::chrono::milliseconds(75); ++j) timed();
        for (int j = 1; j <= 7; ++j) samples << shape.name() << ',' << j << ',' << timed() << '\n';
        if (shape.rows && std::memcmp(logits(ctx), reference.at(shape.name()).data(), vocab*sizeof(float)))
            throw std::runtime_error("timed batch changed logits for " + shape.name());
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6 && (argc < 8 || argc > 11)) {
        std::cerr << "usage: bench LIBDIR MODEL.gguf PROMPTS.json OUTPUT_DIR auto|off|on [CPU_THREADS|gpu SAMPLES [MICROBATCH [CONTINUATION_TOKENS [f32|f16]]]]\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    int status;
    try {
        const bool trace_rows = argc >= 8;
        const bool gpu_rows = trace_rows && std::string(argv[6]) == "gpu";
        const int workers = trace_rows && !gpu_rows ? std::stoi(argv[6]) : 0;
        const int repetitions = trace_rows ? std::stoi(argv[7]) : 7;
        if (trace_rows && ((!gpu_rows && workers < 1) || repetitions < 1)) throw std::invalid_argument("positive CPU threads and samples required");
        const int ubatch = argc >= 9 ? std::stoi(argv[8]) : 0;
        if (argc >= 9 && ubatch < 1) throw std::invalid_argument("positive microbatch required");
        const int continuation = argc >= 10 ? std::stoi(argv[9]) : -1;
        if (argc >= 10 && continuation < 0) throw std::invalid_argument("nonnegative continuation count required");
        status = benchmark(argv[1], argv[2], argv[3], argv[4], argv[5], workers, repetitions, trace_rows, ubatch, continuation, argc == 11 ? argv[10] : "f32");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
