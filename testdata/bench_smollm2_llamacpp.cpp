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

static Batch make_batch(llama_context *ctx, const Tokens &tokens, int pos, int count) {
    Batch batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch || tokens.empty()) throw std::runtime_error("invalid token batch");
    for (int j = 0; j < count; ++j) {
        llama_pos position = pos + j;
        auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[position % tokens.size()]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &position) ||
            !llama_batch_ext_set_output_logits(batch.get(), idx, j + 1 == count)) {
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

static int benchmark(const char *libdir, const char *path, const char *prompt_file,
                     const std::filesystem::path &directory, const std::string &mode) {
    if (mode != "auto" && mode != "off") throw std::invalid_argument("Flash Attention mode must be auto or off");
    ggml_backend_load_all_from_path(libdir);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) throw std::runtime_error("could not load model");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = mode == "auto" ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> owner(llama_init_from_model(model.get(), cp), llama_free);
    if (!owner) throw std::runtime_error("could not initialize context");
    auto *ctx = owner.get();
    auto mem = llama_get_memory(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::ifstream fi(prompt_file);
    std::vector<Tokens> prompts;
    for (const auto &row : nlohmann::json::parse(fi)) prompts.push_back(row.at("ids").get<Tokens>());
    if (prompts.empty()) throw std::invalid_argument("empty prompts");
    for (const auto &ids : prompts) {
        if (ids.empty() || *std::min_element(ids.begin(), ids.end()) < 0 ||
            *std::max_element(ids.begin(), ids.end()) >= vocab) throw std::invalid_argument("invalid token ID");
    }

    std::filesystem::create_directories(directory);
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
    if (argc != 6) {
        std::cerr << "usage: bench LIBDIR MODEL.gguf PROMPTS.json OUTPUT_DIR auto|off\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    int status;
    try {
        status = benchmark(argv[1], argv[2], argv[3], argv[4], argv[5]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
