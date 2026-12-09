// Forced-ID CPU decode using the public llama.cpp C API.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: probe MODEL THREADS quality-output.f32|-\n");
        return 2;
    }
    const int workers = std::atoi(argv[2]);
    if (workers < 1 || workers > 128)
        return 2;
    const bool quality = std::strcmp(argv[3], "-") != 0;
    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_devices[] = {nullptr};
    mp.devices = cpu_devices;
    mp.n_gpu_layers = 0;
    mp.load_mtp = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    // Keep CPU weight repacking available when the official binary supports it.
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab != 4096)
        return 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = workers;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 5;
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch)
        return 11;
    std::vector<double> trials;
    std::vector<float> logits(64 * vocab);
    std::vector<float> warm_logits;
    for (int repeat = 0; repeat < (quality ? 1 : 4); ++repeat) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::chrono::nanoseconds elapsed{};
        for (int i = 0; i < 64; ++i) {
            llama_token id = (3 + 53 * i) % vocab;
            const auto start = Clock::now();
            llama_batch_ext_clear(batch);
            const auto slot = llama_batch_ext_add_token(batch, 0, id);
            const llama_pos pos = i;
            if (slot != 0 || !llama_batch_ext_set_pos(batch, slot, &pos) ||
                !llama_batch_ext_set_output_logits(batch, slot, true))
                return 6;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
                return 6;
            // llama_get_logits_ith waits for the output and returns a host FP32 row.
            const float *row = llama_get_logits_ith(ctx, -1);
            elapsed += Clock::now() - start;
            if (!row)
                return 7;
            std::copy_n(row, vocab, logits.data() + i * vocab);
        }
        if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
            return 8;
        if (repeat == 0)
            warm_logits = logits;
        else {
            if (std::memcmp(logits.data(), warm_logits.data(), logits.size() * sizeof(float)))
                return 9;
            trials.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
    }
    if (quality) {
        std::ofstream file(argv[3], std::ios::binary);
        file.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
        if (!file)
            return 10;
    }
    std::printf("{\"vocab\":%d,\"rows\":64,\"workers\":%d,\"ms\":[", vocab, workers);
    for (size_t i = 0; i < trials.size(); ++i)
        std::printf("%s%.6f", i ? "," : "", trials[i]);
    std::puts("]}");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
