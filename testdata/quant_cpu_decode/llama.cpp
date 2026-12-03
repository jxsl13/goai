#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "usage: llama-worker library-dir model.gguf output-dir "
                 "workers samples\n";
    return 2;
  }
  const int workers = std::stoi(argv[4]), samples = std::stoi(argv[5]);
  if (workers < 1 || samples < 1)
    return 2;
  const std::filesystem::path dir(argv[3]);
  std::filesystem::create_directories(dir);
  ggml_backend_load_all_from_path(argv[1]);
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  auto model = llama_model_load_from_file(argv[2], mp);
  if (!model)
    return 3;
  auto cp = llama_context_default_params();
  cp.n_ctx = 2048;
  cp.n_batch = 1;
  cp.n_ubatch = 1;
  cp.n_threads = workers;
  cp.n_threads_batch = workers;
  cp.offload_kqv = false;
  cp.op_offload = false;
  cp.type_k = GGML_TYPE_F32;
  cp.type_v = GGML_TYPE_F32;
  auto ctx = llama_init_from_model(model, cp);
  if (!ctx)
    return 4;
  auto batch = llama_batch_ext_init(ctx);
  if (!batch)
    return 5;
  const auto vocab = llama_model_get_vocab(model);
  const int nv = llama_vocab_n_tokens(vocab);
  const char *custom_prompt = std::getenv("GOAI_QUANT_CPU_PROMPT");
  const std::string prompt =
      custom_prompt && *custom_prompt
          ? custom_prompt
          : "The research team measured how quickly the model could answer a "
            "question about the weather. They repeated the experiment on three "
            "different computers and recorded the results in a table.";
  const int count =
      -llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                      nullptr, 0, true, false);
  if (count < 32)
    throw std::invalid_argument(
        "the prompt must tokenize to at least 32 tokens");
  std::vector<llama_token> ids(count);
  if (llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                     ids.data(), count, true, false) != count)
    throw std::runtime_error("tokenization failed");
  std::ofstream tokens(dir / "tokens.txt");
  tokens.exceptions(std::ios::badbit | std::ios::failbit);
  for (int i = 0; i < 32; ++i)
    tokens << ids[i] << '\n';
  tokens.close();
  auto step = [&](int pos) {
    llama_batch_ext_clear(batch);
    int idx = llama_batch_ext_add_token(batch, 0, ids[pos]);
    llama_pos p = pos;
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
        !llama_batch_ext_set_output_logits(batch, idx, true))
      throw std::runtime_error("batch");
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
      throw std::runtime_error("decode");
    llama_synchronize(ctx);
    auto logits = llama_get_logits_ith(ctx, -1);
    if (!logits)
      throw std::runtime_error("logits");
    return logits;
  };
  auto mem = llama_get_memory(ctx);
  std::ofstream truth(dir / "logits.f32", std::ios::binary);
  truth.exceptions(std::ios::badbit | std::ios::failbit);
  for (int i = 0; i < 32; ++i)
    truth.write(reinterpret_cast<const char *>(step(i)), nv * sizeof(float));
  truth.close();
  std::ofstream obs(dir / "samples.csv");
  obs.exceptions(std::ios::badbit | std::ios::failbit);
  obs << "prefix,steps,sample,ns\n";
  for (int prefix : {0, 16})
    for (int rep = -1; rep < samples; ++rep) {
      llama_memory_clear(mem, false);
      for (int i = 0; i < prefix; ++i)
        step(i);
      auto start = std::chrono::steady_clock::now();
      for (int i = prefix; i < prefix + 16; ++i)
        step(i);
      auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count();
      if (rep >= 0)
        obs << prefix << ",16," << rep + 1 << "," << ns << "\n";
    }
  obs.close();
  llama_batch_ext_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
}
