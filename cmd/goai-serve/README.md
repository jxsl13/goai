# GoAI Metal server

Run a local GGUF checkpoint through the GoAI scheduler.

```sh
go run ./cmd/goai-serve \
  --model models/qwen35/Qwen3.5-9B-Q4_K_M.gguf \
  --model-id qwen35 \
  --ctx 2048 \
  --max-seqs 4
```

The default address is `127.0.0.1:8080`. Set `--max-seqs 1` to use the single-sequence Metal decoder. Omit `--ctx` to use the decoder’s capped default, up to 8,192 tokens.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen35",
    "messages": [{"role": "user", "content": "Say hello."}],
    "temperature": 0,
    "max_tokens": 16,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

The handler serves `/v1/models`, `/v1/chat/completions`, and `/v1/completions`, plus `/health` and Prometheus text at `/metrics`. An OpenAI client can use the base URL `http://127.0.0.1:8080/v1` and any nonempty placeholder API key.

Llama, dense Qwen2 and Qwen3, Granite, Phi-3, and Qwen3.5 reuse matching prefixes in idle decoder slots. Responses report reused tokens in `usage.prompt_tokens_details.cached_tokens`.

The default `--speculative auto` uses adaptive prompt lookup for greedy requests. Metal can verify drafts from several active slots in one batch, within the row and checkpoint budgets. Adaptive drafting pauses at sixteen active requests. Set `--speculative prompt-lookup` to skip adaptive gating or `--speculative off` to disable speculation. A request can opt out with `"speculative": false`. Responses with drafts include accepted and rejected prediction token counts in `usage.completion_tokens_details`.

Use `--speculative mtp` with a Qwen3.5-family GGUF that embeds a next-token-prediction head. Metal drafts one token per eligible slot and verifies the drafts together. Matching idle slots retain both the target and draft prefix state. Saturated batches with sixteen active requests use ordinary decoding.

Requests support one output, text prompts, token arrays for text completions, temperature, top-p, frequency and presence penalties, seed, token budgets, and up to four stop strings. Qwen3.5 and Qwen3.8 chat templates also accept function declarations and tool results. The server buffers responses to tool-enabled requests through parsing, then sends any function call deltas. Chat completions support `json_object` and the GoAI JSON Schema grammar subset through `response_format`. Unsupported options, including logprobs, return HTTP 400.

The CLI binds to loopback by default. It leaves access control to the caller when deployed behind an HTTP proxy.

## Embeddings

Start the server with `--embedding --model path.gguf` for a BERT or Qwen3
embedding checkpoint. Send a string, a list of strings, or token IDs to
`POST /v1/embeddings`.

```sh
go run ./cmd/goai-serve --embedding --model models/bge-small-en-v1.5-f16.gguf
curl http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":["Index this passage.","Find a related passage."],"encoding_format":"float"}'
```

The server uses the GGUF pooling mode and defaults to L2 normalization.
Use `"encoding_format":"base64"` for
base64-encoded little-endian float32 vectors.
