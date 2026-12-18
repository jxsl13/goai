# Grouped expert projections on Apple M2 Pro

## Server comparison for #2320

Measured on 2026-12-18 with 19 GPU cores, 32 GiB unified memory and Go
1.27.5. The baseline is `6fe0a74af`. The peer is the macOS ARM64 build of
[llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435)
at `0c93da0d7`. Both servers used the same GGUF files and integer prompts.
DeepSeek is DeepSeek-V2-Lite-Chat Q4_K_M and Qwen is Qwen3.6-35B-A3B
UD-Q4_K_M.

The table reports prompt tokens divided by seconds to the first streamed
text, including HTTP overhead. Each cell gives the median and range of two
runs in reversed engine order. Each server used one slot, 8192 context,
F16 KV, full GPU offload, no prompt cache or speculation, and a 96-token
warmup. GoAI used 512-row prefill chunks with calibration off. Each request
generated 16 greedy tokens from a library planning prompt. The last two
columns compare the complete generated text with the changed GoAI build.

| Model | Tokens | Baseline tok/s | Changed tok/s | llama.cpp tok/s | Baseline match | Peer match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| DeepSeek | 64 | 216.6 (211.5–221.6) | 221.1 (216.5–225.8) | 348.3 (343.2–353.5) | yes | yes |
| DeepSeek | 512 | 508.5 (506.6–510.3) | 515.9 (515.0–516.8) | 823.0 (818.7–827.3) | yes | no |
| DeepSeek | 2048 | 493.3 (485.8–500.9) | 502.1 (494.9–509.2) | 794.0 (793.3–794.8) | yes | yes |
| DeepSeek | 6144 | 414.0 (413.7–414.4) | 420.8 (420.4–421.1) | 689.7 (689.7–689.7) | yes | yes |
| Qwen | 64 | 168.6 (137.9–199.3) | 202.1 (200.1–204.1) | 216.6 (216.1–217.2) | yes | no |
| Qwen | 512 | 457.6 (427.1–488.0) | 472.8 (452.6–492.9) | 567.3 (566.5–568.1) | yes | yes |
| Qwen | 2048 | 510.1 (505.9–514.4) | 523.4 (522.1–524.6) | 610.4 (610.1–610.8) | yes | yes |
| Qwen | 6144 | 488.9 (488.4–489.4) | 494.1 (492.5–495.7) | 582.9 (582.1–583.7) | yes | yes |

The 64-token Qwen control uses indexed projections and shows substantial
timing variation. The two samples per cell give a preliminary estimate.
GoAI still trails the peer at all lengths. The two greedy differences
also occur on the baseline.

## Kernel changes

Grouped Q4_K projections scale the high nibble once per shared scale.
DeepSeek on M2 Pro also reads Q5_0 and Q8_0 down weights directly into
SIMD matrix registers. Each group handles 16 channels and up to 16 rows.
The down input is already contiguous in expert order. This removes two
threadgroup barriers per 32 input channels. If the specialized pipeline
cannot be created, dispatch uses the existing staged projection and its
original grid width.

To compare partial tiles with indexed dispatches, set
`GOAI_BENCH_DEEPSEEK_GGUF` to the DeepSeek checkpoint and run
`go test ./backend/metal -run TestDeepSeekGroupedExperts -count=1`.

## Fixed histories and executed work

For each checkpoint, SHA-256 digests of the full float32 logit vectors
matched the baseline at the end of 64, 128 and 512 input tokens and
after each of 16 fixed continuation tokens per history. All 102 vectors
were finite. The same check passed with a separate instrumented build
that copied the router selections after each dispatch.

For each expert, count complete 32-row tiles, then round the remainder
to a multiple of 16. Compact staged projections can execute an 8-row
tail. Indexed projections count only selected rows. The table sums
these counts over the multi-token layers of one profiled prompt.
Gate and up counts apply to each projection separately. Qwen's last
layer processes only the last token and adds eight indexed rows per
projection outside the table.

| Model | Input | Selected | Gate or up | Down |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 64 | 9,984 | 16,616 | 26,384 |
| DeepSeek | 128 | 19,968 | 27,760 | 33,184 |
| DeepSeek | 512 | 79,872 | 92,016 | 92,016 |
| Qwen | 64 | 19,968 | 19,968 | 19,968 |
| Qwen | 128 | 39,936 | 66,640 | 66,640 |
| Qwen | 512 | 159,744 | 229,008 | 229,008 |

The direct projection trades more padded work at short lengths for
fewer barriers. At 512 tokens, a single uninstrumented routing run with
Metal timestamps measured 549.6 to 526.2 ms for DeepSeek grouped
projections and 531.7 to 515.6 ms for Qwen. The Qwen projections still
execute about 43% more rows than selected.
