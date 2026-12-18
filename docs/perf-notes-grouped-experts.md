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

## Kernel changes in #2330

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

## Eight-row SIMD groups in #2331

A 32-row tile now assigns eight rows and 64 output channels to each
SIMD group. The previous split assigned 16 rows and 32 channels.
Each lane resolves its routed token once and reads a pair of activation
values directly into a matrix fragment. All groups still cooperate on
the same quantized weights. Removing the shared activation tile reduces
threadgroup storage from 12 to 8 KiB. Short compact tiles still divide
channels among the four groups.

Using the same 512-token inputs and hardware as above, the following
counts come from router selections copied in a separate instrumented
run. The baseline is `ac19497b5`. For each expert the changed kernel
rounds its count to a multiple of eight. The separate DeepSeek down
projection still used multiples of 16 in this measurement.

| Model | Selected | Previous rows per projection | New gate or up | New down | Grouped time before | Grouped time after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 159,744 | 229,008 | 190,128 | 190,128 | 515.6 ms | 386.1 ms |
| DeepSeek | 79,872 | 92,016 | 85,616 | 92,016 | 526.3 ms | 422.3 ms |

The times sum the `moe.grouped_mm` events in one `ProfileMetalStepN`
per build without the router copy. The profiler omitted 247 MPS
operations for Qwen and 216 for DeepSeek, with zero event overflow.
The times cover only the grouped projections. The baseline, candidate
and instrumented build produced identical hashes of all 102 full
logit vectors on the same fixed histories as above.

In a separate one-layer experiment with fixed synthetic routing, just
changing the SIMD split reduced median 512-row Qwen time by 2.6%.
Direct activation loads alone saved 6.4%. Combining both saved 24.0%.
The indexed 64-token control was unchanged. To run a layer sweep with
repeatable random scores, set `GOAI_BENCH_QWEN35_GGUF` and
`GOAI_BENCH_DEEPSEEK_GGUF` to the checkpoints above and run

```sh
go test ./backend/metal -run '^$' -bench '^BenchmarkMetalExpertPrefill$' -benchtime 20x
```

The HTTP sweep repeats the server protocol above with fresh processes,
the same llama.cpp b13435 binary and reversed engine order. Rates are
median prompt tokens/s with the observed range in parentheses.

| Model | Tokens | Baseline tok/s | Changed tok/s | llama.cpp tok/s | Baseline match | Peer match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| DeepSeek | 64 | 226.1 (222.5–229.6) | 243.7 (241.4–246.0) | 349.6 (347.9–351.3) | yes | yes |
| DeepSeek | 512 | 517.3 (513.3–521.2) | 564.0 (561.6–566.3) | 820.2 (817.8–822.6) | yes | no |
| DeepSeek | 2048 | 502.7 (495.3–510.2) | 549.7 (549.5–549.9) | 792.2 (791.6–792.9) | yes | yes |
| DeepSeek | 6144 | 420.6 (420.3–420.9) | 447.5 (447.0–447.9) | 688.4 (688.4–688.4) | yes | yes |
| Qwen | 64 | 195.8 (195.4–196.2) | 176.2 (172.0–180.4) | 216.3 (214.6–218.1) | yes | no |
| Qwen | 512 | 481.7 (469.7–493.7) | 537.1 (516.1–558.0) | 565.8 (565.0–566.7) | yes | yes |
| Qwen | 2048 | 518.4 (514.4–522.4) | 591.3 (590.6–591.9) | 611.2 (610.7–611.6) | yes | yes |
| Qwen | 6144 | 495.7 (494.4–497.0) | 554.6 (549.9–559.3) | 584.3 (584.2–584.5) | yes | yes |

The two 64-token Qwen samples were slower despite using the unchanged
indexed path. Repeating that control with five requests per process in
baseline, changed, changed, baseline order gave 192.8 (145.6–194.4)
and 193.5 (191.8–195.8) prompt tokens/s respectively. All 20 outputs
matched. At longer lengths, Qwen improved by 11–14% and DeepSeek by
6–9% across its four measured lengths. Both still trail llama.cpp.

## Rechecking the DeepSeek down projection

After #2331 the general grouped kernel also handles Q5_0 and Q8_0
down projections in eight-row groups. Repeating the 512-token
DeepSeek prompt with the same tiled latent attention in both arms
gave 144.6–144.8 ms for the specialized path and 125.0 ms for the
general path. Each range covers two runs in reversed order and sums
the third grouped dispatch in each of 26 layers. The general kernel
executes 85,616 down rows instead of 92,016. At 64 tokens the ranges
overlapped. The specialized kernel has been removed. See the
[combined server measurements](perf-notes-mla.md#deepseek-prefill-projections-2320).
