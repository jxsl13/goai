# Grouped expert projections on Apple M2 Pro

## Where MoE serving stands, December 24, 2026

The gap that opened #2320 is closed. When it was opened, GoAI ran at 0.63 to
0.68 times the prompt speed of llama.cpp on both models. The sections below
describe the changes since then.

Main at `7544d72aa` plus #2493 against the llama.cpp b13171 server on a 19-core
M2 Pro with 32 GiB. Both engines got the same token IDs from this repository's
documentation, one slot, F16 KV, greedy selection, no prompt cache and no
speculation. GoAI ran with calibration off. Two interleaved launches with three
prompts each, median and range in tokens/s. Prompt speed is measured with a
one-token request and includes HTTP. Decode speed covers the next 64 tokens.

| Model (Q4_K_M) | Prompt | GoAI prompt | llama.cpp prompt | Ratio | GoAI decode | llama.cpp decode | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | 64 | 239 (228–240) | 241 (226–250) | 0.99 | 50.6 | 43.4 | 1.17 |
| Qwen3.6-35B-A3B | 512 | 636 (622–640) | 582 (582–587) | 1.09 | 50.4 | 42.7 | 1.18 |
| Qwen3.6-35B-A3B | 2,048 | 684 (679–684) | 603 (602–605) | 1.13 | 49.6 | 42.2 | 1.17 |
| Qwen3.6-35B-A3B | 6,144 | 648 (644–652) | 571 (568–571) | 1.14 | 45.5 | 41.1 | 1.11 |
| DeepSeek-V2-Lite | 64 | 345 (341–346) | 371 (338–375) | 0.93 | 70.5 | 74.9 | 0.94 |
| DeepSeek-V2-Lite | 512 | 797 (796–798) | 818 (817–829) | 0.97 | 69.6 | 71.6 | 0.97 |
| DeepSeek-V2-Lite | 2,048 | 729 (727–730) | 780 (779–789) | 0.94 | 64.9 | 63.3 | 1.02 |
| DeepSeek-V2-Lite | 6,144 | 563 (562–564) | 676 (675–682) | 0.83 | 58.4 | 49.0 | 1.19 |

The last row is the price of the compact latent KV cache, which decodes faster
and takes less memory. `--mla-cache reconstructed` stores separate keys and
values per head, as llama.cpp does, and moves the trade-off:

| DeepSeek-V2-Lite, reconstructed | GoAI prompt | llama.cpp prompt | Ratio | GoAI decode | llama.cpp decode | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 753 (587–823) | 819 (815–820) | 0.92 | 63.6 (61–72) | 72.2 (71–74) | 0.88 |
| 2,048 | 781 (742–794) | 778 (774–787) | 1.00 | 40.7 (37–45) | 63.8 (61–66) | 0.64 |
| 6,144 | 703 (689–712) | 675 (672–679) | 1.04 | 39.3 (37–46) | 49.4 (47–51) | 0.79 |

Use it when prompts are long and replies short. The GoAI values in this second
table vary by up to a third between runs.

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

## Choosing the tile from each expert's row count (#2320)

On the M2 Pro, the old pipeline chose compact tiles for DeepSeek and
Qwen3.6 below 256 input rows. One expert could get 8, 16 or 32 rows per
tile. A 16-row tile made each SIMD group load two activation fragments.
The revised kernel uses one fragment per group. With up to eight rows
the four groups split the 64 output channels. With more rows each group
covers eight rows and all channels. Groups without valid rows still help
stage the weights. This removes the 16-row case and the extra pipeline
per quantization type. The number of rows rounded up to eight is unchanged.

### Layer timing

The control is `766f611c8`. Use the same checkpoints and fixed routing
as in the [layer benchmark](#eight-row-simd-groups-in-2331). Each process
ran two untimed calls per shape to warm the pipelines and mapped weights,
then three samples of 12 iterations. The table shows median milliseconds
over six samples per build in control, revised, revised, control order.

| Rows | DeepSeek control | DeepSeek revised | Qwen control | Qwen revised |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 5.134 | 5.016 | 5.340 | 5.349 |
| 128 | 6.216 | 5.904 | 8.026 | 7.779 |
| 160 | 6.829 | 6.376 | 8.237 | 8.049 |
| 192 | 7.265 | 6.771 | 8.469 | 8.297 |
| 224 | 8.294 | 7.877 | 9.275 | 9.101 |
| 256 | 8.438 | 8.509 | 9.550 | 9.430 |
| 512 | 15.357 | 15.395 | 11.628 | 11.629 |

### Time to first text

Use the [server protocol](#server-comparison-for-2320) above with
llama.cpp b13435. For each model run llama.cpp, control, revised, then
reverse the order. The additional lengths from 128 through 256 are
prefixes of the 512-token input. Cells give median prompt tokens/s
and the range over the two runs. The last column compares the complete
16-token greedy text of both revised runs with both peer runs.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 297.0 (296.7–297.4) | 301.3 (301.2–301.4) | 345.6 (341.2–350.0) | yes |
| DeepSeek | 128 | 472.4 (470.5–474.3) | 477.2 (476.5–478.0) | 544.9 (544.5–545.3) | yes |
| DeepSeek | 160 | 506.2 (505.1–507.3) | 513.8 (512.7–514.9) | 607.4 (604.2–610.6) | yes |
| DeepSeek | 192 | 568.4 (566.7–570.1) | 578.4 (574.0–582.8) | 651.0 (645.2–656.9) | yes |
| DeepSeek | 224 | 580.0 (578.0–582.0) | 592.2 (588.7–595.7) | 692.3 (690.8–693.7) | yes |
| DeepSeek | 256 | 630.3 (630.0–630.5) | 642.0 (641.8–642.3) | 717.3 (715.6–719.0) | yes |
| DeepSeek | 512 | 730.0 (720.3–739.8) | 738.6 (737.4–739.8) | 826.9 (826.1–827.6) | no |
| DeepSeek | 2048 | 693.9 (693.7–694.0) | 693.2 (693.2–693.3) | 792.8 (792.7–792.9) | yes |
| DeepSeek | 6144 | 534.1 (533.7–534.5) | 534.8 (534.1–535.5) | 688.7 (688.6–688.8) | yes |
| Qwen | 64 | 200.0 (199.2–200.8) | 198.8 (196.6–200.9) | 222.9 (218.6–227.2) | no |
| Qwen | 128 | 206.3 (202.8–209.7) | 208.8 (207.9–209.6) | 317.4 (308.0–326.9) | no |
| Qwen | 160 | 304.2 (287.5–320.8) | 325.5 (324.9–326.1) | 380.9 (378.9–382.9) | no |
| Qwen | 192 | 358.0 (357.9–358.1) | 367.5 (367.4–367.7) | 415.7 (415.4–415.9) | no |
| Qwen | 224 | 376.1 (374.6–377.5) | 385.0 (384.4–385.6) | 442.3 (440.6–443.9) | no |
| Qwen | 256 | 408.2 (407.0–409.4) | 415.3 (413.1–417.5) | 466.7 (465.8–467.7) | no |
| Qwen | 512 | 542.3 (526.1–558.5) | 555.1 (554.9–555.3) | 584.9 (583.5–586.2) | yes |
| Qwen | 2048 | 590.6 (589.4–591.8) | 593.4 (593.3–593.5) | 613.3 (613.3–613.3) | yes |
| Qwen | 6144 | 558.5 (558.2–558.9) | 559.7 (559.7–559.8) | 584.6 (584.4–584.9) | yes |

At 192 and 224 tokens the two models gained 1.8–2.7% in prompt rate.
The Qwen 160-token control has a wide range. At 2048 and 6144 tokens
the median changes were below 0.5%. The prefill gap remains.

All greedy outputs matched the control. For a separate exact check,
profile the initial chunk and then feed 16 fixed continuation IDs from
the 2048-token prompt at the corresponding positions. Use the same input
lengths as the layer sweep plus 32, 48, 80, 95, 96, 112, 127, 255 and
384, taking prefixes of the 512-token prompt for intermediate lengths.
All 544 full float32 logit vectors were finite and matched the control
byte for byte. The peer differences above also occurred on the control.

## Grouping routed tokens (#2320)

At `9dddc842f`, each expert scanned all routes twice. In the second
scan every 32 slots required a SIMD prefix sum and a reduction. The
revised kernel assigns contiguous ranges to lanes. Each lane retains
the first 128 match bits, counts all its matches and reserves its
output range with one prefix sum. Visiting set bits from low to high
preserves the original slot order. Above 4096 routes only the suffix
of each lane's range needs a second scan.

### Isolated costs

On the 19-core M2 Pro, use the fixed routing in
`BenchmarkMetalExpertPrefill` at 512 rows. In a separate instrumented
run, use a 32-event profiling recorder for each call and take the
median of 15 samples after two warmups. Each cell below averages the
two process medians in control, revised, revised, control order.
Times are microseconds per layer.

| Model | Group before | Group after | Combine before | Combine after |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 55.15 | 14.08 | 179.71 | 179.42 |
| Qwen | 74.19 | 17.63 | 224.31 | 221.98 |

The `moe.combine` kernel was unchanged. Attempts to vectorize it gave
no consistent layer improvement. With the ordinary recorder, three
samples of 32 iterations per process gave median whole-layer times
of 15.418 to 15.365 ms for DeepSeek and 11.609 to 11.598 ms for Qwen.
The ranges overlapped on both models.

### Serving check

Repeat the [server comparison](#server-comparison-for-2320) on Go
1.27.5 with llama.cpp b13435, control, revised and then the reverse
order. Each cell shows median prompt tokens/s and range over two
processes. The last column compares both revised completions with
both peer completions.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 301.6 (300.4–302.8) | 303.0 (300.3–305.6) | 341.4 (337.6–345.2) | yes |
| DeepSeek | 512 | 728.9 (727.7–730.1) | 730.5 (729.2–731.7) | 820.1 (819.8–820.5) | no |
| DeepSeek | 2048 | 696.4 (696.1–696.6) | 697.8 (697.4–698.1) | 792.7 (791.9–793.5) | yes |
| DeepSeek | 6144 | 540.7 (540.6–540.9) | 541.0 (541.0–541.1) | 689.1 (688.3–690.0) | yes |
| Qwen | 64 | 197.4 (196.4–198.4) | 196.8 (196.7–196.9) | 220.8 (215.1–226.5) | no |
| Qwen | 512 | 556.5 (556.3–556.7) | 560.8 (558.9–562.7) | 568.8 (564.5–573.1) | yes |
| Qwen | 2048 | 591.6 (590.6–592.6) | 594.6 (594.5–594.7) | 612.9 (611.7–614.1) | yes |
| Qwen | 6144 | 560.1 (560.0–560.3) | 562.0 (561.7–562.4) | 585.4 (585.3–585.5) | yes |

All 544 full logit vectors in the [fixed-history check](#time-to-first-text)
and all greedy responses matched the control. Both peer differences
already occurred on the control. The grouping improvement accounted
for less than 1% of layer time. Two runs per engine give limited
evidence for changes of this size in whole-request performance.

## Final-layer expert selection

When only the last logit row is requested, all prompt rows still
populate the cache. Only the last row needs the final layer's routed
expert products. The Metal recorder keeps the original batch size for
kernel selection, then offsets activation, router and residual buffers
to the requested range. This preserves the grouped reduction even if
only one row remains. Nearby prompt ends share a dispatch when they
are at most one 32-row expert tile apart. The router matrix and shared
experts retain their original shapes.

### Direct API timing

On the 19-core M2 Pro with Go 1.27.5, compare `4146b7e84` and the
revised build on DeepSeek-V2-Lite-Chat Q4_K_M. Use the first N IDs
of the 6144-token library report, starting at position zero with a
1024-token context. For batched `Prefill`, use four available slots
and a 4096-token F16 page pool. Start prompt i at offset 31 × i.
After prediction, feed back the winning IDs, download the continuation
logits and release the slots outside the timed interval.

Run control, revised, revised, control with one warmup and three timed
calls per shape in each process. Cells show median ms and range over
six calls. The batched rows list the lengths of concurrent prompts.

| API | Input | Control ms | Revised ms |
| --- | --- | ---: | ---: |
| `StepNLast` | 32 | 135.06 (134.84–135.93) | 131.06 (130.49–132.03) |
| `StepNLast` | 64 | 176.52 (176.06–176.61) | 171.91 (171.57–172.33) |
| `StepNLast` | 128 | 229.29 (229.13–229.47) | 223.14 (222.29–224.13) |
| `StepNLast` | 256 | 360.36 (360.19–360.85) | 353.07 (352.25–353.35) |
| `StepNLast` | 512 | 642.95 (642.32–643.61) | 628.04 (627.64–630.48) |
| `Prefill` | 512 | 648.57 (647.32–649.53) | 634.16 (633.29–635.80) |
| `Prefill` | 256, 256 | 640.07 (639.07–640.58) | 626.32 (626.05–627.34) |
| `Prefill` | 128 × 4 | 637.57 (635.93–638.74) | 625.59 (623.95–626.49) |
| `Prefill` | 65, 131, 129, 187 | 647.30 (644.88–648.70) | 635.83 (632.97–636.72) |

All single-sequence logits, batch picks and continuation logits
matched the control. At four 128-token prompts the median fell by
1.9%. An earlier experiment keeping every row between the first and
last prompt end saved only 0.4% on the same shape.

### Streaming control

Repeat the [server comparison](#server-comparison-for-2320) with
llama.cpp b13435, control, revised and the reverse order. Each cell
shows median prompt tokens/s and range over two processes. The server
can prefill the cache separately and sample in a decode step, bypassing
this optimization. The small rate differences do not establish an HTTP
speedup.

| Model | Input | Control | Revised | llama.cpp | Peer match |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek | 64 | 313.3 (311.7–315.0) | 303.4 (295.3–311.5) | 346.0 (345.7–346.3) | yes |
| DeepSeek | 512 | 754.8 (753.9–755.6) | 756.1 (753.0–759.2) | 820.9 (819.0–822.8) | no |
| DeepSeek | 2048 | 723.4 (723.2–723.6) | 724.2 (723.7–724.7) | 794.0 (793.7–794.4) | yes |
| DeepSeek | 6144 | 561.2 (560.8–561.6) | 561.5 (561.2–561.7) | 689.6 (689.4–689.7) | yes |
| Qwen | 64 | 190.6 (189.6–191.7) | 189.6 (188.6–190.7) | 220.9 (215.0–226.7) | no |
| Qwen | 512 | 558.0 (552.5–563.6) | 563.4 (562.0–564.7) | 569.5 (567.1–572.0) | yes |
| Qwen | 2048 | 592.3 (588.8–595.8) | 595.3 (594.6–595.9) | 613.7 (613.4–613.9) | yes |
| Qwen | 6144 | 560.3 (559.8–560.9) | 561.8 (561.7–561.8) | 584.6 (584.6–584.7) | yes |

Repeating the 64-token DeepSeek control six times per process in
control, revised, revised, control order gave 301.3 (293.1–314.2)
and 312.0 (306.5–315.5) tokens/s. All greedy text and all 544
[fixed-history logit vectors](#time-to-first-text) matched the prior
GoAI build. Both peer differences also occurred on that build.

### Rechecking the Qwen3.6 crossover at 96–127 prompt rows (#2320)

At `12314d6c5` on M2 Pro, the Qwen3.6-35B-A3B UD-Q4_K_M changes from
indexed to grouped expert arithmetic at 128 rows on its Q5_K down layers.
Run `StepNLast` on the first 96, 112, 127 and 128 IDs of the 6144-token
report above, then score four fixed continuation tokens at each length.
Use fresh processes in parent, grouped, grouped, parent order. Moving the
grouped threshold to 96 cut the 127-row call from 557–560 ms to 367–369 ms.
All 20 greedy choices matched, but the worst vocabulary distribution at
112 rows moved by 0.387 total variation. At 96 rows the minimum cosine was
0.952. Both exceeded the study's error limits.

A second experiment used an expert-major slot order with the original
indexed projections. All 20 full logit vectors matched the parent bit for
bit. At 127 rows the gate/up and down stages together still took about
387 ms. Timings on unchanged grouped shapes varied by more than the
apparent request improvement. Both experiments retain the existing
dispatch policy on main.

## Paired Q4_K unpack and fused gate/up at 512 rows (#2320)

On the 19-core M2 Pro at `c0ee78efe`, two experiments reused the real
layer-one expert weights from DeepSeek-V2-Lite-Chat Q4_K_M and
Qwen3.6-35B-A3B UD-Q4_K_M. The first unpacked two adjacent 32-channel
Q4_K subblocks together (K64), halving threadgroup barriers. The second
fused the two K32 gate/up products and shared the activation fragment.
Both used 16 KiB of threadgroup storage versus 8 KiB for one original
projection. Earlier trials covered lane layouts, K32 double buffering
and row-tile choices. [PR #2339](https://github.com/jxsl13/goai/pull/2339)
[PR #2342](https://github.com/jxsl13/goai/pull/2342)

At 512 rows, fusion removes a logical gate write and read of 34.6 MB
for DeepSeek and 16.8 MB for Qwen. At 185 GB/s the minimum time to
transfer those bytes would be 0.19 and 0.09 ms. With gate/up at 60% of
projection time, it would need at least a 1.18× speedup to raise total
projection throughput by 10%, before routing and combination.

| Complete routed expert layer, 512 rows | Separate K32 (ms) | Paired K64 (ms) | Separate K32 repeat (ms) | Fused K32 (ms) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 14.062 | 15.686 | 14.071 | 16.484 |
| Qwen | 10.310 | 11.795 | 10.299 | 12.394 |

Each cell is the median of four GPU timing blocks, each averaging four
synchronized `MoEAdd` calls with the residual reset outside the timer.
Each experiment interleaved original and experimental pipelines in one
process (A, B, B, A, B, A, A, B) with PCG seed `(2320, 1)` for inputs
and router scores. The recorder counted two K64 dispatches or one fused
dispatch at 128, 256 and 512 rows on each model, and zero at the
16-row indexed control. Each experiment matched all 3,735,552 float32
output elements bit for bit. Both implementations slowed every grouped
shape. A separate 512-row profile measured gate/up increasing from
9.66 to 12.05 ms on DeepSeek and 6.23 to 8.28 ms on Qwen. The down
projection changed by less than 0.02 ms on either model. Both trials
ended at the routed-layer benchmark.

## Qwen3.6 prompt chunk size and logit drift (#1928, #2320)

On `c0ee78efe`, one fresh M2 Pro calibration completed in 18.31 s for
Qwen3.6-35B-A3B UD-Q4_K_M and chose 256 prompt rows. It measured 256
standalone rows in 503 ms. The resulting plan had four slots, a 65,376-token
context and no expanded-weight cache. The default 20-second calibration
budget covered only one standalone prompt width on that run.

To compare the two widths at fixed capacity, replay report prefixes on the
serving scheduler with one slot, context 8,192, F16 KV, a 160 MiB page pool,
and speculation and calibration off. Each fresh request generated one
greedy token. These prefixes end in report prose. The earlier comparison
under #2320 ends with an appended essay request. Run the two chunk settings
in 256, 512, 512, 256 process order, recording startup and request VM
counters separately. Each range contains two complete request times. To
recreate the inputs, build the 650 numbered report paragraphs from the
[DeepSeek benchmark fixture](../nlp/gpu/metal_deepseek_test.go) and encode
the text with the Qwen checkpoint tokenizer. Send the first `n` IDs to
`/v1/completions` with `max_tokens=1`, `temperature=0` and
`cache_prompt=false`. For the logit check, teacher-force the next four
IDs from the same encoded report after each prefix.

| Prompt tokens | 256 rows, s | 512 rows, s | Lowest cross-width cosine | Highest cross-width TV | Same top token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.282–0.283 | 0.283–0.284 | 1.00000 | 0.00000 | 5/5 |
| 512 | 1.064–1.100 | 0.869–0.904 | 0.95672 | 0.14302 | 5/5 |
| 2,048 | 4.172–4.205 | 3.393–3.406 | 0.86286 | 0.95817 | 4/5 |
| 6,144 | 13.278–13.292 | 10.896–10.897 | 0.98059 | 0.22974 | 5/5 |

The larger tile increased prompt throughput by 22–23% on the three longer
inputs. The complete distributions failed the existing 0.995 cosine and
0.10 total variation gates. Fixing the last prompt row and four subsequent
input IDs per history allowed all three engines to score the same positions.
On the final 2,048-token row, the 256-row run selected ID 5395 with a
0.844 logit margin. The 512-row run selected 10121 with a 1.514 margin.
Independent llama.cpp b13435 with 512-row batches, Metal flash attention
and F16 KV selected 2236 with a 2.176 margin. The prompt ends in
“shares books between local”. The two GoAI runs picked “ staff” and
“ usage”, respectively. The peer picked “ book”. The next word in the
held-out report is “ branches” (ID 22371). All 20 full vocabulary rows
per engine were finite. The test excluded this candidate from an automatic
chunk-size change.

For the 512-token report prefix, trace the 511 positions processed by
cache-only prefill. The server evaluates the last prompt token separately
to obtain its logits. The physical-row settings therefore produced
256 + 255 rows and 511 rows. Capturing intermediate activations preserved
all five full logit vectors bit for bit within each width.

* At block 0, the normalized 511 × 2,048 inputs matched bit for bit.
  Projecting those inputs with the two F32 2,048 × 32 beta and alpha
  weights produced a maximum difference of 0.00000763 across widths.
  Both results agreed with a float64 dot product within 0.00000787.
  Across 11 sampled positions, the prepared DeltaNet Q/K/V rows matched
  exactly and its scan output differed by at most 0.0000004.
* Compare the complete top-eight expert sets at every one of the 511
  positions, using zero-based block and position indices. Blocks 0 and
  1 selected identical sets. In block 2, position 96, the eighth expert
  changed from 186 to 85. The eighth-to-ninth logit gaps were 0.000340
  and 0.0000453. For that position, the relative L2 distance between
  the two residuals increased from 0.000170 before the routed experts
  to 0.016177 afterward.
* Recompute routing in float64 using each captured normalized row and the
  GGUF router weights. Both top-eight lists matched their corresponding
  Metal results. Independently dequantizing the selected experts' gate,
  up and down matrices and evaluating their weighted SwiGLU outputs
  reproduced each Metal residual within 0.00000031 relative L2. Holding
  the 256-row expert list fixed for both inputs reduced the cross-width
  distance to 0.000173. This identifies routing as the amplifier at
  the first changed expert set. The test did not attribute later
  differences to a single projection.
* On dense Qwen3.5-2B-Q4_K_M, which also uses DeltaNet and full-attention
  blocks, the 512-token report prefix yielded the same five greedy IDs
  across widths. The minimum cosine was 0.9999995 and the maximum total
  variation was 0.000000406.

The archived #2320 2,048-token prompt ends with an essay request. Using
those exact prompt IDs and four fixed continuation IDs (10053, 220, 15,
13), both GoAI widths and llama.cpp b13435 produced greedy IDs 7734, 220,
21, 13 and 357. Against llama.cpp the 256-row minimum cosine was 0.995018
and maximum TV was 0.04861. For 512 rows they were 0.995881 and 0.03589.
Across GoAI widths, one of the five rows fell below the 0.995 cosine
threshold (minimum 0.992865), and maximum TV was 0.02991. Keep this
fixture separate from the report-prefix history in the table above.

One ablation split only the F32 beta/alpha projections into at most 256
rows. This made all 511 block-0 beta/alpha outputs, post-DeltaNet
residuals and subsequent normalized router inputs bit-identical.
Even with identical inputs, the F32 router projections differed by up
to 0.00002194 across widths. The first expert membership change moved
to block 4, positions 306 and 469. At 2,048 report-prefix tokens the last
prompt row picked 3814, with TV 0.97793 against stock 256. At 512 tokens
the maximum TV across five rows rose from 0.14302 to 0.65720. Changing
this projection alone failed the end-to-end gate.

A second diagnostic applied the same row split to all three narrow F32
products (beta/alpha 2,048 → 64, router 2,048 → 256, shared gate
2,048 → 1). At these row counts, all three call the same F32 matrix
multiplication. This reproduced the 256-row post-routed residuals exactly
through blocks 0–2 on all 511 positions. At block 3, the first full
attention block, all 11 sampled input residuals matched, but three sampled
post-attention residuals differed. Across all 511 post-attention rows the
maximum absolute difference was 0.00003052. The first changed expert set
moved to block 6, position 382. Full-logit TV still reached 0.15150 at
512 report-prefix tokens and 0.51369 at 2,048. A follow-up can replay
block 3 with identical Q/K/V projections and compare the paged attention
output before and after the output projection.

The block-3 replay froze all 511 input residual rows from the 256-row
run. The projected query/gate, normalized Q and K, and V then matched
bit for bit. Raw paged attention first differed at token 256, where
the second 256-row span becomes eligible for grouped-query reuse. Rows
0–255 matched. All 255 remaining rows differed, by at most
0.00000120 before the head gate. Limiting only this model shape's
paged attention span to 256, alongside the three narrow F32 projections,
restored bitwise equality through the block-3 output projection.
The full expert and quantized dense matrix products still used 512 rows.

| Fixed history | Stable 512 vs stock 256 minimum cosine / maximum TV | Stable 512 vs llama.cpp minimum cosine / maximum TV |
| --- | ---: | ---: |
| 512 report-prefix tokens | 0.999763 / 0.006639 | 0.896969 / 0.965946 |
| 2,048 report-prefix tokens | 0.99999984 / 0.000135 | 0.834901 / 0.999683 |
| 6,144 report-prefix tokens | 0.99999999 / 0.000058 | 0.973335 / 0.163245 |
| 2,048 #2320 essay-request tokens | 0.99999999 / 0.000098 | 0.995021 / 0.048623 |

All 20 greedy IDs and numerical gates matched stock 256. Against
llama.cpp, the existing GoAI baseline and the stable prototype both
exceeded the distribution limits on the three report-prefix histories.
Both passed on the archived 2,048-token essay request. This leaves an
independent-reference discrepancy to resolve before promoting a new
automatic width policy.

Repeating llama.cpp b13435 with both logical and physical batch sizes
set to 256 gave bit-identical float32 logits to b13435 at 512 on all
15 scored rows: the 512- and 2,048-token report prefixes and the
2,048-token essay request. All five rows per fixture used identical
teacher-forced input IDs in both reference processes.

In two reversed-order server comparisons, the stable control processed
the 512-token report in 0.865–0.867 s versus 1.067–1.068 s for stock
256, and 2,048 tokens in 3.389–3.394 s versus 4.164–4.176 s. This
retained about 23% more prompt tokens per second on this single-slot
configuration while matching the 256-row GoAI baseline.

## DeepSeek grouped experts at 28–31 physical prefill rows

On M2 Pro at `7307eb462`, DeepSeek-V2-Lite-Chat Q4_K_M uses indexed expert projections below 32 rows. Forcing grouped Q4_K gate/up and Q5_0 or Q8_0 down projections on real layer-one weights with uniformly sampled routes gave 1.003× at 28 rows and 1.089× at 31. In a separate trace, the 25 full-width routed layers on a 31-token report selected 54.9 distinct experts per layer on average, with 461 padded projection rows. The synthetic layer selected 61 experts with 488 padded rows. Both assigned 186 expert slots per layer. Measure actual router skew before using synthetic timings to discard a borderline candidate.

| Physical rows | Fresh report, stock / grouped ms | After 128 cached report tokens, stock / grouped ms |
| ---: | ---: | ---: |
| 27 (control) | 146.0 / 145.3 | 196.7 / 196.4 |
| 28 | 150.4 / 133.1 | 202.7 / 181.4 |
| 29 | 154.9 / 134.2 | 209.1 / 183.8 |
| 30 | 159.8 / 135.5 | 216.3 / 188.0 |
| 31 | 163.8 / 136.6 | 222.5 / 191.9 |
| 32 (control) | 131.0 / 131.1 | 128.4 / 128.4 |

Each cell is a median of four complete synchronous `StepNLastInto` calls per arm in interleaved order. Score the final vocabulary row and four fixed continuation IDs on 36 report and code histories. All 120 fresh rows passed the 0.995 cosine and 0.10 total variation limits against stock and llama.cpp b13435. Of 60 cached rows, four failed cosine against stock, all at absolute position 159 on the report. Against llama.cpp, stock passed 55/60 and grouped passed 54/60. All 180 grouped top tokens matched stock. Both GoAI arms matched 179/180 peer top tokens, with the sole difference on the unchanged 27-row report-offset control. The 60 unchanged control rows matched stock bit for bit. Retain the 32-row threshold. The MoE recorder receives physical rows and row slices. The measurements cover direct decoder calls.

## Replay the trained expert assignments (#2320)

Uniform routing overstated the benefit of packing Qwen3.6's gate and up
weights on M2 Pro. On `0db6fea92` with Qwen3.6-35B-A3B UD-Q4_K_M,
capture the router's eight ordered expert IDs for block 1 over the first
128 [report token IDs](../internal/benchcompare/ggufparity/testdata/m2-20261218/qwen35moe-report-512.json).
Copy the IDs before the recorder reuses its scratch. Replay them by
giving the selected experts distinct positive scores in rank order.
Read back all 1,024 IDs to check the replay. The benchmark keeps the
mapped weights and deterministic input activations common to both cases.
It reproduces the assignments; its scores and activations are synthetic.

| Block 1 at 128 tokens | Uniform | Report |
| --- | ---: | ---: |
| Distinct experts among 256 | 251 | 143 |
| Most assignments to one expert | 10 | 61 |
| Assigned rows | 1,024 | 1,024 |
| Rows after rounding each expert up to eight | 2,056 | 1,560 |
| Original layer, GPU ms | 7.50 | 4.79 |
| Packed gate/up layer, GPU ms | 6.58 | 4.40 |

The packed experiment stored pairs of Q4_K nibbles in the order consumed
by a SIMD group, alongside FP32 scales and minima. It dequantized in
threadgroup memory so multiple query rows could reuse the weights.
The table reports median GPU time for the complete routed layer.
Reset the residual before each call, warm the pipelines, then interleave
four blocks per configuration in both directions. Each block averages
four synchronized calls. Across the two routes, every output matched the
original bit for bit. To repeat the original-layer comparison with wall
timing, set `GOAI_BENCH_QWEN35_GGUF` to the checkpoint and run:

```sh
go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalExpertPrefill$/^Qwen35MoE$/^(128|128_report)$' -benchtime=16x -count=4
```

With 512 uniformly routed tokens, packing went from 10.30 to 10.37 ms
on Qwen and 14.06 to 14.34 ms on DeepSeek-V2-Lite. Expanding gate/up
to FP32 in advance and loading the matrix fragments directly took 27.26
and 29.82 ms respectively. Grouping the launch order in bands of 2, 4,
8, 16 or 32 token tiles also failed to improve either 512-row baseline.
The results favor sharing dequantized weights across the threadgroup at
these sizes. They leave room for other representations and kernels.

For the trained decoder, retain the original GGUF for decode and cap
packing at the first four Qwen blocks. The eight extra buffers totaled
1.5 GiB and took 1.55 s to construct. Time synchronous `StepNLastInto`
from position zero on the same report. Exclude one warmup per arm and
measure four calls per arm in interleaved order. Median wall times in
milliseconds were 355.5 → 361.3 at 128 tokens, 509.7 → 511.1 at 256,
and 832.3 → 831.3 at 512. The 512-token ranges overlapped. All 15
distinct full-vocabulary rows, comprising the final prompt position and
four teacher-forced continuation positions per length, matched byte for
byte. Retain the mapped GGUF representation on this 32 GiB machine.

## Isolating gate/up and down at 127 physical rows

On M2 Pro at `12663cc59`, Qwen3.6-35B-A3B UD-Q4_K_M block 1 took
10.12–10.13 ms at 127 rows and 5.02–5.04 ms at 128. The first call
uses indexed Q4_K gate/up and Q5_K down projections. The latter uses
grouped matrix products. Both benchmarks use the same checkpoint and the
first 127 rows of the same captured 128-row route fixture. This holds
assignments fixed while changing the physical width. Capturing a fresh
127-token decoder run could produce different assignments.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalExpertPrefill$/^Qwen35MoE$/^(127_report_prefix|128_report)$' \
  -benchtime=16x -count=4
```

Change the two projections independently on eligible Qwen layers at 96–127
physical rows. Preserve the route weights and token/slot mapping when
crossing between indexed and grouped layouts. Run a fresh prompt from
position zero, then four teacher-forced continuation steps, using identical
IDs across arms. The table gives median prompt wall time in milliseconds
across report, Go source and multilingual text. All four arms ran once in
forward order and once in reverse per prompt. Timings below use the reverse
pass after every pipeline had run. They cover synchronous `StepNLastInto`
with resident weights. The 128-row control uses the production grouped path
in every arm.

| Physical rows | Production | Group both | Group gate/up only | Group down only |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 440.0 | 315.6 | 370.3 | 383.6 |
| 112 | 491.0 | 331.1 | 402.2 | 419.3 |
| 127 | 536.9 | 344.1 | 428.1 | 452.3 |
| 128 | 344.1 | 344.2 | 343.9 | 345.1 |

For each row compare all 248,320 logits. Require finite values, cosine
similarity ≥ 0.995 and softmax total variation ≤ 0.10. Count greedy agreement
separately. The 45 affected rows cover three widths, three texts and five
positions. The second sample uses 18 other offsets in the three corpora,
all at width 127. Removing one duplicate token history leaves 17 distinct
windows and 85 scored rows. Some windows overlap. The peer uses the same GGUF and
token IDs with llama.cpp b13435 on Metal and F16 KV.

| Arm | Pass vs production (45) | Pass vs peer (45) | Pass vs production at other offsets (85) | Greedy matches at other offsets (85) |
| --- | ---: | ---: | ---: | ---: |
| Production | 45 | 35 | 85 | 85 |
| Group both | 39 | 34 | 83 | 85 |
| Group gate/up only | 41 | 35 | 82 | 85 |
| Group down only | 40 | 34 | 81 | 85 |

All 15 distinct 128-row control vectors matched production byte for byte
in every arm. Each projection switch independently caused failures below the
crossover. The existing peer differences also limit what matching one
runtime's greedy choices can establish.

For indexed alternatives, replay the 127-row fixture prefix on block 1
with synthetic activations and clear the residual before each call. Exclude
one warmup and time four synchronized calls per arm in forward and reverse
order. Averaging the two medians, sorting slots by expert took 11.40 ms
against 10.23 ms. Sharing activation loads between gate and up took 9.91 ms
against 10.11 ms. Precomputing per-lane activation sums took 11.06 ms
against 10.10 ms. Those variants preserved every output bit. Sharing
weight unpacking across two, four or eight same-expert token rows took
22.83, 28.20 and 31.08 ms against 10.09 ms. That implementation also
changed the layer output by up to 5.6e-9 in absolute value. These measurements
support retaining the existing dispatch at this boundary.

## Pairing Q5_K down projections on M2 Pro

Two routed tokens assigned to the same expert need the same packed down
weights. Group their slots in pairs, unpack each Q5_K weight once, and
maintain separate FP32 sums for the two inputs. Use the existing 16-lane
shuffle tree for each sum and scatter both results to their original slots.
An expert with an odd number of assignments uses the single-input dot for
its last slot. The Q4_K gate/up projection still consumes the original
token order. The implementation uses this path on the M2 Pro Qwen geometry
at 32–127 physical rows and keeps the grouped threshold at 128.

The fixed-route 127-row block benchmark above took 8.79–8.83 ms against
10.12–10.13 ms on the parent. In the prototype, pairing only the gate/up
projection increased layer time. Four- and eight-input down projections
also lost to the two-input version. Re-running the old dot once per slot
in the new tile order took 10.24–10.26 ms. That control isolates the
benefit of reusing unpacked weights from the effect of scheduling.

Measure first streamed text for three token histories, eight greedy output
tokens, a single slot and cold prompt caches. Warm the loaded server at
each of five prompt lengths. Run parent, candidate, llama.cpp b13435, then
the reverse order. Each entry is the median of six requests in milliseconds.
The server holds the final prompt token for sampling, so a 128-token request
exercises the 127-row prefill path. The parent is `2edf031fd`.

| Request tokens | Parent | Paired down | llama.cpp |
| ---: | ---: | ---: | ---: |
| 32 | 169 | 168 | 270 |
| 64 | 285 | 263 | 266 |
| 96 | 443 | 408 | 317 |
| 112 | 504 | 467 | 347 |
| 127 | 553 | 507 | 362 |
| 128 | 555 | 508 | 363 |
| 129 | 362 | 361 | 363 |
| 256 | 549 | 550 | 542 |

Across all 48 paired requests the candidate reproduced the parent's
complete output text. It matched llama.cpp on 46. The 129-token control
accounted for both peer differences.

Hash the full finite float32 vocabulary row after each prefill and each of
four teacher-forced continuation steps. All 295 rows matched the parent
byte for byte across 59 cases. These included fresh widths from 1 to 256,
32/96/127/128-row appends after a 17-token prefix, and the 17 additional
127-token windows from the projection comparison.

## Replay the same routed layer in two runtimes (#2320)

On `fe14e826f`, capture the normalized expert inputs, router logits, ordered
expert IDs and weights inside a trained DeepSeek-V2-Lite-Chat Q4_K_M
prefill. Copy them after routing and before the recorder reuses scratch.
Match each captured bank to its GGUF tensor by checking the first 64 weight
bytes and the quantization type. Do this for blocks 1 through 25. The final
routed block processes just the output row. At 511 physical rows the
14 Q5_0 and 11 Q8_0 down banks together selected 76,650 expert slots.

Replay the captured inputs and router logits through GoAI's `MoEAdd` and
the b13435 GGML Metal backend. Both start with a zero residual and include
route selection, three quantized projections, SwiGLU, weighting and the
residual sum. Weights stay on the GPU. Build the GGML graph once per case
and submit each replay to the GPU backend directly. Verify support for
every graph node. In a separate live decoder trace, confirm the names,
types and shapes of its three `MUL_MAT_ID` weights. The trace showed
separate Q4_K gate/up projections and the matching Q5_0 or Q8_0 down
projection. The two replays selected the same expert sets in all 162,750
slots across the three captures. The worst per-token cosine similarity
across the 55,552,000 expert output elements was 0.999905.
[llama.cpp MoE graph](https://github.com/ggml-org/llama.cpp/blob/b13435/src/llama-graph.cpp#L2539-L2571) ·
[Metal indexed projection](https://github.com/ggml-org/llama.cpp/blob/b13435/ggml/src/ggml-metal/ggml-metal-ops.cpp#L3059-L3199)

Each replay excludes one warmup, resets the residual outside the timer,
and times five calls through GPU completion. Sum the 25 layer medians
within each process. Run GoAI, GGML, GGML, GoAI. Separately time the
complete synchronous decoder in the same engine order on the same IDs,
through the last vocabulary row in each physical chunk. Hold the final
input token for sampling and use an 8,192-token context. The ranges below
span the two processes per engine on the 19-core M2 Pro, Go 1.27.5.

| Request tokens | Rows in final chunk | GoAI routed layers, ms | GGML routed layers, ms | GoAI final chunk, ms | llama.cpp final chunk, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 63 | 125.4–125.6 | 129.8–130.0 | 182.1–182.9 | 168.0–179.2 |
| 512 | 511 | 398.3–398.4 | 374.0–374.4 | 650.6–652.2 | 611.3–611.6 |
| 6,144 | 511 | 395.2–395.3 | 370.7–370.9 | 1,235.8–1,241.0 | 890.6–891.6 |

The expert replay difference stayed near 24 ms at both 511-row shapes.
The complete chunk difference grew from 40 to 347 ms. Standalone replay
has its own submission, synchronization and cache costs, so these
differences locate the next comparison but do not partition model wall
time exactly.

To reproduce the layer shapes without the activation capture, the benchmark
includes the two 511-row block 1 and block 3 route fixtures from the
512-token report. The benchmark uses deterministic synthetic activations
and scores that reproduce the ranking. The table uses the trained values.

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./backend/metal -run '^$' \
  -bench '^BenchmarkMetalExpertPrefill$/DeepSeekV2Lite/(511_report_layer1|511_report_layer3)$' \
  -benchtime=8x -count=4
```

## First-text latency on short Qwen MoE prompts

On the 19-core M2 Pro, the Qwen3.6-35B-A3B UD-Q4_K_M scheduler at
`87c7067ac` ordinarily held the final prompt token for a separate decode.
For a fresh, standalone request with 2–12 input tokens, the paged F16
decoder can score that row in the same pass as its neighbors. This reuses
the existing prefill and sampling implementations. The policy checks all
resident expert banks for the measured 2,048-wide, top-eight-of-256 layout
with 512-wide experts, Q4_K gate/up and Q5_K or Q6_K down weights. A
restored prefix keeps its existing sampling policy.

Warm each physical width, disable prompt reuse and calibration, then time
eight greedy outputs from the streaming completion endpoint. Use three
different token histories and two fresh processes per engine. All engines
used 512-token batch limits, one slot and 8,192 context. GoAI used its
default attention mode. The table gives median milliseconds to first text
with the range of all six requests. All eight-token text digests agreed
across the three engines at these widths.

| Input tokens | Parent | Short-prompt sampling | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: |
| 2 | 39.1 (37.3–39.7) | 28.1 (26.9–29.9) | 44.4 (37.6–48.6) |
| 4 | 51.9 (49.8–54.7) | 36.3 (35.0–37.5) | 56.3 (55.0–58.0) |
| 8 | 65.7 (65.0–67.4) | 51.0 (49.1–51.5) | 105.1 (99.3–106.4) |
| 11 | 82.5 (80.0–83.5) | 68.0 (66.6–69.2) | 117.7 (117.1–118.1) |
| 12 | 86.5 (85.1–86.7) | 71.3 (70.4–71.5) | 123.2 (121.3–128.0) |
| 13 | 89.5 (88.8–90.0) | 89.2 (87.7–92.5) | 134.8 (133.5–136.6) |
| 16 | 101.2 (100.7–101.5) | 101.5 (97.9–103.8) | 152.9 (152.2–154.6) |
| 64 | 263.6 (262.0–264.0) | 263.9 (260.5–266.0) | 254.5 (240.9–256.0) |
| 128 | 510.8 (508.7–512.6) | 511.7 (508.0–512.5) | 350.5 (334.6–367.2) |

Freeze the input history at the prompt boundary and teacher-force four more
tokens. For 216 distinct affected histories spanning every width from two
through twelve, all 1,080 full vocabulary vectors passed cosine ≥ 0.995
and softmax total variation ≤ 0.10 against both the parent and llama.cpp.
All 1,080 greedy choices matched the parent. Both GoAI builds had the
same single greedy disagreement with llama.cpp. At control widths outside
the dispatch, all 670 tested vectors matched the parent byte for byte.

An extension test restored a 20-token prefix and appended four tokens.
Combining the sampling row there passed both distribution gates, but its
fourth continuation changed the greedy choice relative to both the parent
and llama.cpp. The fresh-only policy preserves the established extension
path. Test restored and repeated requests independently of the fresh run.

With the final policy, 940 extension and exact-repeat vocabulary vectors
matched the parent byte for byte after seeds of 20, 96, 512, 2,048 and
6,144 tokens. This includes live-slot and saved-checkpoint cases. When
the seed itself contained 2–12 tokens and used the new pass, all 400
extension and repeat vectors passed the parent distribution and greedy
checks. All 200 extension vectors also passed both checks against the
independently partitioned llama.cpp reference.

The wider expert-kernel experiment had a different outcome. A 127-row
prefill profile reported 228 ms in routed gate/up and 102 ms in paired
down. On a captured block-one route fixture, selecting matrix products for
experts with at least four assignments and indexed products for the rest
cut the complete expert layer from 8.79 to 4.52 ms. At 128 request tokens
the median of three shape-warmed HTTP requests fell from 510 to 339 ms.
At 112 tokens one fixed-history continuation reached 0.63 softmax total
variation against the parent. Additional 48–80 token windows also missed
the cosine or variation gates. Production keeps the existing expert math.

A separate single-layer trial packed each 8-by-8 weight fragment in the
order its SIMD lanes consume it. With offline-style packing and FP32 scale
metadata, the 128-row captured fixture took 3.87 ms versus 4.99 ms and
reproduced every output bit. At 1,024 rows the fastest retained layout
took 17.92 ms against 16.91 ms. The FP32-metadata layout retained 608 MiB
for the three converted banks of this layer alongside the original weights.
These timings exclude conversion. Both the retained bytes and physical
row distribution matter when pricing a packed layout.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35MoEShortFirstToken$' -benchtime=3x
```

## Dense Q8 projections during MoE prefill

A Qwen3.6-35B-A3B UD-Q4_K_M prompt executes dense Q8_0 projections in
every layer. The checkpoint has Q4_K expert gate/up weights and mostly
Q5_K expert down weights. Changing the expert kernels alone failed to
explain a large numerical discrepancy. On the fourth vocabulary row of a
112-token report, the parent and llama.cpp differed by 0.932 softmax total
variation. Recompute the same history on CPU with the original GGUF scales
and signed bytes, FP64 matrix products, and FP64 recurrent state.

The CPU reference selected ID 4331. GoAI at `e479e2be8` selected
13139 and differed from that reference by 0.99881 total variation.
Keeping the dense Q8 products in FP32, with the original expert schedule,
restored ID 4331 and reduced variation to 0.000132. Replaying a second
expert schedule with the same FP32 projections also selected 4331. This
factorial comparison distinguishes the precision of the activations
entering the experts from the arithmetic used within the experts.

On M2 Pro the fused kernel decodes a tile of 32 input channels by 64
output channels into 8 KiB of threadgroup memory. Up to 32 token rows
reuse each weight tile. It uses the existing quantized projection matrix
fragments with contiguous token rows, FP32 inputs, FP32 accumulation and
FP32 output. Eligible products have 65–2,048 rows, at least 512 input
and output channels and at least 1,048,576 weights. Input width is a
multiple of 32 and output width a multiple of 64. A partial final row
tile writes only live rows.

Replay the trained Qwen weights with deterministic FP32 inputs. For each
shape, collect four synchronized calls after two warmups in each of four
blocks, parent, trial, trial, parent. The numbers below average the two
within-block medians per arm. Times are milliseconds for the 2,048-input,
8,192-output Q8_0 projection without retained weight expansions.

| Physical rows | Parent | Fused FP32 |
| ---: | ---: | ---: |
| 65 | 3.545 | 1.319 |
| 95 | 3.651 | 1.676 |
| 127 | 3.025 | 1.594 |
| 511 | 5.177 | 3.744 |
| 1,024 | 8.418 | 7.178 |
| 2,048 | 16.158 | 14.186 |

The screen covered five actual matrix shapes. Divide absolute dot-product
error by the larger of one and the absolute FP64 result. Across the
screen the largest sampled error was 0.00105 on the parent and
0.00000344 on fused FP32. An independent one-hot test checks every output,
the end-of-buffer guard and the dispatch boundaries. It includes finite
activations above the FP16 maximum and below the smallest FP16 subnormal.

The indexed-expert experiments also held the dot product fixed while
varying output channels per SIMD group, gate/up placement and threadgroup
size. The best of 24 layouts on a 127-row trained-routing fixture took
8.51 ms versus 8.77 ms. Eighteen traversal orders and a separate sweep
of pipeline thread limits produced no comparable gain. The production
Q8 change applies to the dense projection. [Apple Metal compute guidance](https://developer.apple.com/videos/play/tech-talks/10580/)

The following serving comparison used the same original Qwen GGUF, one
slot, 8,192 context, 512-token batch and microbatch limits, eight greedy
outputs and zero prompt-cache hits. Each fresh process warmed on 96 tokens.
Run llama.cpp, parent, candidate, then reverse the order. Times are median
seconds to first streamed text with the two-process range.

| Prompt tokens | Parent | FP32 Q8 | llama.cpp b13435 F16 |
| ---: | ---: | ---: | ---: |
| 64 | 0.278 (0.264–0.292) | 0.273 (0.273–0.274) | 0.265 (0.265–0.266) |
| 96 | 0.421 (0.421–0.421) | 0.361 (0.361–0.361) | 0.307 (0.307–0.307) |
| 112 | 0.468 (0.467–0.468) | 0.420 (0.420–0.420) | 0.344 (0.343–0.344) |
| 128 | 0.515 (0.513–0.518) | 0.471 (0.471–0.471) | 0.360 (0.360–0.361) |
| 512 | 0.878 (0.876–0.880) | 0.815 (0.815–0.816) | 0.866 (0.865–0.868) |
| 2,048 | 3.365 (3.354–3.376) | 3.150 (3.149–3.152) | 3.294 (3.291–3.296) |
| 6,144 | 10.706 (10.689–10.723) | 10.117 (10.116–10.118) | 10.335 (10.334–10.336) |

At 2,048-row limits the 6,144-token medians were 10.040 s, 9.459 s and
9.357 s respectively. All three engines returned identical eight-token
text at every measured Qwen length under both batch limits. On
TinyLlama-1.1B Q8_0 the 96-token median fell from 0.098 s to 0.060 s,
and 512 tokens fell from 0.270 s to 0.234 s. The corresponding llama.cpp
medians were 0.046 s and 0.208 s. DeepSeek-V2-Lite Q4_K_M has only one
dense Q8 block weight. Its 6,144-token control showed little change.

Score five full vocabulary rows per history using cosine ≥ 0.995 and
softmax total variation ≤ 0.10. On 21 short histories an independent CPU
FP64 forward matched 97/105 parent distributions and 104/105 FP32 Q8
distributions. Greedy agreement rose from 104/105 to 105/105. The
112-token report changed from “ pairs” to “ board”. The parent assigned
“ board” 0.0025% probability, FP32 Q8 assigned 99.818%, and CPU FP64
assigned 99.826%. This panel includes known failure cases and disjoint
source windows.

On four longer report and essay inputs (512 and 2,048 tokens), distribution
agreement with CPU FP64 rose from 11/20 to 15/20 and greedy agreement from
18/20 to 20/20. The separate Hugging Face FP32 reference matched 15/20
candidate distributions and 19/20 choices. The two CPU references
themselves differ on the 2,048-token report. Its worst variation against
FP64 fell from 0.99964 to 0.38618.

Replaying 24 recurrent prefix extensions and their exact repeats kept
all 240 parent greedy choices. For the extensions, the parent and candidate
matched 99/120 and 97/120 distributions against llama.cpp, with the same
119/120 greedy choices. On four selected extensions scored on CPU FP64,
the parent passed 16/20 distribution checks and FP32 Q8 passed 18/20.
After 6,144 cached tokens a 128-token suffix retained the same top choice,
but first-row variation against FP64 rose from 0.17263 to 0.26164.

TinyLlama Q8_0 and DeepSeek Q4_K_M each matched all 75 independent
distribution and greedy checks across their fresh-prompt sweeps. The
eleven-checkpoint architecture replay reproduced all 785 previous
positions. Disk KV pages use a new namespace on supported devices for
models with Q8 block matrices. TinyLlama restored 512 new-format tokens
into a 641-token request and reproduced its fresh logits byte for byte.

Reproduce the operator checks and resident projection benchmark on M2 Pro.

```sh
go test ./backend/metal -run '^TestQ8PrefillF32$' -count=1
go test ./backend/metal -run '^$' -bench '^BenchmarkMetalQ8Prefill$' -benchtime=8x -count=4
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35MoEShortFirstToken$/rows(65|66|96|128|512)$' -benchtime=2x
```

## Smaller expert groups with FP32 Q8 inputs

At 65–127 physical prompt rows, the Qwen3.6-35B-A3B UD-Q4_K_M model
can reuse the existing grouped gate/up and down products on M2 Pro.
Single-prompt passes qualify when the 40-layer, 2,048-wide top-eight-of-256
model has resident 512-wide experts, F16 KV and aligned Q8 dense block
matrices. The Metal recorder checks Q4_K gate/up and Q5_K down at the
individual bank. Three of the 40 down banks in this checkpoint are Q6_K
and use their existing dispatch.

The dense Q8 precision dependency was visible in a crossed experiment.
With the old dense projections, grouping every eligible expert layer
reduced 128-token first-sample time by about 29% but changed a continuation
distribution by 0.666 total variation. Keeping the first 20 blocks on the
indexed path reduced that difference, at a smaller speed gain. Once the
dense projections used FP32, compare the expert schedules again on the
same checkpoint. This gives a new baseline for evaluating the change.

Across 438 fresh requests (five full vocabulary rows per request), grouping
with the FP32 baseline passed 2,189/2,190 parent distribution checks and
preserved all 2,190 greedy choices. The one cosine miss was 0.99380 with
total variation 0.000163. The corpus includes distinct windows at every
prompt length from 65 through 129. The scheduling decision uses the
actual number of expert rows after the scheduler reserves its sampling
token. The 65-token prompt is a control and the 66-token prompt is affected.

To check the physical dispatch and measure complete uncached requests, run:

```sh
export GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
go test ./nlp/gpu -run '^TestQwen35(GroupedPrefill|Q8BlockMatrices)$' -count=1
go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35MoEShortFirstToken$/rows(65|66|96|128|512)$' -benchtime=3x
```
### Serving and continuation checks

On a 19-core M2 Pro with 32 GiB of unified memory, each server ran
twice in reverse order for the second round. All three used the same
GGUF, 8,192-token context, one slot and eight greedy output tokens.
Requests had zero cache hits. The table gives median time to first
streamed text in seconds, with the two-run range in parentheses.
The GoAI parent includes the FP32 Q8 projection from #2385.

**Qwen3.6-35B-A3B UD-Q4_K_M, batch and microbatch 512**

| Prompt tokens | GoAI parent | Grouped | llama.cpp b13435 |
|---:|---:|---:|---:|
| 64 | 0.280 (0.274–0.287) | 0.273 (0.272–0.273) | 0.267 (0.265–0.269) |
| 65 | 0.267 (0.266–0.267) | 0.265 (0.265–0.266) | 0.256 (0.256–0.256) |
| 66 | 0.268 (0.268–0.268) | 0.229 (0.229–0.229) | 0.258 (0.257–0.259) |
| 80 | 0.308 (0.308–0.308) | 0.244 (0.244–0.244) | 0.286 (0.285–0.287) |
| 96 | 0.360 (0.360–0.360) | 0.273 (0.273–0.273) | 0.307 (0.306–0.309) |
| 112 | 0.419 (0.418–0.419) | 0.306 (0.306–0.307) | 0.343 (0.343–0.343) |
| 127 | 0.468 (0.467–0.469) | 0.331 (0.330–0.332) | 0.359 (0.359–0.359) |
| 128 | 0.471 (0.471–0.472) | 0.330 (0.330–0.331) | 0.360 (0.359–0.361) |
| 129 | 0.335 (0.334–0.337) | 0.332 (0.332–0.332) | 0.362 (0.361–0.362) |
| 160 | 0.389 (0.387–0.391) | 0.386 (0.385–0.387) | 0.408 (0.407–0.410) |
| 512 | 0.827 (0.827–0.827) | 0.828 (0.816–0.839) | 0.864 (0.864–0.864) |
| 2,048 | 3.166 (3.164–3.168) | 3.166 (3.163–3.169) | 3.291 (3.291–3.291) |
| 6,144 | 10.124 (10.124–10.125) | 10.128 (10.126–10.131) | 10.333 (10.331–10.335) |

Both GoAI builds emitted identical eight-token text in every cell.
On the 66-token prompt both differed from llama.cpp. The other twelve
matched across all three engines. The 64- and 65-token controls show
the remaining short-prompt lead for llama.cpp.

Against llama.cpp on the 438 fixed Qwen histories, the distribution
pass count went from 2,034 to 2,035 of 2,190. Both GoAI builds agreed
with 2,177 independent greedy choices. The two GoAI builds and llama.cpp
also emitted identical 128-token continuations on seven selected prompts,
including the 114-token cosine miss. Separate public direct-API checks
passed all 75 parent comparisons. Two-slot prefills with 65, 97, 127 and
129 total rows produced identical first choices and bit-identical subsequent
logits after alternating slot order. The Q8 KV control was also bit-identical.

For 24 divergent prefix extensions and their repeats, the new schedule
preserved all 240 parent choices in each of two cache configurations.
With one 512-token checkpoint allowed, 236/240 distribution comparisons
passed. Slot-only reuse passed 238/240. Both builds had the same actual
hit counts. Against independent llama.cpp logits on the 24 extensions,
both passed 98/120 distributions and matched 119/120 greedy choices in
the checkpoint configuration.

A separate CPU FP64 implementation decoded the same GGUF on 25 fresh
histories and six extensions. Both GoAI builds passed 150/155 distribution
comparisons (cosine at least 0.995 and total variation at most 0.10)
and matched all 155 greedy choices. The individual rows can move in either
direction. On the 114-token case, the grouped result had cosine 0.97288
and total variation 0.000865 against FP64, compared with 0.97732 and
0.000753 for the parent. On the 20-token prefix plus 128-token extension,
step two moved from 0.99224 to 0.98099 cosine. On the 96-token prefix
plus 65-token extension, the first row improved from 0.97782 to 0.99594.

### DeepSeek-V2-Lite Q8 down projection

A warmed DeepSeek-V2-Lite-Chat Q4_K_M server on M2 Pro returned sampler
token −1 on a 6,144-token report. The Qwen grouping condition is inactive
on this model. Use one slot, an 8,192-token context, 512-token batch and
microbatch, F16 KV, disabled prompt reuse, and eight greedy outputs. Warm
on the first 96 IDs of the 512-token report. Then request 64, 512, 2,048
and 6,144 IDs from the same 6,144-token report. The ordering matters to
reproduction. On the revision before the FP32 Q8 change, three fresh
processes completed all four requests. On the FP32 Q8 parent, two of
three processes failed the last request. With grouped Qwen enabled, both
DeepSeek control processes failed the last request.

Cross two dispatch decisions in one diagnostic executable. The first
switch restores the previous dense Q8 projection. The checkpoint has
one dense Q8 block weight, the first feed-forward down projection with
10,944 inputs and 2,048 outputs. The second switch extends the native
MLA value product for uneven tiles down to 513 visible keys. Reverse the
order for the second sweep and start a fresh process for every cell.

| Q8 projection | MLA value policy | Completed 6,144-token requests | Time to first text |
|---|---|---:|---|
| FP32 tile | Existing | 0/2 | Sampler error |
| Previous | Existing | 2/2 | 10.894–10.901 s |
| FP32 tile | Extended native values | 0/2 | Sampler error |
| Previous | Extended native values | 2/2 | 10.894–10.902 s |

All four successful runs produced the same eight-token text as llama.cpp
b13435. The peer took 9.106–9.108 s. The shipped fallback restores the
previous Q8 projection for this matrix shape. The experiment isolates a
dispatch that avoids the observed failure. Its first nonfinite intermediate
remains unknown. Disk KV uses a new namespace for checkpoints whose Q8
block weights can form the affected projection.

```sh
GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf \
  go test ./cmd/gollama -run '^TestMetalDeepSeekQ8Prefill$' -count=1 -v
```

## Where Qwen prefill width changes the answer

Use the 4,523-token meeting transcript from the
[growing-prompt study](perf-notes-omlx.md#growing-prompts-with-a-bounded-recurrent-cache).
Append the same three token IDs to each runtime. On an M2 Pro, the
ordinary 512-row direct Go decoder selected ID 18 at the final position.
At 1,024 rows it selected 15. Independently evaluate the original
Qwen3.6-35B-A3B UD-Q4_K_M weights on CPU using FP64 projections,
normalization, attention and DeltaNet state. The FP64 result selected
18 with a 4.846-logit margin. The packaged llama.cpp b13435 F16-KV
reference also selected 18. Against FP64 the final softmax total
variation was 0.0572 for Go at 512, 0.9161 for Go at 1,024 and
0.0135 for llama.cpp. All three still had cosine misses on this history.

### Trace the first disagreement

Copy the input and post-mixer residuals for the first 512 positions of
the first three blocks. At every routed block, copy the actual router
logits into a separate buffer before the experts use them. Compare all
four vocabulary vectors with the uninstrumented binary at each width.
Both captures reproduced the original vectors byte for byte. Intersect
the sets of valid positions across widths: the last block scores only
selected rows. This leaves 176,522 common layer-token positions.

All 512 input residuals of block 0 matched. All 512 post-DeltaNet rows
differed, by at most 2.3842e-7 per element. Restoring just the 512-row
parallel reduction used for the 2,048-by-64 F32 beta/alpha projection
reproduced the 512-row block-0 post-mixer values. The first changed
top-eight membership between Go widths occurred in block 5 at position
2,706. Width 512 selected expert 164 over 232 by 0.00001097. Width
1,024 selected 232 by 0.00000381, agreeing with FP64 at this position
despite its later greedy-token miss. Overall, 35,588 common positions
used different expert sets.
Against FP64, both widths first differed in block 0 at position 4,062,
where the FP64 eighth-to-ninth logit gap was 1.22e-6.

### Hold the expert choices fixed

At the router output, exclude all experts outside the eight chosen by
the FP64 reference. Keep Go's logits and normalized weights for the
selected experts, and its own residual, matrices, caches and reduction
order. First use the ID sets from each Go run itself: both self-replays
reproduced every ordinary vocabulary bit. The reference-based controls
then gave the following values for the last continuation at width 1,024.

| Expert memberships supplied by FP64 | Greedy ID | TV against FP64 |
|---|---:|---:|
| None | 15 | 0.91612 |
| Only the first observed disagreement | 15 | 0.84238 |
| Prompt positions only | 18 | 0.04472 |
| Three continuation positions only | 18 | 0.01278 |
| All evaluated positions | 18 | 0.00019 |

The ordinary wide graph chose different sets from FP64 at 65,538 of
176,522 evaluated positions. When all earlier choices follow FP64,
only 880 positions would select a different set. Applying the reference
sets at just those 880 positions reproduced the full intervention byte
for byte. This is a sufficient set for this trace. The maximum TV across
all four conditioned rows was 0.000571 and the minimum cosine exceeded
0.99999. The 3,527-token control retained its top IDs in ordinary Go
and FP64; the same full intervention brought maximum TV below 0.000002.

Recompute the original GGUF router in FP64 on 3,410 normalized rows
from the wide conditioned graph. Include all 880 disagreements, plus
matched low-margin and random controls from each layer. Higher precision
corrected eight of the 880 sets and changed three previously matching
sets. The maximum absolute router logit difference was 0.0000221.
The captured activation values account for most of the disputed
rankings. Correcting only the router dot product has limited reach
on this graph. [Sparse expert gating](https://arxiv.org/abs/1701.06538)

As a separate check, save the live Go prefix state at both widths and
replay the three held IDs. Replacing all recurrent matrices, convolution
windows, attention keys and values reproduced the donor's continuation
bytes. Keeping all four families reproduced the recipient. Replacing
just the keys and values of the 1,024-row state with the 512-row values
gave ID 18 and TV 0.0112 on the last row. Replacing just the recurrent
matrices gave ID 18 and TV 0.3155, while replacing matrices and
convolution windows together gave ID 15 and TV 0.7330. The state groups interact on this history.

### Test a wider physical pass

Vary only one operator family at a time inside a 1,024-row pass. On the
4,523-token prompt, splitting only DeltaNet at 512 reduced final TV to
0.00347, splitting only attention gave 0.80810, and splitting only the
feed-forward blocks gave 0.07764. Reproducing the narrower beta/alpha
reduction alone yielded the same four output vectors as splitting all
DeltaNet work. The analogous scalar shared-expert gate reduction
reproduced the feed-forward split. Combining the changes altered the
result again. A win at one operator or one token needs a second history
and a whole-request check.

A diagnostic kept the narrow F32 products and attention query spans
on the 512-row schedule while coalescing complete chunks for the wide
quantized projections and expert products. Preserve the short terminal
chunk as well as any preceding shortened chunk. A naive split rejected
a 513-row case. Coalescing only complete chunks reproduced all 60
stock-512 vocabulary vectors on fifteen held-out lengths from 513 to
4,521, including one- and two-token remainders. A separate 4,096-row
screen changed outputs on both long transcripts. Measure the 2,048-row
candidate through the host download of the fourth score vector after
a 96-token warmup, with file writes outside the timer. Use two fresh
processes per arm in reversed order and check every output byte.

| Prompt | Input tokens | Stock 512 | Coalesced 2,048 |
|---|---:|---:|---:|
| Meeting transcript | 4,523 | 7.63 s | 6.72 s |
| Meeting transcript control | 3,527 | 5.83 s | 5.20 s |
| Report prefix | 2,048 | 3.26 s | 2.83 s |
| Owner's essay request | 2,048 | 3.27 s | 2.83 s |

All sixteen vectors matched stock 512. Against independent FP64,
stock 512 passed 10/16 distributions and matched all 16 greedy IDs.
Stock 1,024 passed 11/16 and matched 15 IDs. One fixed two-part beta/alpha reduction matched
16/16 greedy IDs with 11/16 distribution passes. It also improved a
separate short-history panel from 104/105 to 105/105 distribution
passes, with unchanged greedy IDs. Check disjoint source-code and
inventory histories against new FP64 forwards before selecting it.
On the inventory's third scored row, cosine fell from 0.98285 to
0.90202. The top ID matched in both runs. On a trained block-0
2,048-by-64 beta/alpha product with 1,024 rows, two partial sums reduced
RMS error from 1.47e-6 to 0.86e-6 but took 0.146 ms versus 0.112 ms.
At 64 rows RMS error increased from 0.53e-6 to 0.83e-6. The kernel
screen did not establish a general accuracy and performance improvement.
The reference choices used by the interventions are available only
during diagnostics.

### Merged expert passes in the scheduler, December 23, 2026

`gpu.BatchSchedulerConfig.MergedPrefill` turns the diagnostic into a
production path, with a narrower idea: only the expert products run over
the merged rows. Norms, routing, attention, DeltaNet and the shared
expert keep the buffers and shapes of a 512-row pass. The residual, the
normalized inputs and the router scores of all chunks are copied into one
buffer each, and one `MoEAdd` per layer reads them.

Time to the first sampled token through `BatchScheduler`, without prompt
reuse, Qwen3.6-35B-A3B UD-Q4_K_M, M2 Pro 19-core GPU, 32 GiB, GPU idle at
the start. Three interleaved rounds per length, medians.

| Prompt tokens | 512 | Merged, up to 2,048 | Gain | 1,024 | Gain |
|---:|---:|---:|---:|---:|---:|
| 1,100 | 1.829 s | 1.691 s | 1.08x | 1.705 s | 1.07x |
| 1,537 | 2.419 s | 2.208 s | 1.10x | 2.300 s | 1.05x |
| 2,048 | 3.243 s | 2.997 s | 1.08x | 2.989 s | 1.08x |
| 2,049 | 3.297 s | 3.030 s | 1.09x | 2.955 s | 1.12x |
| 2,050 | 3.263 s | 2.954 s | 1.10x | 2.949 s | 1.11x |
| 3,527 | 5.794 s | 5.237 s | 1.11x | 5.298 s | 1.09x |
| 4,096 | 6.798 s | 6.183 s | 1.10x | 6.118 s | 1.11x |
| 4,523 | 7.561 s | 6.768 s | 1.12x | 6.872 s | 1.10x |
| 8,193 | 14.504 s | 12.994 s | 1.12x | 13.214 s | 1.10x |

Every merged run reproduced the 248,320 logits of the 512-row run bit for
bit. The 1,024-row runs changed nearly all of them. The gain stays below
the 1.12 to 1.16x of the diagnostic, which also merged the quantized
projections. Peak Metal memory grew by 154 MiB on a 4,500-token prompt;
the plan charges 210 MiB, including the host copy of the embeddings.

The pass has a price. A 40-token request that arrives 0.2 s into an
8,193-token prompt got its first token after 3.70 instead of 1.56 s
(median of three), because it waits for up to 2,048 rows instead of 512.
Its longest gap between tokens was unchanged at 173 against 168 ms, since
passes are only merged while a single request runs. The scheduler therefore
stays with single chunks for a minute after two requests ran side by side,
so this delay mostly reaches the first request of a burst.

### Reproduce the public check

The [compact parity worker](../internal/benchcompare/ggufparity/README.md#check-a-long-prefill-and-its-continuations)
takes both exact transcripts with their teacher IDs. A 4,523-token prompt
and three continuations at vocabulary size 248,320 use 3,973,120 bytes
of reference logits, compared with 4,495,585,280 bytes for every input
position. At width 1,024 the compact check reported the first greedy
mismatch at absolute position 4,525 and TV 0.92957 against llama.cpp.
At 512 rows the greedy IDs agreed and the distribution gate still found
cosine misses. Across eleven small checkpoints, the new compact
three-row traces passed all 99 distribution and greedy checks. The
existing 785-position full-row matrix reproduced its archived results.

## Go heap retained during Metal prefill

On `55c76bc91`, the Qwen3.6-35B-A3B UD-Q4_K_M Metal decoder stored a
pointer to the token embedding field of the parsed CPU model. That field
was enough to keep all 40 CPU layers reachable after upload. The
in-use heap profile included the router matrices, paired DeltaNet gate
projections and per-expert descriptors. Store the GGUF tensor descriptor
by value in the GPU decoder. Its shape and data slices still refer to the
same backing storage. The existing GGUF handle must stay open for the
decoder's lifetime.

Map the checkpoint, collect garbage and record the live Go heap. Repeat
with a constructed decoder still reachable, after an uncached prefill,
and after closing it. Use one slot, 8,192 context tokens and F16 KV. On a
19-core M2 Pro, the mapped baseline was 28.85 MiB. The post-load heap was
132.92 MiB on the parent and 29.04 MiB with the independent descriptor.
This released **103.88 MiB per live decoder**. The Go heap measurements
exclude the mapped checkpoint and the Metal weight buffers.
[Go heap profiling](https://go.dev/doc/gc-guide#Heap_profiling)

Measure prompt latency separately from the garbage collections. Warm
with 96 tokens, then submit the 512-, 2,048- and 6,144-token report
requests with eight greedy outputs. Sample the live heap and Metal
allocation after all requests. Each cell below is the mean of two fresh
processes, with each build also measured in reverse order. Time is
through the first token of the 6,144-token request.

| Build | Prefill limit | Live Go heap (MiB) | Metal allocated (MiB) | First token (s) |
|---|---:|---:|---:|---:|
| Parent | 64 | 133.46 | 20,849.59 | 25.03 |
| Independent descriptor | 64 | 29.59 | 20,849.59 | 25.05 |
| Parent | 512 | 137.00 | 20,969.09 | 10.33 |
| Independent descriptor | 512 | 33.14 | 20,969.09 | 10.32 |

At a fixed width, Metal allocation and latency were essentially unchanged.
In a separate 384-row candidate run, the Go heap was 32.14 MiB, Metal
allocation was 20,935.34 MiB, and first token took 10.91 s. The sum of
these two counters was 15.6 MiB below the 64-row parent. That comparison
also changes the computation width. On nine fixed histories, one of
45 greedy IDs changed between 64 and 384 rows and maximum softmax total
variation was 0.730. The two counters cover different allocations and
do not establish the peak memory needed for a safe plan.
[Metal resource allocation](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize)

At unchanged widths of 64 and 512, compare all five vocabulary rows on
each of the nine histories. All 90 rows matched the parent byte for byte.
Five additional score rows per model also matched on trained GPT-OSS,
Nemotron-H, Qwen3.5, Gemma 3, LFM2, LFM3, Spark and TinyLlama.
GPT-OSS's incremental live Go heap fell from 27.13 MiB to 0.17 MiB.
TinyLlama already held a separate embedding descriptor. The independent
eleven-model reference corpus passed at 785 positions with 774 matching
greedy IDs.

The benchmark below excludes garbage collection from construction time.
Its retained-heap metric measures the change from an already mapped GGUF.

```sh
GOAI_BENCH_QWEN35_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^$' -bench '^BenchmarkQwen35MetalLoad$' -benchtime=1x -count=2
```


## Indexed gate/up threadgroups on short Qwen prompts

Keep Qwen3.6-35B-A3B's Q4_K dot products and existing Q5_K down product
fixed. Change the mapping of expert slots and output channels onto
threadgroups. The parent uses two SIMD groups to produce two channels,
with a threadgroup barrier between the projections and SwiGLU. Test
one, two, four and eight pairs per threadgroup. Separately let one SIMD
group compute both projections sequentially. Cross both choices with
slot groups of one, eight and 64 in the dispatch grid. Check the pipeline
and launch parameters in each fresh process.

On M2 Pro, block one with 63 synthetic activation rows and the first
63 rows of the captured report routes took 4.54–4.58 ms in the two
verified parent controls.
The fastest of the 24 verified variants took 4.56 ms. With one slot per
grid group, increasing parallel projection pairs from one to eight
raised the layer time from 4.89 to 5.58 ms. These are ten synchronized
calls per arm after warmup. The screen found no request-level candidate.

## Short MoE prefill with partially resident checkpoints

On a 19-core M2 Pro with 32 GiB and Go 1.27.5, the first 512-token
DeepSeek-V2-Lite request took 1.324 and 1.357 s in two fresh GoAI
processes at 7917dd82b. Both processes first served 96 tokens. One served
64 tokens before the first 512-token prompt and the other served them
afterward. The five 512-token repeats across the two processes took
0.613–0.618 s with zero reused tokens. The corresponding first requests on
llama.cpp b13435 took 0.612 and 0.608 s. Each client sent exact token
IDs to a one-slot server, requested greedy generation, disabled prompt
reuse and checked the server's reported token counts. DeepSeek used
reconstructed F16 KV. Context was 8,192 and batch and microbatch were
both 512. The 16-token DeepSeek completions on this history still
differed across engines.

A separate reverse-order width sweep retained the same 512-token prompt
and its first token. Narrowing physical batches made subsequent requests
slower. Median repeated times at limits 64, 128, 256 and 512 were
1.347, 0.881, 0.696 and 0.615 s respectively. At limit 512 both the first and repeated requests
took about 0.62 s. The cause of the earlier 0.7 s delay remains open.

For the checkpoint-residency experiment, alternate Qwen3.6-35B-A3B
UD-Q4_K_M and DeepSeek-V2-Lite-Chat Q4_K_M on each process launch. Use
the 96-token report as the first HTTP request, repeat it with zero cache
hits, then run 64 and two 512-token prompts. Run the controls in reverse
order as well. Count the file pages already resident with Darwin
`mincore` before launch. In a separate control, read a byte from each
file page before the timer starts and measure residency again. This
precondition represents an already cached checkpoint. For each request
record streamed text digests, process page-ins and disk bytes read.
Measure from process launch to first text and from request submission to
first text. GPU command timestamps cover only submitted device work.

The Metal trial added each mapped allocation to one residency set,
attached it to the queue and requested residency before committing the
initial warm-up command. The process held the set until exit. The device
accepted 371 buffers (20.01 GiB) for Qwen and 79 (9.03 GiB) for DeepSeek. A separate arm asked Darwin for
`MADV_WILLNEED` on each mapped range of at least 32 MiB. All arms used
the same binary. A native marker verified the active arm, and generated
text matched the GoAI control for each request. The table gives medians
of two processes per condition. “First” starts at the 96-token request.
“Launch” includes loading and the one-token serving warm-up.

| Checkpoint and condition | File cache at launch | First (s) | Launch to first text (s) | Repeated 512 (s) | First request disk reads (MiB) |
|---|---|---:|---:|---:|---:|
| Qwen, ordinary | As found | 1.506 | 7.767 | 0.808 | 2089.2 |
| Qwen, residency set | As found | 0.320 | 6.974 | 0.809 | 0.6 |
| Qwen, read-ahead | As found | 0.464 | 12.691 | 0.808 | 6.8 |
| DeepSeek, ordinary | As found | 0.458 | 4.813 | 0.631 | 68.2 |
| DeepSeek, residency set | As found | 0.296 | 4.526 | 0.627 | 1.2 |
| DeepSeek, read-ahead | As found | 0.299 | 5.413 | 0.619 | 1.1 |
| Qwen, ordinary | Pre-read | 0.351 | 1.144 | 0.806 | 1.5 |
| Qwen, residency set | Pre-read | 0.386 | 1.175 | 0.821 | 1.6 |
| Qwen, read-ahead | Pre-read | 0.395 | 2.077 | 0.806 | 1.7 |
| DeepSeek, ordinary | Pre-read | 0.294 | 1.085 | 0.615 | 2.0 |
| DeepSeek, residency set | Pre-read | 0.293 | 1.209 | 0.617 | 2.0 |
| DeepSeek, read-ahead | Pre-read | 0.296 | 1.588 | 0.615 | 0.8 |

After the pre-read, 94.3–100% of DeepSeek pages and 100% of Qwen pages
were resident. The pre-read step is outside the timers in this table. The as-found page
counts varied across launches, so the two-sample medians do not
establish a universal cold-start speedup. A separate
experiment issued asynchronous 64 MiB file reads with `F_RDADVISE`
while starting the server. Launch to first text was 8.50 versus 8.57 s
on Qwen and 6.23 versus 4.90 s on DeepSeek. The 512-token repeat stayed
within 0.003 s. Whole-file advisory reads did not produce a repeatable
overall gain.
[Apple Metal residency sets](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets)
and [Darwin advisory reads](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fcntl.2.html).

In a separate experiment, keep residency only for the existing one-token
startup warm-up or for the first multirow prompt. Collect the mapped
expert banks from the actual decoder, sample four file pages per bank
and skip the request when all sampled pages are resident. End the
residency request when the corresponding decode or prefill returns.
Neither implementation attached the set to the process-wide queue.
Confirm the allocation count and release from native dispatch logs.

| Model | Residency lifetime | First 96 tokens (s) | Launch to first text (s) |
|---|---|---:|---:|
| Qwen | Ordinary | 1.356 | 7.188 |
| Qwen | Startup warm-up | 0.725 | 7.990 |
| Qwen | First prefill | 1.817 | 7.668 |
| DeepSeek | Ordinary | 0.381 | 4.794 |
| DeepSeek | Startup warm-up | 0.470 | 6.443 |
| DeepSeek | First prefill | 0.413 | 4.825 |

On both DeepSeek first-prefill trials, all 312 sampled pages were
already resident, so that row measures the fallback. Qwen requested
residency for 120 buffers in both first-prefill trials. Warm 512-token
latencies differed by about 0.002 s or less. These results rule out
the tested bounded residency changes as an end-to-end optimization on
these workloads.

As a final control, time the file-page reads themselves. Reading one
byte from every page before starting the process raised launch-to-text
time from 6.65 to 26.75 s on Qwen and from 4.96 to 18.10 s on DeepSeek.
Starting that read concurrently with the server took 8.22 and 5.38 s
respectively. The warm 512-token repeats changed by at most 0.006 s.
Keep the ordinary mapping policy. Hash or validate checkpoint files after timing when testing cold starts.
Reading a whole GGUF file to identify it also conditions the file cache.

## Short Lightning prefill on M2 Pro

Use the [Lightning 30B-A3B Q4_0 checkpoint](perf-notes-gguf-coverage.md#nemotron-h-hybrid-text-decoding).
Its 128 experts have input width 2,688 and hidden width 1,856.
Each token selects six. The old policy required four assignments
per expert on average. It first grouped at 86 rows, which the
single-slot server reaches on an 87-token prompt because it samples
the last token separately.

Two independent choices matter. First, group this geometry from
12 physical rows on M2 Pro. Second, for Q4_0 groups of at most
eight tokens, let each SIMD group project 16 output channels
directly. A lane reads two adjacent bytes, uses their low nibbles
for the first 16 channels of the block and the high nibbles for
the next 16. The scale is binary16 and the matrix accumulation
is float32. The up projection squares the positive result. The
down projection reads the grouped activations. Reuse the MLX4
tile layout with a separate compile-time unpacking rule.

### Separate routing from projection cost

At 64 input tokens a pilot measured 360.8 ms on the parent,
194.5 ms with earlier grouping alone and 167.8 ms with direct
small tiles. Keep the staged projection above eight rows.
At 512 input tokens, widening the register kernel to 16 and
32 rows increased median time from 762.3 to 1,796.1 ms. Splitting
all groups into eight-row tiles also lost, at 849.9 versus 768.5 ms
in a separate comparison.

### Uncached server comparison

Use Go 1.27.5, a 19-core M2 Pro and parent `85ab8affc`. Launch
parent, revision and llama-server 10566, then reverse the order.
Use one slot, context 2,048, no projector, speculation or prompt
reuse. Disable GoAI calibration. Use `-ngl 999 -fa on` for llama-server.
Warm with 85 tokens. In each process run two sweeps with eight
greedy outputs, repeat penalty one and EOS suppressed. Check zero
cached tokens. Each table entry is the median of four HTTP requests
to first nonempty streamed text in milliseconds.

Cycle these three strings with a trailing space. Repeat their
encoded IDs and truncate to lengths 12, 13, 16, 24, 32, 48, 64,
85, 86, 87, 96, 128, 256 and 512 in that order. Verify the input
IDs across servers before comparing outputs.

- The quick brown fox jumps over the lazy dog. Explain how to count the words in the following sentence.
- The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.
- A right triangle has sides of length three and four. By the Pythagorean theorem, the length of the hypotenuse is

| Tokens | Parent | Revision | llama-server |
| --- | ---: | ---: | ---: |
| 12 | 90.33 | 92.58 | 106.23 |
| 13 | 94.24 | 83.92 | 118.09 |
| 16 | 107.90 | 93.92 | 122.24 |
| 24 | 146.63 | 112.33 | 156.73 |
| 32 | 184.57 | 112.70 | 181.29 |
| 48 | 268.45 | 152.81 | 317.39 |
| 64 | 346.47 | 171.58 | 328.07 |
| 85 | 463.59 | 205.13 | 348.87 |
| 86 | 467.81 | 217.66 | 392.21 |
| 87 | 239.67 | 212.21 | 373.92 |
| 96 | 235.06 | 216.01 | 361.61 |
| 128 | 300.44 | 276.18 | 454.96 |
| 256 | 453.04 | 438.18 | 634.56 |
| 512 | 777.11 | 765.64 | 1035.00 |

The 12-token control uses the unchanged indexed path. In the short
sweep, the revision also had slower inter-token intervals on some
runs. Repeat with 64 generated tokens to separate prefill from
steady decode. At 85 input tokens the parent and revision delivered
51.56 and 51.92 tokens/s over the last 63 intervals, and total time
fell from 1,685.33 to 1,419.46 ms. The gain is concentrated in prefill.

### Numerical checks

All 112 greedy IDs across 14 prompts agreed among the three servers.
Separately compare the complete 131,072-way final logits from
`StepNLast` against the parent at 11, 12, 15, 16, 24, 31, 32, 48,
63, 64, 80, 85, 86, 128, 256 and 512 rows. Cycle inputs on Go
sorting, German prose, geometry, fiction and Japanese text.
All 80 top tokens agreed. Minimum cosine was 0.999306 and maximum
softmax total variation was 0.068847 rounded up. Grouping changes
reduction order and can change scores even with identical greedy IDs.
The maximum absolute logit difference was 0.828 rounded up.

Use the CPU reference for routed groups of 7, 8, 9, 17 and 33
assignments. With the actual checkpoint, hold the first eleven
inputs fixed and add neighbors across the dispatch boundary.
Run the MLX4 neighbor test as a control for the shared layout.

```sh
export GOAI_TEST_NEMOTRON_LIGHTNING=/path/to/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf
export GOAI_TEST_MLX_QWEN36_35B=/path/to/Qwen3.6-35B-A3B-4bit
go test ./backend/metal -run 'TestLightningExpertCrossover|TestMappedMetalSquaredReLUExperts|TestMLX4ExpertTileNeighbors' -v
```
