# Qwen4 on Metal

Qwen4 (`qwen4exp`) extends the Qwen3.5 mixture-of-experts hybrid with

- four residual streams that hyper-connections join before and after each
  sublayer,
- attention over the best 512 blocks of four positions plus the positions
  after the last complete block,
- an n-gram layer that looks up 16 rows per token in a table with more
  than 10 GiB.

`nlp.QuantQwen4` is the CPU reference. gollama runs the model on Metal with
shared binary16 KV (#2446).

## The n-gram table stays on the SSD

The row numbers follow from the token IDs. The server therefore never
uploads `per_layer_token_embd.weight` and leaves it out of the memory plan.
For each chunk it computes all row numbers, removes duplicates, reads the
rows in parallel and uploads the decoded values as one input buffer. While
Metal computes a prompt chunk, the host already reads the rows of the next.

With Qwen4-35B-A3B Q4_K_M, 19.90 GiB of weights go to Metal and 10.73 GiB
stay in the file. On a MacBook Pro with M2 Pro (19 GPU cores, 32 GiB) the
plan offers 8 slots and 139,616 shared KV tokens.

The six prompts below need 362,041 distinct rows, counted per chunk:

| Run | reading rows | model waited |
|---|---:|---:|
| first | 2.45 s | 0.81 s |
| second, rows partly in the page cache | 0.69 s | 0.26 s |

These are totals for 30,412 prompt and 1,200 generated tokens. Reading
ahead matters most for prompts. A generated token is only known when the
previous step ends, so the model always waits for its 16 rows.

## Comparison with llama.cpp

Qwen4-35B-A3B Q4_K_M, M2 Pro, one request at a time, 200 greedy tokens,
prompts with source code that no cache knows. The servers ran alternately,
twice each: gollama with its defaults, llama-server b13171 with
`-c 16384 -np 1`. Ranges cover both runs of both prompts.

| Prompt tokens | gollama prefill | llama.cpp prefill | gollama decode | llama.cpp decode |
|---:|---:|---:|---:|---:|
| 954, 956 | 405–423 tok/s | 452–483 tok/s | 36.2–37.2 tok/s | 32.5–33.2 tok/s |
| 3,828, 3,841 | 406–432 tok/s | 442–446 tok/s | 32.6–34.3 tok/s | 32.0–32.6 tok/s |
| 10,361, 10,472 | 404–408 tok/s | 430–431 tok/s | 31.3–31.8 tok/s | 31.4–31.6 tok/s |

gollama decodes short contexts about 12% faster and is level with
llama.cpp at 10,000 tokens. Its prefill is 3 to 15% slower. llama.cpp also
starts faster on a first launch: gollama calibrates for about 19 s and
then caches the result.

Greedy tokens were compared with llama.cpp on the same token IDs, feeding
llama.cpp's choice after each step. Two short prompts agree in 24 of 24
steps. A prompt with 4,525 tokens agrees in 23 of 24: at the other step
llama.cpp rates two tokens within 0.02 of each other in log probability,
and the CPU reference picks the same token as Metal.

## What made prompts faster

Times for one 512-token chunk or one layer, on the same machine:

| Change | before | after |
|---|---:|---:|
| Read selected keys by block with fixed loop bounds, 4 heads per group (512 rows, 4,096 positions) | 78 ms | 22 ms |
| The same for one decode row, 1 head per group | 0.58 ms | 0.36 ms |
| Allow the float32 path for binary16 products with 260 columns, whole chunk | 1.20 s | 1.06 s |
| Prefill 512 instead of 256 rows at once, 10,472-token prompt | 30.3 s | 25.9 s |

Eight heads per group were slower than four (54 ms), and four were slower
than one for a single row (0.46 ms). A chunk of 1,024 rows was no faster
than 512.

Calibration measures only 256 rows within its time limit. The M2 Pro
planner therefore keeps its 512-row default for Qwen4, if that costs at
most 1/16 of the context.

## Limits

- Metal only. Vulkan and CUDA do not run Qwen4.
- No images, MTP, LoRA adapters, control vectors, disk KV cache, Q8 KV,
  contiguous KV, or experts outside Metal memory.
- The index stores binary16 keys as llama.cpp does with its KV cache. When
  two blocks have nearly equal scores, Metal can select the other one than
  the float32 CPU reference.
