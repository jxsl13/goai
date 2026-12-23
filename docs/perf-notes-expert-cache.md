# Experts on demand from the SSD

A mixture-of-experts model uses few of its weights per token:
Qwen3.6-35B-A3B selects 8 of 256 experts per layer. gollama can keep the
experts that are selected often in Metal memory and read the others from
the GGUF. Models that exceed the memory then run without swapping, and
every selected expert is computed.

## How a layer runs

1. Metal computes the router and writes the selection to a shared buffer.
   The host waits for this command buffer.
2. The host looks up the experts of the batch and reads the missing ones
   with up to eight parallel reads directly into the shared Metal bank.
3. Metal computes the experts. If a prompt chunk selects more experts than
   the bank holds, several passes run, and the reads for the next pass run
   during the current one.
4. The outputs of all passes are added in one step, in the order that the
   path with resident experts uses.

An expert's rank is its selection count with a half-life of 512 tokens.
If an expert batch does not fit, its rare experts take turns in an eighth
of the slots, so a long prompt does not empty the cache.

With all experts in memory, the results equal the resident path bit for
bit. With fewer slots, a small batch can use the grouped kernels where the
resident path uses the indexed ones, and an output differs by rounding,
at most 1e-4 relative in the tests.

## Results

Apple M2 Pro (19 GPU cores, 32 GiB), Qwen3.6-35B-A3B UD-Q4_K_M (20.6 GiB),
one stream, greedy, `--calibrate off`, up to 200 tokens per answer. The
four prompts ran in this order on a new server, so the first one starts
with an empty cache. All answers were identical in every configuration.

| Experts in memory | | code (29 tokens) | prose (24) | summary (2,396) | short question (18) |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 of 256 (default) | decode tok/s | 50.7 | 50.6 | 48.8 | 52.1 |
| | prefill tok/s | 102 | 171 | 634 | 150 |
| 233 (17,000 MiB) | decode tok/s | 17.0 | 28.3 | 31.0 | 31.8 |
| | prefill tok/s | 25 | 59 | 486 | 95 |
| | hit rate | 0.857 | 0.972 | 0.973 | 0.991 |
| 178 (13,000 MiB) | decode tok/s | 16.9 | 25.6 | 26.3 | 25.3 |
| | prefill tok/s | 26 | 52 | 432 | 59 |
| | hit rate | 0.855 | 0.955 | 0.905 | 0.941 |
| 123 (9,000 MiB) | decode tok/s | 16.3 | 16.8 | 18.6 | 15.8 |
| | prefill tok/s | 29 | 53 | 325 | 43 |
| | hit rate | 0.835 | 0.892 | 0.766 | 0.855 |

The 233-slot row shows the fixed cost: with almost no reads, waiting for
the router in each of 40 layers takes a token from 19 to 31 ms. gollama
therefore uses the cache only for models that do not fit.

### A model larger than the memory

Qwen3.6-35B-A3B Q8_0 has 34.36 GiB of weights, the Mac 32 GiB. With
`--moe-cache-mib 0` gollama refuses it: 12.05 GiB are missing. By default
it keeps 153 of 256 experts per layer (19.05 GiB) and offers 38,400 tokens
of context. llama-server b13171 ran afterwards with `-c 38400 -np 1` and
its automatic placement, which leaves expert weights on the CPU. One run
each, same prompts and order as above.

| | | code | prose | summary | short question |
| --- | --- | ---: | ---: | ---: | ---: |
| gollama | decode tok/s | 9.8 | 14.5 | 16.4 | 11.5 |
| | prefill tok/s | 13.6 | 34.8 | 274 | 27.3 |
| | hit rate | 0.849 | 0.936 | 0.854 | 0.904 |
| llama.cpp | decode tok/s | 2.5 | 3.4 | 3.1 | 2.7 |
| | prefill tok/s | 4.8 | 3.3 | 25.1 | 2.2 |

gollama started in 1.8 s and swapped nothing out. llama.cpp needed 86 s to
start, and 9.9 million pages were swapped out while it ran. Its log
recommends `--load-mode none` for this placement, which was not tried.

## What decided the speed

| Change | Effect |
| --- | --- |
| Expert banks in a `MTLResidencySet` | 0.3 to 17 tok/s when the file cache fills the memory |
| 512, 1,024 or 2,048 prompt rows per chunk | no clear difference (432, 397 and 409 tok/s) |
| Poll the command buffer status instead of `waitUntilCompleted` | slower, 23 to 28 instead of 28 to 31 tok/s |
| Poll an `MTLSharedEvent` | slower, 11 to 14 tok/s |

Without a residency set, the driver unwired part of the banks whenever the
GPU was idle and free memory was short. The GPU was idle after every
layer. Reads took 3 s of a run that lasted minutes, which pointed away
from the SSD: the device had only 9 of its 22 GiB in use.

The shared event was faster in a test with small buffers (12.8 instead of
15.8 ms for 40 round trips). In the decoder, the GPU started each command
buffer about 0.9 ms after the commit. The blocking wait stayed.
