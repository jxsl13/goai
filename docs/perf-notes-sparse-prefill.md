# Sparse prefill with a scoring model on M2 Pro (#2438)

[SpecPrefill](https://arxiv.org/abs/2502.02789) lets a small model read the
whole prompt, scores each token by attention, and prefills the target model with
only the important tokens at their original positions. This was measured and
**not added** to GoAI: it saves time on long cold prompts, but answers that need
the whole text lose facts without any sign that something is missing.

## Setup

- Target: Qwen3-8B Q4_K_M. Scorer: Qwen3-0.6B Q8_0. Both on the contiguous
  Metal decoder, MacBook Pro with M2 Pro (19-core GPU, 32 GiB), greedy decoding.
- Score: attention of the last prompt token and eight drafted tokens on each
  prompt position, averaged over all layers and heads, then over 13 neighbours.
- The best 32-token chunks are kept, plus the first chunk and always the last 512
  tokens. "20%" and "50%" are shares of the whole prompt.
- With all tokens kept, this path gives the reference summary the same negative
  log-likelihood as the normal one: 0.249 for text and 0.228 for code.

## Time

Seconds, one run each. The total adds the scorer's prompt, its eight drafted
tokens with the scores, and the target's shortened prompt.

| Prompt | Full prefill | Scorer | Draft and scores | Target 20% | Total 20% | Target 50% | Total 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| text, 8,385 tokens | 29.3 | 3.7 | 0.9 | 4.7 | 9.2 (3.2×) | 11.9 | 16.5 (1.8×) |
| code, 8,227 tokens | 28.7 | 3.6 | 0.9 | 4.4 | 8.8 (3.3×) | 11.5 | 15.9 (1.8×) |
| text, 32,193 tokens | 161.3 | 34.7 | 8.2 | 33.6 | 76.4 (2.1×) | 65.7 | 108.6 (1.5×) |
| code, 32,035 tokens | 161.0 | 37.6 | 5.1 | 24.1 | 66.8 (2.4×) | 66.6 | 109.3 (1.5×) |

## Quality

Ten made-up access codes were spread evenly over repository notes. "One fact" asks
for one code per request, and "all facts" asks for a list of all ten. "Copy a
function" counts the source lines that the answer repeats exactly. "Summary"
is the negative log-likelihood per token of the full prompt's summary, so lower
means closer to the full prompt.

| Task | Length | Full | 50% | 30% | 20% | 20%, random chunks |
|---|---:|---:|---:|---:|---:|---:|
| One fact | 8k | 10/10 | 10/10 | 10/10 | 10/10 | 2/10 |
| | 32k | 10/10 | 10/10 | – | 10/10 | – |
| **All facts** | 8k | 10/10 | 10/10 | 7/10 | **4/10** | 1/10 |
| | 32k | 10/10 | 9/10 | – | **5/10** | – |
| Copy a function | 8k | 39/44 | 39/44 | 38/44 | 35/44 | 0/44 |
| | 32k | 31/36 | 30/36 | – | 28/36 | – |
| Summary of the text | 8k | 0.25 | 0.60 | 0.92 | 1.04 | 1.79 |
| | 32k | 0.30 | 0.39 | – | 1.03 | – |
| Summary of the code | 8k | 0.23 | 0.56 | 0.70 | 1.00 | 1.51 |
| | 32k | 0.18 | 0.32 | – | 0.46 | – |

The scorer works: random chunks fail at almost everything. It finds the passage that a
question names. A question about the whole text has no single passage, and
the answer then lists the facts that survived as if they were all.

## Decision

- At 20%, half of the facts are missing from a list and a tenth of the copied
  lines change. At 50%, one fact is still missing at 32k and the gain is only 1.5×.
- A server cannot tell from a request which kind of question it is.
- The shortened KV cache is not a prefix of the next request. A chat or agent
  would pay the full prefill on its second turn, which prefix reuse avoids today.
- Models with recurrent layers, such as Qwen3.5, would build their state from the
  kept tokens only. They were not tested.

The case to revisit is a caller that asks one narrow question about one long text
and says so itself.

This is one model pair and synthetic retrieval questions on one machine. The
full 32k runs need the padding fix of #2483, without which they returned NaN.
