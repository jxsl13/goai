# Watermark detection

A red-green watermark marks about a quarter of the vocabulary as green after
every token and counts the green tokens in a text. Transformers and GoAI's
default lists shuffle the vocabulary to find out which tokens are green.
`WithWatermarkHashedLists` tests each token by its own keyed hash instead.

This ran on an Apple M2 Pro with Go 1.27.5 darwin/arm64, Python 3.14.7,
Transformers 5.14.1, PyTorch 2.12.1 and NumPy 2.5.1.

## One thread

Times are medians for one call on random token ids, with a green fraction of
0.25. GoAI ran with `GOMAXPROCS=1` and PyTorch with one thread.

| Vocabulary | Scored tokens | Transformers ms | GoAI shuffled ms | GoAI hashed µs | NumPy hashed µs | Transformers / GoAI hashed |
|---:|---:|---:|---:|---:|---:|---:|
| 32,000 | 128 | 13.02 | 4.07 | 0.361 | 12.42 | 36,100× |
| 32,000 | 512 | 54.09 | 16.99 | 1.470 | 14.88 | 36,800× |
| 32,000 | 2,048 | 213.56 | 67.68 | 6.788 | 21.71 | 31,500× |
| 128,256 | 128 | 51.56 | 16.92 | 0.356 | 12.25 | 145,000× |
| 128,256 | 512 | 208.87 | 67.24 | 1.440 | 15.46 | 145,000× |
| 128,256 | 2,048 | 813.66 | 272.11 | 6.900 | 21.42 | 118,000× |

The ratio compares two different green lists, because the shuffle is what
costs the time. Most of the gain is the algorithm: NumPy running the same hash
also beats Transformers by more than 1,000×, and GoAI leads NumPy by 3 to 34×.
With shuffled lists on both sides, GoAI is 3.0 to 3.2× faster on one thread.
The two libraries draw different random numbers, so neither detects text
marked by the other.

Eight PyTorch threads were 1 to 2% faster with 32,000 tokens and 10 to 42%
slower with 128,256.

## Shuffled lists before and after

The default lists are unchanged, and so are their green counts. Detection now
follows the scored token through the shuffle instead of storing the
permutation. Medians in milliseconds:

| Vocabulary | Scored tokens | Before, 1 worker | After, 1 worker | Before, 12 workers | After, 12 workers |
|---:|---:|---:|---:|---:|---:|
| 32,000 | 128 | 4.91 | 4.07 | 1.41 | 0.68 |
| 32,000 | 512 | 20.92 | 16.99 | 4.26 | 2.90 |
| 32,000 | 2,048 | 82.65 | 67.68 | 14.72 | 11.35 |
| 128,256 | 128 | 21.39 | 16.92 | 5.04 | 2.87 |
| 128,256 | 512 | 83.02 | 67.24 | 16.00 | 11.40 |
| 128,256 | 2,048 | 341.63 | 272.11 | 62.88 | 42.29 |

## Marking text

Biasing the logits still visits every token, so it gains little. On one thread
the hashed lists take 63 µs for 32,000 logits and 251 µs for 128,256. The
shuffled lists take 71 and 294 µs, and Transformers 126 and 463 µs.
GoAI biases FP64 logits and Transformers FP32.

Before this change the shuffled lists took 69 and 282 µs. Their biasing code is
the same apart from one branch. The medians are 3 to 7% higher across the four
cells, and their ranges overlap.

## Limits

- The machine was in use, with a one-minute load between 3.8 and 7.9. The
  12-worker rows vary by up to 3.7×; the one-worker detection rows are steadier.
- Old and new Go binaries alternated for five rounds. Three more rounds
  alternated the new binary with Python and are pooled with the first five.
- Tests cover the false-positive rate and the independence of the lists. They do
  not compare text quality between the two kinds of list.

## Reproduce

Set `GOMAXPROCS` in the environment; `-cpu` did not limit the workers here.

```bash
GOMAXPROCS=1 go test ./nlp -run '^$' -bench WatermarkLists
python internal/benchcompare/watermark_compare.py
```

Raw output: [Go](runs.txt) and [Python](python.txt).
