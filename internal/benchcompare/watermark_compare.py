"""Time text-watermark detection and biasing against GoAI's BenchmarkWatermarkLists.

Hugging Face Transformers shuffles the whole vocabulary for every scored token.
The NumPy rows run GoAI's hashed lists vectorized, to separate the gain of the
algorithm from the gain of the implementation.
"""

import platform
import statistics
import sys
import time

import numpy as np
import torch
import transformers
from transformers import PretrainedConfig, WatermarkDetector, WatermarkingConfig

GAMMA, DELTA, KEY = 0.25, 2.0, 0
STEP = np.uint64(0x9E3779B97F4A7C15)
LIMIT = np.uint64(int(GAMMA * 2**64))


def split_mix(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


SEED = split_mix(np.array([KEY], dtype=np.uint64) + STEP)


def numpy_detect(tokens):
    lists = split_mix(SEED + tokens[:-1] * STEP)
    green = int((split_mix(lists + (tokens[1:] + np.uint64(1)) * STEP) < LIMIT).sum())
    n = len(tokens) - 1
    return (green - GAMMA * n) / (n * GAMMA * (1 - GAMMA)) ** 0.5


def median_us(call, seconds=0.5, least=5):
    call()
    times, end = [], time.perf_counter() + seconds
    while len(times) < least or time.perf_counter() < end:
        start = time.perf_counter_ns()
        call()
        times.append(time.perf_counter_ns() - start)
    return statistics.median(times) / 1e3


def main():
    print(
        f"python {platform.python_version()} torch {torch.__version__} "
        f"transformers {transformers.__version__} numpy {np.__version__} {platform.machine()}"
    )
    rng = np.random.default_rng(1)
    for threads in sorted({1, torch.get_num_threads()}):
        torch.set_num_threads(threads)
        for vocab in (32000, 128256):
            config = PretrainedConfig(bos_token_id=None)
            config.vocab_size = vocab
            settings = WatermarkingConfig(greenlist_ratio=GAMMA, bias=DELTA)
            # Built once: its constructor shuffles a table of a million entries.
            detector = WatermarkDetector(model_config=config, device="cpu", watermarking_config=settings)
            for n in (128, 512, 2048):
                ids = rng.integers(0, vocab, n + 1)
                batch, tokens = torch.from_numpy(ids)[None], ids.astype(np.uint64)
                print(f"threads{threads}/vocab{vocab}/transformers/detect{n} {median_us(lambda: detector(batch, return_dict=True)):.2f} us")
                print(f"threads{threads}/vocab{vocab}/numpy-hashed/detect{n} {median_us(lambda: numpy_detect(tokens)):.2f} us")
            scores, last = torch.randn(1, vocab), torch.tensor([[7]])
            processor = settings.construct_processor(vocab, "cpu")
            print(f"threads{threads}/vocab{vocab}/transformers/bias {median_us(lambda: processor(last, scores)):.2f} us")


if __name__ == "__main__":
    sys.exit(main())
