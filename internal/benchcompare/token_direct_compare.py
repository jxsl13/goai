"""Compare selected token scores, policy losses and dense logit gradients."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from token_logprobs_compare import cases


def torch_cases():
    for rows, width in ((32, 4096), (128, 32000), (64, 128256)):
        for layout, padding in (("pad0", 0), ("pad64", 64), ("masked", 0)):
            for op, mode, run in cases(rows, width, padding, layout == "masked"):
                if mode != "forward":
                    yield "torch-" + op, f"{layout}/{rows}x{width}/{mode}", run


def main():
    # The initial revision predates the detached APIs. Later comparisons
    # can time both implementations of the direct path as well.
    before, after, old_simd, new_simd = sys.argv[1:]
    arms = [("before", before), ("after", after), ("direct", after),
            ("simd-before", old_simd), ("simd-after", new_simd), ("simd-direct", new_simd),
            ("torch", None)]
    if os.environ.get("GOAI_TOKEN_DIRECT_BASELINE") == "1":
        arms.insert(1, ("before-direct", before))
        arms.insert(5, ("simd-before-direct", old_simd))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    count = 4
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for method, case, run in torch_cases():
                        run()
                        ns = round(timeit.timeit(run, number=count) * 1e9 / count)
                        out.writerow((threads, trial, method, case, count, ns, ""))
                    continue
                direct = label.endswith("direct")
                bench = "^BenchmarkTokenDirect$" if direct else "^Benchmark(PreferenceLogProbs|PaddedPreference|MaskedPreference)$/.*/^(training|grpo)$"
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench={bench}",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = set()
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name.removesuffix(f"-{threads}").removeprefix("BenchmarkTokenDirect/")
                        case = case.replace("BenchmarkPreferenceLogProbs/", "pad0/").replace("BenchmarkPaddedPreference/", "pad64/")
                        case = case.replace("BenchmarkMaskedPreference/", "masked/")
                        seen.add(case)
                        out.writerow((threads, trial, label, case, count, ns, size))
                assert len(seen) == 18
                sys.stdout.flush()


if __name__ == "__main__":
    main()
