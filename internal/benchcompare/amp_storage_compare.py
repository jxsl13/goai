"""CPU counterpart to BenchmarkAMPStorage for finite half gradients."""

import statistics
import timeit

import torch


def cases(dtype):
    master = ((torch.arange(1024**2) % 251 - 125).float() / 257).reshape(1024, 1024)
    weight = master.to(dtype)
    gradient = weight.clone()
    inv = torch.tensor(1.0 / 65536)
    found = torch.zeros(())
    opt = torch.optim.AdamW([master], lr=0.0001, weight_decay=0.01, fused=True)

    def sync():
        weight.copy_(master)

    def unscale():
        found.zero_()
        out = gradient.float()
        torch._amp_foreach_non_finite_check_and_unscale_([out], found, inv)
        if found.item():
            raise ValueError("unexpected overflow")
        return out

    def step():
        master.grad = unscale()
        opt.step()
        sync()

    return {"Sync": sync, "Unscale": unscale, "AdamW": step}


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for dtype in (torch.float16, torch.bfloat16):
        for name, run in cases(dtype).items():
            for _ in range(10):
                run()
            times = timeit.repeat(run, number=200, repeat=7)
            print(dtype, name, round(statistics.median(times) * 1e9 / 200), "ns/op")


if __name__ == "__main__":
    main()
