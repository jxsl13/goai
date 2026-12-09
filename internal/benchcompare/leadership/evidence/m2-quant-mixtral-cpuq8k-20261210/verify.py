"""Recompute the published CPU timings and logit-quality summaries without a model."""

import collections
import itertools
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
ARMS = ("previous", "final", "cpp")


def read(name):
    return json.loads((ROOT / name).read_text())


def verify():
    manifest = read("manifest.json")
    rows = read("timings.json")
    budgets = (1, 4, 8, 12)
    assert len(rows) == 72
    assert {(r["round"], r["workers"], r["arm"]) for r in rows} == set(
        itertools.product(range(6), budgets, ARMS))
    summary = {}
    for workers in budgets:
        case = summary[workers] = {}
        subset = [r for r in rows if r["workers"] == workers]
        orders = set()
        for round_number in range(6):
            run = sorted((r for r in subset if r["round"] == round_number),
                         key=lambda r: r["order_position"])
            assert [r["order_position"] for r in run] == [0, 1, 2]
            orders.add(tuple(r["arm"] for r in run))
        assert orders == set(itertools.permutations(ARMS))
        for arm in ARMS:
            samples = [r for r in subset if r["arm"] == arm]
            process_medians = []
            for row in samples:
                times = row["raw_ms"]
                assert len(times) == 3 and all(math.isfinite(x) and x > 0 for x in times)
                assert statistics.median(times) == row["median_ms"]
                if arm != "cpp":
                    assert row["packed_matrices"] == 113
                    assert row["output_sha256"] == manifest["logits_sha256"]["go"]
                process_medians.append(row["median_ms"])
            ms = statistics.median(process_medians)
            case[arm] = {"ms": ms, "tokens_per_second": 64000 / ms}
        case["vs_previous"] = case["previous"]["ms"] / case["final"]["ms"]
        case["vs_cpp"] = case["cpp"]["ms"] / case["final"]["ms"]

    controls = read("quality.json")
    for workers in budgets:
        for arm in ARMS:
            record = controls["by_worker"][str(workers)][arm]
            expected = manifest["logits_sha256"]["cpp" if arm == "cpp" else "go"]
            assert record["sha256"] == expected
            if arm == "cpp":
                assert (record["rows"], record["vocab"]) == (64, 4096)
            else:
                assert record["backend"] == "cpu-q8k"
                assert record["model_matrices"] == record["packed_matrices"] == 113
                assert record["packed_bytes"] == 26824704
                assert record["hashes"] == [expected]
    for arm, check in controls["against_fp64"].items():
        by_pos = check["rows"]
        assert [r["position"] for r in by_pos] == list(range(64))
        assert [r["input_token_id"] for r in by_pos] == [(3 + 53*i) % 4096 for i in range(64)]
        assert check["logits"] == 64 * 4096 and check["reference_sha256"] == manifest["logits_sha256"]["fp64"]
        assert check["candidate_sha256"] == manifest["logits_sha256"][arm]
        assert check["top1_agree"] == sum(r["top1"][0] == r["top1"][1] for r in by_pos)
        assert check["top5_overlap"] == sum(r["top5_intersection"] for r in by_pos) / (64 * 5)
        assert math.isclose(check["mean_kl"], statistics.mean(r["kl_go_cpp"] for r in by_pos))
        assert check["max_abs"] == max(r["max_abs"] for r in by_pos)
    fixture = read("fixture.json")
    assert len(fixture["tensors"]) == 43
    assert collections.Counter(t["qt"] for t in fixture["tensors"].values()) == {0: 14, 12: 29}
    assert fixture["payload_sha256"] == manifest["tensor_payload_sha256"]
    return summary


if __name__ == "__main__":
    for workers, result in verify().items():
        print(f"{workers:2} workers, median ms for 64 steps: "
              f"previous={result['previous']['ms']:.3f}, final={result['final']['ms']:.3f}, "
              f"C++={result['cpp']['ms']:.3f}, final vs previous={result['vs_previous']:.3f}x, "
              f"final vs C++={result['vs_cpp']:.3f}x")
