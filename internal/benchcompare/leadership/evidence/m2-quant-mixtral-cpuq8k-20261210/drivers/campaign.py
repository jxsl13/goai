"""Fully crossed latency and quality gates for the final CPUQ8K serial expert path."""

from pathlib import Path
import itertools, subprocess, json, hashlib, time, statistics, os, sys

d = Path(__file__).resolve().parent
x = d.parent
fixture = x.parent / "held-768-512-4-q4k.gguf"
ids = x / "held-id-only.gguf"
bin = {"previous": x / "q8k", "final": x.parent / "release-packed", "cpp": x / "probe"}
assert (
    hashlib.sha256(fixture.read_bytes()).hexdigest()
    == json.loads((x / "fixture.json").read_text())["source_sha256"]
)
assert (
    hashlib.sha256(ids.read_bytes()).hexdigest()
    == json.loads((x / "fixture.json").read_text())["copy_sha256"]
)
start = time.monotonic()
rec = []
quality_hash = {}


def run(arm, w, output, env):
    cmd = (
        [bin[arm], ids, str(w), output] if arm == "cpp" else [bin[arm], fixture, output]
    )
    v = subprocess.run(cmd, capture_output=True, env=env, timeout=240)
    if v.returncode:
        raise ValueError((cmd, v.stderr[-2000:]))
    info = json.loads(v.stdout)
    if arm != "cpp":
        assert (
            info["backend"] == "cpu-q8k"
            and info["packed_matrices"] == info["model_matrices"] == 113
        )
        assert info["packed_bytes"] == 26824704 and set(info["hashes"]) == {
            "6109d08199665e9547277815ef42bc17e99cbb84ecc875130afe0261aa97a916"
        }
    return info, v.stderr


workers = (1, 4, 8, 12)
arms = ("previous", "final", "cpp")
orders = list(itertools.permutations(arms))
for w in workers:
    e = dict(os.environ, GOMAXPROCS=str(w), VECLIB_MAXIMUM_THREADS=str(w))
    for arm in arms:
        output = d / f"quality-{arm}-{w}.f32"
        info, logs = run(arm, w, output, e)
        (d / f"quality-{arm}-{w}.json").write_text(json.dumps(info))
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        assert len(output.read_bytes()) == 64 * 4096 * 4
        if arm != "cpp":
            assert (
                digest
                == "6109d08199665e9547277815ef42bc17e99cbb84ecc875130afe0261aa97a916"
            )
        assert quality_hash.setdefault(arm, digest) == digest
        if (
            arm == "cpp"
            and json.loads((d / "version.json").read_text())["rolling"] == "b13132"
        ):
            assert (
                digest
                == "4c4d0219e6996411d1638976cf3b2cac4fb5effd2c4f36c57182dceb39be2e73"
            )
        if arm == "cpp" and w == 12:
            (d / "cpp-12.log").write_bytes(logs)
if "--quality-only" in sys.argv:
    sys.exit(0)
for rnd in range(6):
    for k in range(4):
        w = workers[(rnd + k) % 4]
        e = dict(os.environ, GOMAXPROCS=str(w), VECLIB_MAXIMUM_THREADS=str(w))
        for pos, arm in enumerate(orders[(rnd + workers.index(w)) % 6]):
            info, _ = run(arm, w, "-", e)
            assert len(info["ms"]) == 3
            rec.append(
                dict(
                    round=rnd,
                    workers=w,
                    arm=arm,
                    order_position=pos,
                    raw_ms=info["ms"],
                    median_ms=statistics.median(info["ms"]),
                    packed_matrices=info.get("packed_matrices"),
                    output_sha256=info.get("hashes", [None])[0],
                )
            )
            (d / "raw.json").write_text(json.dumps(rec, indent=2))
    print("round", rnd + 1, len(rec), "processes", flush=True)
summ = {}
for w in workers:
    ss = summ[w] = {}
    for arm in arms:
        vals = [z["median_ms"] for z in rec if z["workers"] == w and z["arm"] == arm]
        assert [
            sum(
                z["workers"] == w and z["arm"] == arm and z["order_position"] == i
                for z in rec
            )
            for i in range(3)
        ] == [2, 2, 2]
        med = statistics.median(vals)
        ss[arm] = dict(ms=med, tokens_s=64000 / med, process_ms=vals)
    ss["new_vs_old"] = ss["previous"]["ms"] / ss["final"]["ms"]
    ss["new_vs_cpp"] = ss["cpp"]["ms"] / ss["final"]["ms"]
(d / "summary.json").write_text(json.dumps(summ, indent=2))
print("session seconds", round(time.monotonic() - start, 2), flush=True)
