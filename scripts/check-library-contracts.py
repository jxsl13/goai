#!/usr/bin/env python3
"""Run the compact goai correctness suite and require every named test to pass."""

import argparse
import collections
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

CASES = {
    "tensor": ["TestCastMatchesReferenceAllPairs", "TestContiguousMatchesReferenceAllLayouts", "TestViewsShareStorage"],
    "linalg": ["TestQRReconstruct", "TestSVDReconstruct"],
    "ops": ["TestGridSampleTorchParity", "TestRealFFTCPUParity"],
    "backend/ref": ["TestFlashAttnMatchesBlockedOnlineOracle", "TestFlashAttnOracleDetectsScheduleDrift"],
    "backend/cpu": ["TestCPUMHABackwardBitIdenticalToRefF64", "TestCPUMHABackwardF32WithinCPU002"],
    "autograd": ["TestGradCheckAllOps", "TestGradCheckCatchesBadVJP", "TestBackwardGradTorchParity",
                 "TestBackwardGradFiniteDifference", "TestUnaryVJPBoundsExact"],
    "format/npy": ["TestRoundTrip"],
    "format/safetensors": ["TestLoadPythonReference", "TestRoundTrip"],
    "format/pytorch": ["TestLoadGolden"],
    "format/gguf": ["TestQ3KGoldenDecode", "TestQMatMulIQ1MMatchesDequantizedReference"],
    "nn": ["TestOptimizerResumeEquivalence", "TestOptimizerGoldenParity", "TestOptimizerTrainingDecreasesLoss"],
    "vision": ["TestViTTorchParity", "TestViTLossAndGradPortableParity"],
    "audio": ["TestWhisperLogMel"],
    "classic": ["TestGBMRegressorSklearnParity"],
    "rl": ["TestGAEParity", "TestDQNLearnsChain"],
    "nlp": ["TestQuantDeepSeekV2SkipsOnlyFiniteInactiveExperts"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosetta", action="store_true", help="run translated darwin/amd64 binaries on an arm64 Mac")
    parser.add_argument("--log", required=True, type=Path, help="output path for Go test JSONL")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    host_os, host_arch = subprocess.check_output(["go", "env", "GOHOSTOS", "GOHOSTARCH"],
                                                 cwd=root, text=True).splitlines()
    env = dict(os.environ, GOOS=host_os, GOARCH=host_arch, CGO_ENABLED="0", GOMAXPROCS="4")
    names = [name for cases in CASES.values() for name in cases]
    cmd = ["go", "test", "-json", "-short", "-count=1", "-p", "2", "-run", "^(" + "|".join(names) + ")$"]
    if args.rosetta:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            parser.error("--rosetta requires an arm64 Mac and native Python")
        env.update(GOOS="darwin", GOARCH="amd64", GOAMD64="v1")
        cmd.append("-exec=/usr/bin/arch -x86_64")
    cmd.extend("./" + pkg for pkg in CASES)
    with args.log.open("w") as log:
        rc = subprocess.run(cmd, cwd=root, env=env, stdout=log).returncode

    counts = collections.Counter()
    results = {}
    with args.log.open() as log:
        for line in log:
            event = json.loads(line)
            action = event["Action"]
            if action in ("pass", "fail", "skip"):
                counts[action] += 1
                pkg = event["Package"].removeprefix("github.com/jxsl13/goai/")
                results[pkg, event.get("Test")] = action
    missing = [(pkg, name, results.get((pkg, name))) for pkg, names in CASES.items()
               for name in names if results.get((pkg, name)) != "pass"]
    print(json.dumps({"required": len(names), "passed_required": len(names) - len(missing),
                      "missing_skipped_or_failed": missing, "terminal_events": counts, "go_exit": rc,
                      "go_version": subprocess.check_output(["go", "version"], cwd=root, text=True).strip(),
                      "target": subprocess.check_output(["go", "env", "GOOS", "GOARCH"], cwd=root, env=env,
                                                        text=True).splitlines(),
                      "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()}))
    return rc or bool(missing)


if __name__ == "__main__":
    sys.exit(main())
