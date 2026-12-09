"""Rebuild the benchmarks and regenerate the matched CPU results on Apple Silicon."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, dest, expected):
    request = urllib.request.Request(url, headers={"User-Agent": "GoAI benchmark reproduction"})
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if sha256(dest) != expected:
        raise ValueError(f"{dest.name} differs from its pinned SHA-256")


def release_files(folder, pin, download):
    tag = pin["tag"]
    archive = folder / pin["asset"]
    include = folder / "include"
    library = folder / f"llama-{tag}"
    if download:
        folder.mkdir(parents=True)
        include.mkdir()
        fetch(pin["asset_url"], archive, pin["archive_sha256"])
        with tarfile.open(archive, "r:gz") as bundle:
            members = [m for m in bundle if Path(m.name).parts[0] == library.name
                       and (m.isdir() or m.name.endswith(".dylib") or m.name.endswith("/LICENSE"))]
            bundle.extractall(folder, members=members, filter="data")
        for name, entry in pin["headers"].items():
            url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{pin['commit']}/{entry['path']}"
            fetch(url, include / name, entry["sha256"])
    if sha256(archive) != pin["archive_sha256"]:
        raise ValueError("The llama.cpp release archive does not match the campaign")
    for name, entry in pin["headers"].items():
        if sha256(include / name) != entry["sha256"]:
            raise ValueError(f"Incorrect header {name}")
    for name, digest in pin["libraries"].items():
        if sha256(library / name) != digest:
            raise ValueError(f"Incorrect library {name}")
    return include, library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="GoAI checkout of the recorded baseline")
    parser.add_argument("current", type=Path, help="GoAI checkout with the measured decoder")
    parser.add_argument("out", type=Path, help="new directory for generated files and results")
    parser.add_argument("--release", type=Path, help="existing official archive, extracted libraries and include directory")
    parser.add_argument("--go", default="go")
    parser.add_argument("--fp64", action="store_true", help="also generate the local dequantized reference and all FP64 logits")
    args = parser.parse_args()
    previous, current, out = (p.resolve() for p in (args.previous, args.current, args.out))
    meta = read_json(HERE / "manifest.json")
    go = shutil.which(args.go)
    if not go:
        parser.error("Go was not found")
    env = dict(os.environ, GOEXPERIMENT="simd", GOTOOLCHAIN="local", CGO_ENABLED="1",
               GOMAXPROCS="12", VECLIB_MAXIMUM_THREADS="12")

    def run(argv, cwd=current, save=None):
        if save is None:
            subprocess.run(argv, cwd=cwd, env=env, check=True)
        else:
            with save.open("wb") as stream:
                subprocess.run(argv, cwd=cwd, env=env, check=True, stdout=stream)

    if subprocess.check_output([go, "version"], cwd=current, env=env, text=True).strip() != "go version go1.27.5 darwin/arm64":
        parser.error("The recorded toolchain is Go 1.27.5 darwin/arm64")
    for name, digest in meta["baseline_sources"].items():
        if sha256(previous / name) != digest:
            parser.error(f"The baseline source differs: {name}")
    for name, digest in meta["measured_sources"].items():
        if sha256(current / name) != digest:
            parser.error(f"The measured source differs: {name}")

    out.mkdir(parents=True, exist_ok=False)
    work = out / "external-cpu"
    campaign = work / "release"
    campaign.mkdir(parents=True)
    release_root = args.release.resolve() if args.release else out / "llama-release"
    include, lib = release_files(release_root, meta["llama_cpp"], not args.release)

    def build_go(source, target, root=current, tags="blas"):
        dst = out / source.removesuffix(".txt")
        shutil.copyfile(HERE / "drivers" / source, dst)
        run([go, "build", "-tags", tags, "-o", target, dst], cwd=root)

    def build_cpp(source, target, libs):
        run(["xcrun", "clang++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
             "-I" + str(include), HERE / "drivers" / source, "-L" + str(lib), *libs,
             "-Wl,-rpath," + str(lib), "-o", target])

    build_go("fixture.go.txt", out / "fixture")
    build_go("decode.go.txt", work / "q8k", previous, "blas q8k")
    build_go("decode.go.txt", out / "release-packed", current, "blas q8k")
    build_cpp("decode.cpp", work / "probe", ["-lllama", "-lggml", "-lggml-base"])
    gguf = out / "held-768-512-4-q4k.gguf"
    ids = work / "held-id-only.gguf"
    run([out / "fixture", "make", gguf, "768", "512", "4", "12", "4"])
    run([sys.executable, HERE / "drivers/id_fixture.py", gguf, ids])
    if read_json(work / "fixture.json") != read_json(HERE / "fixture.json"):
        raise ValueError("The regenerated GGUF, tensor descriptors, or payloads differ")
    shutil.copyfile(HERE / "drivers/campaign.py", campaign / "campaign.py")
    shutil.copyfile(HERE / "release-pin.json", campaign / "version.json")
    run([sys.executable, campaign / "campaign.py"])
    if args.fp64:
        build_cpp("dequant.cpp", work / "dequant", ["-lggml-base"])
        build_go("check_weights.go.txt", work / "check-weights")
        build_go("oracle.go.txt", work / "oracle")
        full = work / "expanded-f32.gguf"
        run([work / "dequant", ids, full])
        run([work / "check-weights", ids, full], save=work / "weight-check.json")
        if read_json(work / "weight-check.json") != meta["weight_check"]:
            raise ValueError("Independent dequantization check failed")
        reference = work / "reference.f64"
        run([work / "oracle", full, reference])
        if sha256(reference) != meta["logits_sha256"]["fp64"]:
            raise ValueError("FP64 reference logits differ")
        for arm in ("final", "cpp"):
            run([sys.executable, HERE / "drivers/compare_logits.py", reference,
                 campaign / f"quality-{arm}-12.f32"], save=work / f"fp64-{arm}.json")
    print("Measurements:", campaign / "summary.json")


if __name__ == "__main__":
    main()
