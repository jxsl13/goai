"""Interleave GoAI and scikit-learn SVC fits on shared training and held-out rows."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_fixtures(binary, dest, extended_linear=False, small_rbf=False):
    scorecard = dest / "scorecard.json"
    subprocess.run(
        [binary, "-test.run=^TestExportSVCScorecard$"],
        check=True,
        env={**os.environ, "GOAI_SVC_SCORECARD": str(scorecard)},
        stdout=subprocess.DEVNULL,
    )
    control = json.loads(scorecard.read_text())
    cases = [control]

    def add(name, x, y, kernels, regularization):
        x = np.asarray(x, np.float64)
        y = np.where(np.asarray(y) > 0, 1.0, -1.0)
        xt, xq, yt, yq = train_test_split(
            x, y, test_size=0.22, random_state=2903, stratify=y
        )
        scaler = StandardScaler().fit(xt)
        xt = scaler.transform(xt)
        xq = scaler.transform(xq)
        if name == "duplicate":
            copies = np.arange(0, len(xt), 7)
            xt = np.vstack((xt, xt[copies], xt[copies]))
            yt = np.concatenate((yt, yt[copies], -yt[copies]))
        for kernel in kernels:
            cases.append(
                {
                    "Name": name + "-" + kernel,
                    "Kernel": kernel,
                    "C": regularization,
                    "X": xt.tolist(),
                    "Y": yt.tolist(),
                    "Query": xq.tolist(),
                    "QueryY": yq.tolist(),
                }
            )

    cancer = load_breast_cancer()
    add("breast-cancer", cancer.data, cancer.target, ["rbf", "linear"], 1.0)
    digits = load_digits()
    add("digits-parity", digits.data, digits.target % 2, ["rbf"], 2.0)
    rng = np.random.default_rng(349)
    for name, n, d, shift, c, kernels in [
        ("overlap", 512, 12, 0.43, 1.0, ["rbf", "linear", "poly"]),
        ("high-C", 128, 4, 0.34, 8.0, ["rbf", "linear"]),
        ("duplicate", 320, 8, 0.35, 0.3, ["rbf", "poly"]),
    ]:
        y = rng.choice([-1.0, 1.0], n)
        x = rng.normal(size=(n, d))
        x[:, :2] += shift * y[:, None]
        add(name, x, y, kernels, c)
    x, y = make_classification(
        n_samples=800,
        n_features=16,
        n_informative=5,
        n_redundant=4,
        class_sep=0.85,
        weights=[0.89, 0.11],
        flip_y=0.025,
        random_state=719,
    )
    add("imbalance", x, y, ["rbf"], 1.0)
    if extended_linear:
        # Keep the original suite intact and append stress cases for the linear fit.
        dup = next(case for case in cases if case["Name"] == "duplicate-rbf")
        cases.append({**dup, "Name": "duplicate-linear", "Kernel": "linear"})
        add("digits-parity", digits.data, digits.target % 2, ["linear"], 2.0)
        rng = np.random.default_rng(90714)
        for name, n, d in [
            ("tall", 2048, 8),
            ("wide", 320, 96),
            ("rank-deficient", 640, 7),
        ]:
            y = rng.choice([-1.0, 1.0], n)
            x = rng.normal(size=(n, d))
            x[:, :2] += 0.45 * y[:, None]
            if name == "rank-deficient":
                x = np.hstack((x, x, x[:, :2] - x[:, 2:4]))
            add(name, x, y, ["linear"], 0.75)
    if small_rbf:
        for seed, shapes in [
            (81573, [(32, 4), (64, 4), (128, 8), (256, 12), (192, 48)]),
            (893123, [(96, 4), (160, 16)]),
        ]:
            rng = np.random.default_rng(seed)
            for n, d in shapes:
                for kind in ("overlap", "separated"):
                    x = rng.normal(size=(n + 40, d))
                    y = rng.choice([-1.0, 1.0], n + 40)
                    if kind == "overlap":
                        x[:, :2] += y[:, None] * 0.35
                    else:
                        x += y[:, None] * 2
                    cases.append(
                        {
                            "Name": f"small-{kind}-{n}x{d}-rbf",
                            "Kernel": "rbf",
                            "C": 1.0,
                            "X": x[:n].tolist(),
                            "Y": y[:n].tolist(),
                            "Query": x[n:].tolist(),
                            "QueryY": y[n:].tolist(),
                        }
                    )
    for case in cases:
        train = np.asarray(case["X"])
        if not case.get("Gamma"):
            case["Gamma"] = float(1 / (train.shape[1] * train.var()))
    return cases


def arrays(case):
    return [
        np.asarray(case[k], dtype=np.float64) for k in ("X", "Y", "Query", "QueryY")
    ]


def quality(c, report):
    _x, y, _q, yq = arrays(c)
    a = np.asarray(report["Alpha"])
    train = np.asarray(report["Training"])
    held = np.asarray(report["HeldOut"])
    if (
        a.shape != y.shape
        or train.shape != y.shape
        or held.shape != yq.shape
        or not all(np.isfinite(v).all() for v in (a, train, held))
    ):
        raise ValueError(f"invalid model output for {c['Name']}")
    bound = c["C"]
    if min(a) < 0 or max(a) > bound + 1e-12:
        raise ValueError(f"invalid box for {c['Name']}")
    # Subtracting the intercept cancels in the working-set gap. Public
    # decisions also expose any intercept error through margin and hinge loss.
    e = train - y
    up = ((y > 0) & (a < bound)) | ((y < 0) & (a > 0))
    low = ((y > 0) & (a > 0)) | ((y < 0) & (a < bound))
    gap = max(0.0, float(e[low].max() - e[up].min()))
    signed = y * train
    violation = max(
        0.0,
        float(np.max(1 - signed[a < bound], initial=0.0)),
        float(np.max(signed[a > 0] - 1, initial=0.0)),
    )
    norm = float(np.dot(a * y, train - report["Intercept"]))
    dual = float(a.sum() - 0.5 * norm)
    primal = float(0.5 * norm + bound * np.maximum(0, 1 - y * train).sum())
    return {
        "steps": report["Steps"],
        "supports": int(np.sum(a > 0)),
        "kkt_gap": gap,
        "margin_violation": violation,
        "dual_balance": float(abs(np.dot(a, y))),
        "dual": dual,
        "primal_dual_gap": primal - dual,
        "held_accuracy": float(np.mean((held >= 0) == (yq > 0))),
    }


def fit_sklearn(c, x, y):
    return SVC(
        kernel=c["Kernel"],
        C=c["C"],
        gamma=c["Gamma"],
        coef0=0.0,
        degree=3,
        tol=1e-3,
    ).fit(x, y)


def sklearn_worker(args):
    with (args.output / "timing.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for c in json.loads(args.cases.read_text()):
            x, y, q, _ = arrays(c)

            model = fit_sklearn(c, x, y)
            start = time.perf_counter()
            count = 0
            while count < 1 or time.perf_counter() - start < 0.025:
                fit_sklearn(c, x, y)
                count += 1
            batch = max(1, int(0.035 * count / (time.perf_counter() - start)))
            for sample in range(1, 4):
                begin = time.perf_counter_ns()
                for _ in range(batch):
                    model = fit_sklearn(c, x, y)
                writer.writerow(
                    [
                        c["Name"],
                        sample,
                        (time.perf_counter_ns() - begin) // batch,
                        "",
                        "",
                    ]
                )
            alpha = np.zeros(len(y))
            alpha[model.support_] = abs(model.dual_coef_[0])
            report = {
                "Steps": int(model.n_iter_[0]),
                "Alpha": alpha.tolist(),
                "Training": model.decision_function(x).tolist(),
                "HeldOut": model.decision_function(q).tolist(),
                "Intercept": float(model.intercept_[0]),
            }
            (args.output / (c["Name"] + ".json")).write_text(json.dumps(report))


def go_worker(binary, env, workers):
    run = subprocess.check_output(
        [
            binary,
            "-test.run=^TestSVCWorkingSetReport$",
            "-test.bench=^BenchmarkSVCWorkingSets$",
            "-test.benchmem",
            "-test.benchtime=60ms",
            "-test.count=3",
            "-test.cpu=" + str(workers),
        ],
        env=env,
        text=True,
    )
    records = []
    counts = {}
    for line in run.splitlines():
        fields = line.split()
        if (
            not fields
            or not fields[0].startswith("BenchmarkSVCWorkingSets/")
            or "ns/op" not in fields
        ):
            continue
        name = fields[0].split("/")[1]
        if workers > 1:
            name = name.removesuffix("-" + str(workers))
        counts[name] = counts.get(name, 0) + 1
        records.append(
            [
                name,
                counts[name],
                fields[fields.index("ns/op") - 1],
                fields[fields.index("B/op") - 1],
                fields[fields.index("allocs/op") - 1],
            ]
        )
    return records


def write_libsvm_fixtures(cases, dest):
    kernels = {"linear": 0, "poly": 1, "rbf": 2}
    with (dest / "manifest.tsv").open("w") as manifest:
        for c in cases:
            x, y, query, _ = arrays(c)
            fields = (
                c["Name"], *x.shape, len(query), kernels[c["Kernel"]], c["C"], c["Gamma"],
            )
            print(*fields, sep="\t", file=manifest)
            with (dest / (c["Name"] + ".bin")).open("wb") as stream:
                for values in (x, y, query):
                    np.asarray(values, dtype="<f8").tofile(stream)


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    go = {"current": args.current}
    if args.previous:
        go["previous"] = args.previous
    env = dict(
        os.environ,
        GOMAXPROCS=str(args.workers),
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    with (
        tempfile.TemporaryDirectory() as td,
        (args.output / "samples.csv").open("w", newline="") as times,
        (args.output / "quality.csv").open("w", newline="") as scores,
    ):
        d = Path(td)
        cases = make_fixtures(args.current, d, args.extended_linear, args.small_rbf)
        fixture = d / "cases.json"
        fixture.write_text(json.dumps(cases, allow_nan=False))
        (args.output / "fixtures.sha256").write_text(
            hashlib.sha256(fixture.read_bytes()).hexdigest() + "\n"
        )
        timing = csv.writer(times, lineterminator="\n")
        timing.writerow(
            ["workers", "campaign", "engine", "case", "sample", "ns", "bytes", "allocs"]
        )
        writer = None
        hashes = {}
        reference = "previous" if args.previous else "libsvm"
        arms = [reference, "current", "sklearn"]
        if args.libsvm_openmp:
            arms.append("libsvm_openmp")
        if args.libsvm:
            write_libsvm_fixtures(cases, d)
        for i in range(args.rounds):
            if len(arms) == 4:
                # A Williams square balances positions and adjacent engine pairs.
                labels = arms if i // 4 % 2 == 0 else [arms[j] for j in (0, 2, 1, 3)]
                order = [labels[(i + j) % 4] for j in (0, 1, 3, 2)]
            else:
                order = arms[i % 3 :] + arms[: i % 3]
                if i // 3 % 2:
                    order.reverse()
            reports = {}
            for arm in order:
                dest = d / f"{i}-{arm}"
                dest.mkdir()
                if arm in go:
                    records = go_worker(
                        go[arm],
                        {
                            **env,
                            "GOAI_SVC_CASES": str(fixture),
                            "GOAI_SVC_OUTPUT": str(dest),
                        },
                        args.workers,
                    )
                else:
                    worker_env = env
                    if arm in ("libsvm", "libsvm_openmp"):
                        threads = args.workers if arm == "libsvm_openmp" else 1
                        command = [getattr(args, arm), d, dest, str(threads)]
                        worker_env = {**env, "OMP_NUM_THREADS": str(threads), "OMP_DYNAMIC": "FALSE"}
                    else:
                        command = [
                            sys.executable, __file__, "--worker", "--cases", fixture,
                            "--output", dest,
                        ]
                    subprocess.run(command, env=worker_env, check=True)
                    with (dest / "timing.csv").open() as f:
                        records = list(csv.reader(f))
                expected = {(c["Name"], j) for c in cases for j in range(1, 4)}
                if (
                    len(records) != len(expected)
                    or {(v[0], int(v[1])) for v in records} != expected
                ):
                    raise ValueError("incomplete observations: " + arm)
                for row in records:
                    timing.writerow([args.workers, i + 1, arm, *row])
                for c in cases:
                    name = c["Name"]
                    raw = (dest / (name + ".json")).read_bytes()
                    report = json.loads(raw)
                    digest = hashlib.sha256(raw).hexdigest()
                    if hashes.setdefault((arm, name), digest) != digest:
                        raise ValueError(f"{arm} {name} changed across campaigns")
                    reports[arm, name] = report
                times.flush()
            if i:
                continue
            for c in cases:
                name = c["Name"]
                reference = np.asarray(reports["sklearn", name]["HeldOut"])
                for arm in arms:
                    rep = reports[arm, name]
                    held = np.asarray(rep["HeldOut"])
                    metrics = quality(c, rep)
                    if arm == "current" and (
                        metrics["kkt_gap"] > 1.001e-3
                        or metrics["margin_violation"] > 1.001e-3
                        or metrics["dual_balance"] > 1e-10 * max(1.0, c["C"])
                        or metrics["primal_dual_gap"] < -1e-9 * len(c["Y"]) * c["C"]
                    ):
                        raise ValueError(
                            f"{name} violates the fitted SVC constraints: {metrics}"
                        )
                    row = dict(
                        workers=args.workers,
                        engine=arm,
                        case=name,
                        training=len(c["Y"]),
                        features=len(c["X"][0]),
                        queries=len(held),
                        **metrics,
                        held_max_difference=float(abs(held - reference).max()),
                        held_sign_matches=int(np.sum((held >= 0) == (reference >= 0))),
                        sha256=hashes[arm, name],
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            scores, fieldnames=row, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
            scores.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small-rbf", action="store_true")
    p.add_argument("--extended-linear", action="store_true")
    p.add_argument("--libsvm-openmp", type=lambda s: Path(s).resolve())
    ref = p.add_mutually_exclusive_group()
    ref.add_argument("--libsvm", type=lambda s: Path(s).resolve())
    ref.add_argument("--previous", type=lambda s: Path(s).resolve())
    p.add_argument("--current", type=lambda s: Path(s).resolve())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--cases", type=Path)
    args = p.parse_args()
    if args.libsvm_openmp and not args.libsvm:
        p.error("--libsvm-openmp requires --libsvm")
    if args.worker:
        sklearn_worker(args)
    elif (args.previous or args.libsvm) and args.current and min(args.rounds, args.workers) > 0:
        compare(args)
    else:
        p.error("provide --current, one of --previous or --libsvm, and positive workers and rounds")
