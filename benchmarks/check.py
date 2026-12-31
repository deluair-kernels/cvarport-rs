import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg.blas import dgemv
from scipy.optimize import linprog


def verify_solutions(a):
    errors = {}
    n, m = a.shape
    path = Path("target/returns.csv")
    np.savetxt(path, a, delimiter=",", fmt="%.17g")
    targets = [a.mean(0).mean(), np.quantile(a.mean(0), 0.8)]
    for method in ["cvar:0.83", "cdar:0.83", "mad"]:
        # Full epigraph LP. For drawdown enumerate every possible preceding peak.
        c = np.zeros(m + 1 + n)
        c[m] = int(method != "mad")
        c[m + 1 :] = 1 / (n if method == "mad" else n * (1 - 0.83))
        rows = []
        cumulative = np.vstack([np.zeros(m), a.cumsum(0)])
        for i in range(n):
            if method == "mad":
                d = a[i] - a.mean(0)
                slopes = [d, -d]
            elif method.startswith("cdar"):
                slopes = cumulative[: i + 2] - cumulative[i + 1]
            else:
                slopes = [-a[i]]
            for slope in slopes:
                row = np.zeros_like(c)
                row[:m] = slope
                row[m] = -c[m]
                row[m + 1 + i] = -1
                rows.append(row)
        budget = np.zeros_like(c)
        budget[:m] = 1
        ret = np.zeros_like(c)
        ret[:m] = -a.mean(0)
        cmd = ["target/release/cvarport-cli", str(path), method, *map(str, targets)]
        lines = subprocess.check_output(cmd, text=True).splitlines()
        assert len(lines) == len(targets)
        for line, target in zip(lines, targets):
            res = linprog(
                c,
                [*rows, ret],
                [0] * len(rows) + [-target],
                [budget],
                [1],
                [(0, 1)] * m + [(None, None)] + [(0, None)] * n,
                options={
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                },
            )
            assert res.success, res.message
            p = json.loads(line)
            w = np.array(p["weights"])
            assert w.min() >= -1e-10 and abs(w.sum() - 1) < 1e-10
            r = a @ w
            assert r.mean() >= target - 1e-10
            assert abs(r.mean() - p["net_return"]) < 1e-10
            if method == "mad":
                value = np.abs(r - r.mean()).mean()
            else:
                loss = -r
                if method.startswith("cdar"):
                    s = r.cumsum()
                    loss = np.maximum.accumulate(np.r_[0, s])[1:] - s
                q = np.sort(loss)[::-1][int(n * 0.17)]
                value = q + np.maximum(loss - q, 0).sum() / (n * 0.17)
            assert abs(value - res.fun) < 1e-10 and abs(value - p["risk"]) < 1e-10

            errors.setdefault(method, []).append(abs(value - res.fun))
    return errors


DATA = Path("data/ff49.csv")
ALPHA = 0.95
WINDOW = 252
BATCH = 128
RUNS, WARMUPS = 9, 2
TOL = 1e-10
CLI = "target/release/cvarport-cli"
KERNEL = "target/release/kernel"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


def native(cmd, a):
    output = subprocess.check_output(cmd, input=a.tobytes()).decode()
    for line in output.splitlines():
        ns, result = line.split(" ", 1)
        yield int(ns), json.loads(result)


def rolling(a, blas):
    w = np.full(a.shape[1], 1 / a.shape[1])
    mass = WINDOW * (1 - ALPHA)
    k = int(np.ceil(mass))
    for i in range(RUNS + WARMUPS):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            loss = dgemv(-1.0, a.T, w, trans=1) if blas else -(a @ w)
            windows = np.lib.stride_tricks.sliding_window_view(loss, WINDOW)
            tails = np.partition(windows, -k, axis=1)[:, -k:]
            q = tails[:, 0]
            result = np.column_stack((q, (tails.sum(1) - (k - mass) * q) / mass))
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUPS:
            yield elapsed, result


def scipy_frontier(a, targets):
    n, m = a.shape
    # Independent full shortfall LP with a free threshold. Reuse sparse inputs.
    c = np.r_[np.zeros(m), 1, np.full(n, 1 / (n * (1 - ALPHA)))]
    shortfall = sparse.hstack([-a, -np.ones((n, 1)), -sparse.eye(n)])
    ret = sparse.csr_matrix(np.r_[-a.mean(0), np.zeros(1 + n)])
    lhs = sparse.vstack([shortfall, ret], format="csc")
    budget = np.r_[np.ones(m), np.zeros(n + 1)][None, :]
    bounds = [(0, 1)] * m + [(None, None)] + [(0, None)] * n
    rhs = [np.r_[np.zeros(n), -t] for t in targets]
    for i in range(RUNS + WARMUPS):
        start = time.perf_counter_ns()
        points = [
            linprog(
                c,
                lhs,
                b,
                budget,
                [1.0],
                bounds,
                method="highs",
                options={
                    "primal_feasibility_tolerance": TOL,
                    "dual_feasibility_tolerance": TOL,
                },
            )
            for b in rhs
        ]
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUPS:
            assert all(p.success for p in points)
            yield elapsed, [{"weights": p.x[:m], "risk": p.fun} for p in points]


def risks(r):
    s = r.cumsum()
    dd = np.maximum.accumulate(np.r_[0, s])[1:] - s
    mass = len(r) * (1 - ALPHA)

    def tail(x):
        q = np.sort(x)[-int(np.ceil(mass))]
        return q + np.maximum(x - q, 0).sum() / mass

    return {
        "cvar:0.95": tail(-r),
        "cdar:0.95": tail(dd),
        "mad": np.abs(r - r.mean()).mean(),
    }


def portfolio(a, point, method, target=None):
    w = np.asarray(point["weights"])
    assert w.min() >= -TOL and abs(w.sum() - 1) <= TOL
    r = a @ w
    assert target is None or r.mean() >= target - TOL
    assert abs(point.get("net_return", r.mean()) - r.mean()) <= TOL
    assert abs(point.get("master_bound", point["risk"]) - point["risk"]) <= TOL
    value = risks(r)[method]
    assert abs(value - point["risk"]) <= TOL
    if "euler" in point:
        assert abs(sum(point["euler"]) - value) <= TOL
    return {
        "risk": point["risk"],
        "mean": r.mean(),
        "recomputed_error": abs(value - point["risk"]),
        "iterations": point.get("iterations"),
        "holdings": int((w > 1e-9).sum()),
    }


def full_lp(a, method):
    n, m = a.shape
    identity = sparse.eye(n)
    shortfall = np.full(n, 1 / (n * (1 - ALPHA)))
    if method == "mad":
        centered = sparse.csr_matrix(a - a.mean(0))
        lhs = sparse.bmat([[centered, -identity], [-centered, -identity]], format="csc")
        c = np.r_[np.zeros(m), np.full(n, 1 / n)]
    elif method.startswith("cdar"):
        # d[t] >= max(0, d[t-1] - r[t] @ w). A nonnegative threshold suffices.
        lhs = sparse.bmat(
            [
                [sparse.csr_matrix(-a), None, None, sparse.eye(n, k=-1) - identity],
                [None, -np.ones((n, 1)), -identity, identity],
            ],
            format="csc",
        )
        c = np.r_[np.zeros(m), 1, shortfall, np.zeros(n)]
    else:
        lhs = sparse.hstack([-a, -np.ones((n, 1)), -identity], format="csc")
        c = np.r_[np.zeros(m), 1, shortfall]
    bounds = [(0, None)] * len(c)
    if method.startswith("cvar"):
        bounds[m] = (None, None)
    budget = np.r_[np.ones(m), np.zeros(len(c) - m)][None, :]
    solution = linprog(
        c,
        lhs,
        np.zeros(lhs.shape[0]),
        budget,
        [1.0],
        bounds,
        method="highs-ipm",
        options={
            "ipm_optimality_tolerance": 1e-11,
            "primal_feasibility_tolerance": TOL,
            "dual_feasibility_tolerance": TOL,
        },
    )
    assert solution.success, solution.message
    return solution.fun


def empirical(a):
    r = a.mean(1)
    result = {"equal": dict(mean=r.mean(), **risks(r))}
    for method in risks(r):
        p = json.loads(subprocess.check_output([CLI, DATA, method, "--rank"]))
        assert p["observations"] == len(a) and not p["dropped"]
        assert p["centered_rank"] == np.linalg.matrix_rank(a - a.mean(0))
        assert p["assets"] == DATA.open().readline().strip().split(",")[1:]
        point = portfolio(a, p, method)
        reference = full_lp(a, method)
        error = abs(reference - p["risk"])
        assert error <= TOL, (method, error)
        point.update(scipy_lp=reference, lp_abs_error=error)
        result[method] = point
    return result


def compare(engines, shape, a, targets=None):
    expected = None
    results = {}
    for name, runs in engines.items():
        samples = []
        error = 0.0
        digest = None
        for ns, output in runs:
            if targets is not None:
                assert len(output) == len(targets)
                for p, t in zip(output, targets):
                    portfolio(a, p, "cvar:0.95", t)
                output = [p["risk"] for p in output]
            values = np.asarray(output, dtype="<f8")
            assert values.shape == shape and np.isfinite(values).all() and ns > 0
            if expected is None:
                expected = values.copy()
            error = max(error, float(np.abs(expected - values).max()))
            checksum = sha(values.tobytes())
            assert digest is None or digest == checksum
            digest = checksum
            samples.append(ns)
        assert len(samples) == RUNS and error <= TOL, (name, error)
        results[name] = {
            "samples_ns": samples,
            "median_ms": statistics.median(samples)
            / 1e6
            / (BATCH if targets is None else 1),
            "max_abs_vs_rust": error,
            "sha256": digest,
            "sum": float(values.sum()),
            "last": values[-1].tolist() if targets is None else output,
        }
    for entry in results.values():
        entry["sum_abs_vs_rust"] = abs(entry["sum"] - results["rust"]["sum"])
        assert entry["sum_abs_vs_rust"] <= TOL
        entry["rust_speedup"] = entry["median_ms"] / results["rust"]["median_ms"]
    return results


def tables(result):
    data = result["empirical"]
    lines = [
        "### In-sample portfolios",
        "",
        "| Objective | Equal-weight risk | Minimum risk | Mean daily return at minimum | Holdings | Master solves | Absolute gap vs SciPy LP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("cvar:0.95", "95% CVaR"),
        ("cdar:0.95", "95% CDaR"),
        ("mad", "MAD"),
    ]:
        p = data[key]
        lines.append(
            f"| {label} | {data['equal'][key]:.8f} | {p['risk']:.8f} | {p['mean']:.8f} | {p['holdings']} | {p['iterations']} | {p['lp_abs_error']:.3g} |"
        )
    lines.extend(
        [
            "",
            "### Same-host timings",
            "",
            f"{result['host']['cpu']}, {result['runs']} measured runs after {result['warmups']} warmups. Each rolling sample averages {result['rolling_batch']} evaluations. Speedup is the engine median divided by the Rust median for that workload.",
            "",
            "| Workload | Engine | Median (ms) | Rust speedup | Max absolute difference vs Rust |",
            "|---|---|---:|---:|---:|",
        ]
    )
    labels = {
        "rust": "Rust",
        "clang": "Clang " + result["clang_flags"],
        "numpy": "NumPy",
        "scipy_blas": "SciPy BLAS + NumPy",
        "scipy_highs": "SciPy linprog (HiGHS)",
    }
    for group, work in [
        ("rolling", "Rolling VaR + CVaR"),
        ("frontier", "CVaR frontier"),
    ]:
        for engine, v in result[group].items():
            lines.append(
                f"| {work} | {labels[engine]} | {v['median_ms']:.6f} | {v['rust_speedup']:.2f}× | {v['max_abs_vs_rust']:.3g} |"
            )
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("verification needs Python assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    digest = sha(DATA.read_bytes())
    assert digest == "3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3"
    raw = np.loadtxt(DATA, delimiter=",", skiprows=1)
    a = np.ascontiguousarray(raw[:, 1:], dtype="<f8")
    n, m = a.shape
    assert (
        (n, m) == (6748, 49) and np.diff(raw[:, 0]).min() > 0 and np.isfinite(a).all()
    )
    targets = [float(a.mean()), float(np.quantile(a.mean(0), 0.8))]
    host = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    if platform.system() == "Darwin":
        host.update(
            cpu=version("sysctl", "-n", "machdep.cpu.brand_string"),
            physical_cpus=int(version("sysctl", "-n", "hw.physicalcpu")),
            ram_bytes=int(version("sysctl", "-n", "hw.memsize")),
        )
    result = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "host": host,
        "rust": version("rustc", "-V"),
        "clang": version("clang", "--version"),
        "rustflags": os.getenv("RUSTFLAGS"),
        "clang_flags": os.environ["BENCH_CFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "rscript": shutil.which("Rscript"),
        "runs": RUNS,
        "warmups": WARMUPS,
        "alpha": ALPHA,
        "window": WINDOW,
        "rolling_batch": BATCH,
        "windows": n - WINDOW + 1,
        "blas_thread_limit": 1,
        "rayon_threads": 1,
        "data": str(DATA),
        "shape": a.shape,
        "csv_sha256": digest,
        "input_f64le_sha256": sha(a.tobytes()),
        "empirical": empirical(a),
        "small_lp_abs_errors": verify_solutions(a[:31, :6]),
        "targets": targets,
    }
    packages = tomllib.loads(Path("Cargo.lock").read_text())["package"]
    result["crates"] = {
        item["name"]: item["version"]
        for item in packages
        if item["name"] in ("highs", "highs-sys", "nalgebra", "rayon")
    }
    try:
        from scipy.optimize._highspy._core import _Highs

        result["scipy_highs"] = _Highs().version()
    except ImportError:
        result["scipy_highs"] = None
    result["rolling"] = compare(
        {
            "rust": native([KERNEL, "rolling", str(m), str(BATCH)], a),
            "clang": native(["target/reference", str(n), str(m), str(BATCH)], a),
            "numpy": rolling(a, False),
            "scipy_blas": rolling(a, True),
        },
        (n - WINDOW + 1, 2),
        a,
    )
    result["frontier"] = compare(
        {
            "rust": native([KERNEL, "frontier", str(m), "1", *map(str, targets)], a),
            "scipy_highs": scipy_frontier(a, targets),
        },
        (2,),
        a,
        targets,
    )
    receipt = Path("benchmarks/results.json")
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    Path("target/results.json").write_text(output)
    doc = Path("README.md")
    saved = result if args.record else json.loads(receipt.read_text())
    assert saved["csv_sha256"] == digest and tuple(saved["shape"]) == (n, m)
    for method, values in saved["empirical"].items():
        for key, value in values.items():
            if key in ("mean", "risk", "cvar:0.95", "cdar:0.95", "mad", "scipy_lp"):
                assert abs(value - result["empirical"][method][key]) <= TOL
    for group, batch in [("rolling", saved["rolling_batch"]), ("frontier", 1)]:
        for entry in saved[group].values():
            assert len(entry["samples_ns"]) == saved["runs"]
            assert (
                statistics.median(entry["samples_ns"]) / 1e6 / batch
                == entry["median_ms"]
            )
            assert entry["max_abs_vs_rust"] <= TOL
            assert (
                abs(entry["sum"] - saved[group]["rust"]["sum"])
                == entry["sum_abs_vs_rust"]
                <= TOL
            )
            assert (
                entry["rust_speedup"]
                == entry["median_ms"] / saved[group]["rust"]["median_ms"]
            )
    start, end = "<!-- measured -->", "<!-- /measured -->"
    before, rest = doc.read_text().split(start)
    old, after = rest.split(end)
    table = "\n" + tables(saved) + "\n"
    if args.record:
        receipt.write_text(output)
        doc.write_text(before + start + table + end + after)
    else:
        assert old == table, "README and saved results disagree"
    print(tables(result))


if __name__ == "__main__":
    main()
