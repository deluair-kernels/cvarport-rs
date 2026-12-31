import os
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.linalg.blas import dgemv


def verify_solutions(a):
    n, m = a.shape
    path = Path("target/returns.csv")
    np.savetxt(path, a, delimiter=",", fmt="%.17g")
    targets = [a.mean(0).mean(), np.quantile(a.mean(0), 0.8)]
    for method in ["cvar:0.83", "cdar:0.83", "mad"]:
        # Full epigraph LP. For drawdown enumerate every possible preceding peak.
        c = np.zeros(m + 1 + n)
        c[m] = int(method != "mad")
        c[m + 1:] = 1 / (n if method == "mad" else n * (1 - 0.83))
        rows = []
        cumulative = np.vstack([np.zeros(m), a.cumsum(0)])
        for i in range(n):
            if method == "mad":
                d = a[i] - a.mean(0)
                slopes = [d, -d]
            elif method.startswith("cdar"):
                slopes = cumulative[:i + 2] - cumulative[i + 1]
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
            res = linprog(c, [*rows, ret], [0] * len(rows) + [-target],
                          [budget], [1], [(0, 1)] * m + [(None, None)] + [(0, None)] * n,
                          options={"primal_feasibility_tolerance": 1e-9,
                                   "dual_feasibility_tolerance": 1e-9})
            assert res.success, res.message
            p = json.loads(line)
            w = np.array(p["weights"])
            assert w.min() >= -1e-8 and abs(w.sum() - 1) < 1e-8
            r = a @ w
            assert r.mean() >= target - 1e-8
            assert abs(r.mean() - p["net_return"]) < 1e-8
            if method == "mad":
                value = np.abs(r - r.mean()).mean()
            else:
                loss = -r
                if method.startswith("cdar"):
                    s = r.cumsum()
                    loss = np.maximum.accumulate(np.r_[0, s])[1:] - s
                q = np.sort(loss)[::-1][int(n * 0.17)]
                value = q + np.maximum(loss - q, 0).sum() / (n * 0.17)
            assert abs(value - res.fun) < 3e-8 and abs(value - p["risk"]) < 1e-8


def native(binary, a, threads=1):
    output = subprocess.check_output([binary], input=a.tobytes(), env=dict(os.environ, RAYON_NUM_THREADS=str(threads))).decode()
    for line in output.splitlines():
        ns, v, g = line.split(" ", 2)
        yield int(ns), float(v), json.loads(g)


def numpy_kernel(a, blas=False):
    w = np.full(512, 1 / 512)
    for i in range(11):
        start = time.perf_counter_ns()
        loss = dgemv(-1., a.T, w, trans=1) if blas else -(a @ w)
        q = np.partition(loss, -512)[-512]
        active = loss >= q
        ties = loss[active] == q
        p = np.where(ties, (512 - (~ties).sum()) / ties.sum(), 1.) / 512
        v = loss[active] @ p
        g = dgemv(-1., a[active].T, p) if blas else -(p @ a[active])
        elapsed = time.perf_counter_ns() - start
        if i >= 2:
            yield elapsed, v, g


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


# Reproducible binary fractions for arithmetic verification, no market estimates.
a = np.random.Generator(np.random.PCG64(2000)).integers(
    -32768, 32768, (16384, 512), dtype=np.int32).astype(np.float64) / 2**20
verify_solutions(a[:31, :6])
out = dict(host=platform.platform(), cpu=platform.processor(),
           rust=version("rustc", "-V"), clang=version("clang", "--version"),
           python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           shape=list(a.shape), alpha=0.96875, warmups=2, runs=9, rust_threads=8, blas_thread_limit=1,
           input_sha256=hashlib.sha256(a.tobytes()).hexdigest(), timings={})
if platform.system() == "Darwin":
    out["cpu"] = version("sysctl", "-n", "machdep.cpu.brand_string")
expected = None
for name, runs in [("numpy", numpy_kernel(a)), ("scipy", numpy_kernel(a, True)), ("clang", native("target/reference", a)),
                   ("rust_1", native("target/release/kernel", a)),
                   ("rust", native("target/release/kernel", a, 8))]:
    samples = []
    for ns, v, g in runs:
        assert len(g) == 512 and ns > 0 and np.isfinite(v)
        checksum = hashlib.sha256(np.asarray([v, *g], dtype="<f8").tobytes()).hexdigest()
        if expected is None:
            expected = checksum
        assert checksum == expected, (name, checksum, expected)
        samples.append(ns)
    assert len(samples) == 9
    out["timings"][name] = dict(samples_ns=samples, median_ns=statistics.median(samples),
                                cvar=v, sha256=checksum)
for entry in out["timings"].values():
    entry["rust_speedup"] = entry["median_ns"] / out["timings"]["rust"]["median_ns"]
print(json.dumps(out, indent=2))
