"""Throughput of batched value-and-gradient evaluations (flow solve + heat solve + adjoints) per device.

    python scripts/benchmark.py [tag]     -> results/benchmark_<tag>.json

Each timing is the median of 5 runs after one warm-up (compile) call; every batch holds different
random designs. The SciPy reference (sparse LU + hand adjoint, one design at a time) is timed on the
same machine as a baseline when the tag is a CPU run.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxplate import solver as S  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else jax.devices()[0].platform
batches = [int(b) for b in (sys.argv[2].split(",") if len(sys.argv) > 2 else "1,4,16,64,256".split(","))]
P = S.Params()
rng = np.random.default_rng(1)
out = dict(device=str(jax.devices()[0]), jax=jax.__version__, grid=[P.nx, P.ny], rows=[])


def timed(f, x, reps=5):
    jax.block_until_ready(f(x))
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(f(x)); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


for mode, dtype in [("direct", jnp.float64), ("direct", jnp.float32), ("refined", jnp.float64)]:
    f = jax.jit(jax.vmap(jax.value_and_grad(lambda r: S.objective(r, P, mode))))
    for B in batches:
        x = jnp.asarray(np.clip(0.4 + 0.3 * rng.standard_normal((B, P.ny, P.nx)), 0, 1), dtype)
        try:
            t = timed(f, x)
        except Exception as e:                      # out of memory on large batches
            out["rows"].append(dict(mode=mode, dtype=str(jnp.dtype(dtype)), batch=B, error=str(e)[:200]))
            print(mode, dtype, B, "failed", str(e)[:120], flush=True)
            break
        out["rows"].append(dict(mode=mode, dtype=str(jnp.dtype(dtype)), batch=B, seconds=t,
                                designs_per_s=B / t, ms_per_design=1e3 * t / B))
        print(out["rows"][-1], flush=True)

if jax.devices()[0].platform == "cpu":
    from jaxplate import reference as R
    RP = R.Params(); g = R.Grid(RP.nx, RP.ny)
    ts = []
    for _ in range(5):
        rho = np.clip(0.4 + 0.3 * rng.standard_normal(g.n), 0, 1)
        t = time.perf_counter(); s = R.solve(rho, g, RP); R.gradient(s, g, RP); ts.append(time.perf_counter() - t)
    out["scipy_reference_ms_per_design"] = 1e3 * float(np.median(ts))
    print("scipy", out["scipy_reference_ms_per_design"], flush=True)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"benchmark_{tag}.json").write_text(json.dumps(out, indent=1))
