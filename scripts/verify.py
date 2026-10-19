"""Correctness of the JAX port (CPU, float64): solution and gradient against the original SciPy solver and its
hand-derived discrete adjoint, finite differences, conservation, mixed-precision refinement, and a full
topology optimisation run driven by jax.grad instead of the hand adjoint.

    python scripts/verify.py        -> results/verify.json, figures/
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxplate import reference as R  # noqa: E402
from jaxplate import reference_topopt as RT  # noqa: E402
from jaxplate import solver as S  # noqa: E402

OUT = {}
t0 = time.time()
P, RP = S.Params(), R.Params()
g = R.Grid(RP.nx, RP.ny)
rng = np.random.default_rng(0)
designs = {
    "random_grey": np.clip(0.4 + 0.3 * rng.standard_normal(g.n), 0, 1),
    "straight_8_channels": RT.straight_channels(RP, 8, 0.35),
    "optimised_blueprint": np.load(ROOT / "data" / "optimised_design_blueprint.npy"),
}
vg = jax.jit(jax.value_and_grad(lambda r: S.objective(r, P)))
vg_ref = jax.jit(jax.value_and_grad(lambda r: S.objective(r, P, "refined")))

# ------------------------------------------------------------------ 1. solution, gradient, balances
rows = {}
for name, rho in designs.items():
    sr = R.solve(rho, g, RP); Jr, dJr = R.gradient(sr, g, RP)
    rj = jnp.asarray(rho.reshape(RP.ny, RP.nx))
    st = S.solve_state(rj, P)
    J, dJ = vg(rj); dJ = np.asarray(dJ).ravel()
    J2, dJ2 = vg_ref(rj); dJ2 = np.asarray(dJ2).ravel()
    # central finite differences on 6 cells, in the fluid, solid and hotspot regions
    cells = rng.choice(g.n, 6, replace=False)
    f = jax.jit(lambda r: S.objective(r, P))
    fd = []
    for c in cells:
        h = 1e-6
        e = np.zeros(g.n); e[c] = h
        fp = float(f(jnp.asarray((rho + e).reshape(RP.ny, RP.nx))))
        fm = float(f(jnp.asarray((rho - e).reshape(RP.ny, RP.nx))))
        fd.append(abs((fp - fm) / (2 * h) - dJ[c]) / max(abs(dJ[c]), 1e-12))
    bal = {k: float(v) for k, v in S.balances(st, P).items()}
    rows[name] = dict(
        p_max_rel_diff=float(np.abs(np.asarray(st["p"]).ravel() - sr.p).max() / np.abs(sr.p).max()),
        T_max_rel_diff=float(np.abs(np.asarray(st["T"]).ravel() - sr.T).max() / np.abs(sr.T).max()),
        J_jax=float(J), J_ref=float(Jr),
        grad_vs_hand_adjoint_max_rel=float(np.abs(dJ - dJr).max() / np.abs(dJr).max()),
        grad_refined_vs_hand_adjoint_max_rel=float(np.abs(dJ2 - dJr).max() / np.abs(dJr).max()),
        grad_vs_central_fd_max_rel=float(max(fd)),
        balances=bal, T_max=float(sr.T.max()))
    print(name, {k: (f"{v:.2e}" if isinstance(v, float) else "") for k, v in rows[name].items()}, flush=True)
OUT["consistency"] = rows

# ------------------------------------------------------------------ 2. mixed precision vs conditioning
mp = []
for dname in ("optimised_blueprint", "random_grey"):
  for kmin in (1e-4, 1e-6, 1e-8):
    for qk in (8.0, 256.0):
        if dname == "optimised_blueprint" and qk != 8.0:
            continue                   # a 0/1 design is unaffected by the RAMP penalty
        Pi = replace(P, kappa_min=kmin, q_kappa=qk)
        rho = jnp.asarray(designs[dname].reshape(RP.ny, RP.nx))
        kap, k = S.fields(rho, Pi)
        Ap, bp, _, _ = S.pressure_operator(kap, Pi)
        x64 = S.block_thomas(Ap, bp)
        x32 = S.block_thomas(Ap.astype(jnp.float32), bp.astype(jnp.float32)).astype(jnp.float64)
        xr, res, it = S.refined_solve(Ap, bp, max_iter=20)
        err = lambda x: float(jnp.abs(x - x64).max() / jnp.abs(x64).max())
        mp.append(dict(design=dname, kappa_min=kmin, q_kappa=qk, fp32_rel_err=err(x32), refined_rel_err=err(xr),
                       refined_rel_residual=float(res), refine_iterations=int(it),
                       fp32_rel_residual=float(jnp.linalg.norm(bp - Ap.apply(x32)) / jnp.linalg.norm(bp))))
        print(mp[-1], flush=True)
OUT["mixed_precision_pressure"] = mp

# ------------------------------------------------------------------ 3. topology optimisation: jax.grad vs hand adjoint
_cache = {}


def jax_gradient(s, g_, P_):
    """Drop-in replacement for reference.gradient (one jitted function per RAMP penalty stage)."""
    if P_.q_kappa not in _cache:
        Pj = replace(P, q_kappa=P_.q_kappa)
        _cache[P_.q_kappa] = jax.jit(jax.value_and_grad(lambda r: S.objective(r, Pj)))
    J, dJ = _cache[P_.q_kappa](jnp.asarray(s.rho.reshape(P_.ny, P_.nx)))
    return float(J), np.asarray(dJ).ravel()


ITERS = 120
# (a) one optimisation driven by the hand adjoint; at EVERY gradient call jax.grad is evaluated on the same
#     design, so the two gradients are compared along the whole trajectory (3 robust designs x 120 iterations)
diffs, orig = [], RT.gradient


def both(s, g_, P_):
    J, dJ = orig(s, g_, P_)
    Jj, dJj = jax_gradient(s, g_, P_)
    diffs.append((abs(Jj - J) / J, float(np.abs(dJj - dJ).max() / np.abs(dJ).max())))
    return J, dJ


RT.gradient = both
t1 = time.time(); res_hand = RT.optimise(RP, 0.35, iters=ITERS); t_both = time.time() - t1
# (b) an independent run driven only by jax.grad
RT.gradient = jax_gradient
t1 = time.time(); res_jax = RT.optimise(RP, 0.35, iters=ITERS); t_jax = time.time() - t1
RT.gradient = orig
Jh = np.array([h["J_ks"] for h in res_hand.history]); Jj = np.array([h["J_ks"] for h in res_jax.history])
d = np.array(diffs)
first_split = int(np.argmax(np.abs(Jh - Jj) / Jh > 1e-6)) if np.any(np.abs(Jh - Jj) / Jh > 1e-6) else ITERS
eval_h = RT.evaluate(RT.blueprint(res_hand, RP), RP); eval_j = RT.evaluate(RT.blueprint(res_jax, RP), RP)
OUT["topopt_equivalence"] = dict(
    iterations=ITERS, gradient_calls_compared=len(d),
    J_max_rel_diff_along_trajectory=float(d[:, 0].max()), grad_max_rel_diff_along_trajectory=float(d[:, 1].max()),
    independent_runs_identical_until_iteration=first_split,
    final_J_ks_hand=float(Jh[-1]), final_J_ks_jax=float(Jj[-1]),
    blueprint_T_max_hand=eval_h["T_max"], blueprint_T_max_jax=eval_j["T_max"],
    blueprint_fluid_fraction_hand=eval_h["fluid_fraction"], blueprint_fluid_fraction_jax=eval_j["fluid_fraction"],
    wall_s_jax_only_run_cpu=t_jax)
print(OUT["topopt_equivalence"], flush=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.edgecolor": "k"})
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.plot(Jh, "k-", lw=2, label="run driven by hand-derived adjoint")
ax.plot(Jj, "r--", lw=1.2, label="run driven by jax.grad")
ax.axvline(first_split, color="0.5", ls=":", lw=1)
ax.set_xlabel("MMA iteration"); ax.set_ylabel("objective (KS of p-norm T)"); ax.set_yscale("log"); ax.legend()
fig.tight_layout(); fig.savefig(ROOT / "figures" / "topopt_equivalence.png", dpi=180); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 2.6))
rho = designs["optimised_blueprint"].reshape(RP.ny, RP.nx)
st = S.solve_state(jnp.asarray(rho), P)
axs[0].imshow(rho, origin="lower", cmap="Blues"); axs[0].set_title("optimised design (blue = coolant)")
im = axs[1].imshow(np.asarray(st["T"]), origin="lower", cmap="jet"); axs[1].set_title("temperature (JAX solver)")
fig.colorbar(im, ax=axs[1]); [a.set_xticks([]) or a.set_yticks([]) for a in axs]
fig.tight_layout(); fig.savefig(ROOT / "figures" / "design_and_temperature.png", dpi=180); plt.close(fig)

OUT["runtime_s"] = time.time() - t0
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "verify.json").write_text(json.dumps(OUT, indent=1))
print("done", OUT["runtime_s"])
