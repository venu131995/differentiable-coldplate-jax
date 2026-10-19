import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxplate import reference as R  # noqa: E402
from jaxplate import solver as S  # noqa: E402

P = S.Params(nx=24, ny=12)
RP = R.Params(nx=24, ny=12)
G = R.Grid(24, 12)
RNG = np.random.default_rng(3)
RHO = np.clip(0.45 + 0.3 * RNG.standard_normal((12, 24)), 0, 1)


def test_stencil_apply_matches_reference_matrix():
    kap, _ = S.fields(jnp.asarray(RHO), P)
    Ap, bp, _, _ = S.pressure_operator(kap, P)
    A_ref, b_ref, _ = R._assemble_pressure(G, np.asarray(kap).ravel(), RP)
    x = RNG.standard_normal((12, 24))
    assert np.allclose(np.asarray(Ap.apply(jnp.asarray(x))).ravel(), A_ref @ x.ravel(), rtol=0, atol=1e-13)
    assert np.allclose(np.asarray(bp).ravel(), b_ref)


def test_transpose_stencil_is_matrix_transpose():
    st = S.solve_state(jnp.asarray(RHO), P)
    A = st["AT"]
    x, y = RNG.standard_normal((2, 12, 24))
    lhs = float(jnp.sum(jnp.asarray(y) * A.apply(jnp.asarray(x))))
    rhs = float(jnp.sum(jnp.asarray(x) * A.transpose().apply(jnp.asarray(y))))
    assert abs(lhs - rhs) < 1e-12 * abs(lhs)


def test_block_thomas_solves_nonsymmetric_system():
    st = S.solve_state(jnp.asarray(RHO), P)
    b = jnp.asarray(RNG.standard_normal((12, 24)))
    x = S.block_thomas(st["AT"], b)
    assert float(jnp.abs(st["AT"].apply(x) - b).max()) < 1e-11


def test_matches_scipy_reference_and_hand_adjoint():
    sr = R.solve(RHO.ravel(), G, RP)
    Jr, dJr = R.gradient(sr, G, RP)
    J, dJ = jax.value_and_grad(lambda r: S.objective(r, P))(jnp.asarray(RHO))
    st = S.solve_state(jnp.asarray(RHO), P)
    assert np.abs(np.asarray(st["T"]).ravel() - sr.T).max() < 1e-12 * np.abs(sr.T).max()
    assert abs(float(J) - Jr) < 1e-12 * Jr
    assert np.abs(np.asarray(dJ).ravel() - dJr).max() < 1e-9 * np.abs(dJr).max()


def test_refined_path_matches_direct_value_and_gradient():
    f = lambda m: jax.value_and_grad(lambda r: S.objective(r, P, m))(jnp.asarray(RHO))
    J1, g1 = f("direct"); J2, g2 = f("refined")
    # refinement stops at a 1e-12 relative residual, so agreement is ~1e-11, not round-off
    assert abs(float(J1 - J2)) < 1e-10 * float(J1)
    assert float(jnp.abs(g1 - g2).max()) < 1e-9 * float(jnp.abs(g1).max())


def test_refinement_reaches_double_precision_from_float32():
    Pc = replace(P, kappa_min=1e-8, q_kappa=256.0)
    kap, _ = S.fields(jnp.asarray(RHO), Pc)
    Ap, bp, _, _ = S.pressure_operator(kap, Pc)
    x, r, it = S.refined_solve(Ap, bp)
    assert float(r) < 1e-12 and int(it) <= 4


def test_conservation_machine_precision():
    st = S.solve_state(jnp.asarray(RHO), P)
    b = S.balances(st, P)
    for k, v in b.items():
        assert abs(float(v)) < 1e-10, k


def test_vmap_batch_equals_loop():
    batch = jnp.asarray(np.clip(0.4 + 0.3 * RNG.standard_normal((3, 12, 24)), 0, 1))
    Jb = jax.vmap(lambda r: S.objective(r, P))(batch)
    Jl = jnp.array([S.objective(r, P) for r in batch])
    assert float(jnp.abs(Jb - Jl).max()) < 1e-14
