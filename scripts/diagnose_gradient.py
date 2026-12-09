"""Find the design in the optimisation trajectory where jax.grad and the hand adjoint disagree most, and
arbitrate with central finite differences at the cells where they differ.

    python scripts/diagnose_gradient.py [iters]    -> results/gradient_diagnosis.json
    python scripts/diagnose_gradient.py --straight -> adds the 8-straight-channel check (key "straight_8_channels")
"""
import json
import sys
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

P, RP = S.Params(), R.Params()
worst = dict(diff=0.0)
orig = RT.gradient
count = [0]
CACHE = {}
PER_CALL = []


def both(s, g_, P_):
    J, dJ = orig(s, g_, P_)
    if P_.q_kappa not in CACHE:
        Pj = replace(P, q_kappa=P_.q_kappa)
        CACHE[P_.q_kappa] = jax.jit(jax.value_and_grad(lambda r: S.objective(r, Pj)))
    Jj, dJj = CACHE[P_.q_kappa](jnp.asarray(s.rho.reshape(P_.ny, P_.nx)))
    dJj = np.asarray(dJj).ravel()
    d = float(np.abs(dJj - dJ).max() / np.abs(dJ).max())
    PER_CALL.append(dict(call=count[0], rel_diff=d, zero_flux_faces=int(np.sum(s.F == 0.0)),
                         min_abs_flux=float(np.abs(s.F).min())))
    if d > worst["diff"]:
        worst.update(diff=d, call=count[0], rho=s.rho.copy(), q_kappa=P_.q_kappa, dJ=dJ, dJj=dJj, F=s.F.copy(),
                     T=s.T.copy())
    count[0] += 1
    return J, dJ




def straight_channel_check():
    """Same comparison on the 8-straight-channel reference design (no optimisation run)."""
    g = R.Grid(RP.nx, RP.ny)
    rho = RT.straight_channels(RP, 8, 0.35)
    s = R.solve(rho, g, RP)
    _, dJ = R.gradient(s, g, RP)
    _, dJj = jax.jit(jax.value_and_grad(lambda r: S.objective(r, P)))(jnp.asarray(rho.reshape(RP.ny, RP.nx)))
    dJj = np.asarray(dJj).ravel()
    vertical = (g.b - g.a) != 1          # faces between rows, i.e. across the channel direction
    cells = np.argsort(-np.abs(dJj - dJ))[:4]

    def J_of(r):
        return R.objective(R.solve(r, g, RP), RP)[0]

    rows = []
    for c in cells:
        for h in (1e-5, 1e-6, 1e-7):
            e = np.zeros(g.n); e[c] = h
            rows.append(dict(cell=int(c), h=h, fd=(J_of(rho + e) - J_of(rho - e)) / (2 * h), hand=float(dJ[c]),
                             jax=float(dJj[c]), rho=float(rho[c])))
    return dict(rel_diff=float(np.abs(dJj - dJ).max() / np.abs(dJ).max()),
                interior_faces_with_exactly_zero_flux=int(np.sum(s.F == 0.0)),
                transverse_faces_with_exactly_zero_flux=int(np.sum((s.F == 0.0) & vertical)),
                fd_checks=rows)


if "--straight" in sys.argv:
    path = ROOT / "results" / "gradient_diagnosis.json"
    out = json.loads(path.read_text())
    out["straight_8_channels"] = straight_channel_check()
    print(json.dumps(out["straight_8_channels"], indent=1))
    path.write_text(json.dumps(out, indent=1))
    sys.exit(0)

RT.gradient = both
RT.optimise(RP, 0.35, iters=int(sys.argv[1]) if len(sys.argv) > 1 else 120)
RT.gradient = orig
w = worst
g = R.Grid(RP.nx, RP.ny)
cells = np.argsort(-np.abs(w["dJj"] - w["dJ"]))[:6]
Pq = replace(RP, q_kappa=w["q_kappa"])


def J_of(rho):
    return R.objective(R.solve(rho, g, Pq), Pq)[0]


rows = []
for c in cells:
    for h in (1e-5, 1e-6, 1e-7):
        e = np.zeros(g.n); e[c] = h
        fd = (J_of(w["rho"] + e) - J_of(w["rho"] - e)) / (2 * h)
        rows.append(dict(cell=int(c), h=h, fd=fd, hand=float(w["dJ"][c]), jax=float(w["dJj"][c]),
                         rho=float(w["rho"][c]), T=float(w["T"][c])))
# faces with (near-)zero flux touching those cells: upwind switching is a kink of the discrete model
near0 = int(np.sum(np.abs(w["F"]) < 1e-14))
smooth = [c for c in PER_CALL if c["zero_flux_faces"] == 0]
out = dict(max_rel_diff=w["diff"], at_call=w["call"], q_kappa=w["q_kappa"], fd_checks=rows,
           calls=len(PER_CALL), calls_with_zero_flux_faces=len(PER_CALL) - len(smooth),
           max_rel_diff_where_no_face_has_zero_flux=max((c["rel_diff"] for c in smooth), default=None),
           median_rel_diff_where_no_face_has_zero_flux=float(np.median([c["rel_diff"] for c in smooth])) if smooth else None,
           per_call=PER_CALL,
           faces_with_exactly_zero_flux=near0, min_T=float(w["T"].min()))
print(json.dumps(out, indent=1))
(ROOT / "results" / "gradient_diagnosis.json").write_text(json.dumps(out, indent=1))
