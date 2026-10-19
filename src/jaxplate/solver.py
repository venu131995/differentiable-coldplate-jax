"""The cold-plate model of `reference.py` (Darcy flow + upwind advection-diffusion, finite volumes),
re-written as batched tensor operations in JAX.

Structure exploited: on an nx-by-ny grid with the 5-point stencil, ordering unknowns column by column
makes both matrices block tri-diagonal with nx dense ny-by-ny diagonal blocks and DIAGONAL off-diagonal
blocks (the x-face couplings). A block-Thomas elimination is then a lax.scan over columns of small dense
solves: no sparse data structures, no pivoting (both matrices are M-matrices), and it vmaps over a batch of
designs into batched GEMM/LU calls, which is what accelerators are good at.

Two linear-solve paths:
  * `direct`   : block-Thomas in the working precision; jax.grad differentiates straight through the scan.
  * `refined`  : block-Thomas in float32 + iterative refinement with float64 residuals (matrix-free stencil
                 in float64), wrapped in lax.custom_linear_solve so the adjoint is an equally refined
                 transposed solve. The refinement loop stops on a float64 relative-residual target and
                 reports what it reached, so every solution carries its own error certificate.

Conventions (identical to reference.py): cell id = j*nx + i, inlet = column 0 at p_in and T = 0
(advective inflow only), outlet = column nx-1 at p = 0 with an outflow condition, no-flux top/bottom walls.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Params:
    nx: int = 120
    ny: int = 60
    kappa_min: float = 1e-4
    q_kappa: float = 8.0
    k_solid: float = 1.0
    k_fluid: float = 0.01
    q_k: float = 8.0
    C: float = 300.0
    p_in: float = 1.0
    q_total: float = 1.0
    hotspot: tuple = (0.55, 0.35, 0.15, 0.30, 4.0)
    pnorm: float = 8.0

    def heat_source(self):
        x = (jnp.arange(self.nx) + 0.5) / self.nx
        y = (jnp.arange(self.ny) + 0.5) / self.ny
        X, Y = jnp.meshgrid(x, y)
        cx, cy, hx, hy, mult = self.hotspot
        q = jnp.where((jnp.abs(X - cx) <= hx) & (jnp.abs(Y - cy) <= hy), mult, 1.0)
        return q / q.sum() * self.q_total            # (ny, nx)


def ramp(r, q):
    return r / (1 + q * (1 - r))


def harmonic(a, b):
    return 2 * a * b / (a + b)


# --------------------------------------------------------------------------------------------- operators
@dataclass
class Stencil:
    """A 5-point operator as face coefficients. For a face between cells a (left/lower) and b:
    row a gets aa*x_a + ab*x_b, row b gets ba*x_a + bb*x_b. `d` is an extra diagonal (boundaries)."""
    xaa: jnp.ndarray; xab: jnp.ndarray; xba: jnp.ndarray; xbb: jnp.ndarray   # (ny, nx-1)
    yaa: jnp.ndarray; yab: jnp.ndarray; yba: jnp.ndarray; ybb: jnp.ndarray   # (ny-1, nx)
    d: jnp.ndarray                                                           # (ny, nx)

    def diag(self):
        D = self.d
        D = D.at[:, :-1].add(self.xaa).at[:, 1:].add(self.xbb)
        D = D.at[:-1, :].add(self.yaa).at[1:, :].add(self.ybb)
        return D

    def apply(self, x):
        """Matrix-free y = A x for x of shape (ny, nx)."""
        y = self.diag() * x
        y = y.at[:, :-1].add(self.xab * x[:, 1:]).at[:, 1:].add(self.xba * x[:, :-1])
        y = y.at[:-1, :].add(self.yab * x[1:, :]).at[1:, :].add(self.yba * x[:-1, :])
        return y

    def transpose(self):
        return Stencil(self.xaa, self.xba, self.xab, self.xbb, self.yaa, self.yba, self.yab, self.ybb, self.d)

    def astype(self, dt):
        return Stencil(*[getattr(self, f).astype(dt) for f in
                         ("xaa", "xab", "xba", "xbb", "yaa", "yab", "yba", "ybb", "d")])


def face_stencil(gx, gy, Fx=None, Fy=None, C=0.0, d=None):
    """Conduction (or Darcy) with face conductances gx, gy plus first-order upwind advection C*F."""
    if Fx is None:
        z = jnp.zeros_like
        Fx, Fy = z(gx), z(gy)
    pX, mX = jnp.maximum(Fx, 0), jnp.minimum(Fx, 0)
    pY, mY = jnp.maximum(Fy, 0), jnp.minimum(Fy, 0)
    return Stencil(gx + C * pX, -gx + C * mX, -gx - C * pX, gx - C * mX,
                   gy + C * pY, -gy + C * mY, -gy - C * pY, gy - C * mY, d)


# --------------------------------------------------------------------------------------------- block Thomas
def block_thomas(A: Stencil, b):
    """Solve A x = b, x and b of shape (ny, nx). Blocks are columns (size ny)."""
    ny, nx = b.shape
    D = A.diag()
    # dense diagonal blocks: diag + y-couplings inside each column
    eye = jnp.eye(ny, dtype=b.dtype)
    up = jnp.eye(ny, k=1, dtype=b.dtype); lo = jnp.eye(ny, k=-1, dtype=b.dtype)
    yab = jnp.concatenate([A.yab, jnp.zeros((1, nx), b.dtype)], 0)   # entry (j, j+1)
    yba = jnp.concatenate([jnp.zeros((1, nx), b.dtype), A.yba], 0)   # entry (j, j-1)
    blocks = (D.T[:, :, None] * eye + (yab.T[:, :, None] * up) + (yba.T[:, :, None] * lo))   # (nx, ny, ny)
    lower = jnp.concatenate([jnp.zeros((1, ny), b.dtype), A.xba.T], 0)   # coupling of column i to i-1
    upper = jnp.concatenate([A.xab.T, jnp.zeros((1, ny), b.dtype)], 0)   # coupling of column i to i+1
    bt = b.T

    def fwd(carry, xs):
        W_prev, z_prev = carry
        Bi, li, ui, bi = xs
        S = Bi - li[:, None] * W_prev                  # D_i - diag(l) S_{i-1}^{-1} diag(u_{i-1})
        rhs = jnp.concatenate([jnp.diag(ui), (bi - li * z_prev)[:, None]], 1)
        sol = jnp.linalg.solve(S, rhs)
        W, z = sol[:, :-1], sol[:, -1]
        return (W, z), (W, z)

    init = (jnp.zeros((ny, ny), b.dtype), jnp.zeros(ny, b.dtype))
    _, (W, z) = lax.scan(fwd, init, (blocks, lower, upper, bt))

    def bwd(x_next, xs):
        Wi, zi = xs
        x = zi - Wi @ x_next
        return x, x

    _, x = lax.scan(bwd, jnp.zeros(ny, b.dtype), (W, z), reverse=True)
    return x.T


def refined_solve(A64: Stencil, b64, tol=1e-12, max_iter=8):
    """float32 block-Thomas + float64-residual iterative refinement. Returns (x, rel_residual, iterations)."""
    A32 = A64.astype(jnp.float32)
    nb = jnp.linalg.norm(b64)
    x = block_thomas(A32, b64.astype(jnp.float32)).astype(jnp.float64)

    def cond(s):
        x, r, it = s
        return (r > tol) & (it < max_iter)

    def body(s):
        x, _, it = s
        res = b64 - A64.apply(x)
        dx = block_thomas(A32, (res / jnp.linalg.norm(res)).astype(jnp.float32)).astype(jnp.float64)
        x = x + dx * jnp.linalg.norm(res)
        return x, jnp.linalg.norm(b64 - A64.apply(x)) / nb, it + 1

    r0 = jnp.linalg.norm(b64 - A64.apply(x)) / nb
    x, r, it = lax.while_loop(cond, body, (x, r0, 0))
    return x, r, it


def linear_solve(A: Stencil, b, mode: str):
    if mode == "direct":
        return block_thomas(A, b)
    if mode == "refined":
        mv = lambda v: A.apply(v)
        return lax.custom_linear_solve(mv, b, solve=lambda _, r: refined_solve(A, r)[0],
                                       transpose_solve=lambda _, r: refined_solve(A.transpose(), r)[0])
    raise ValueError(mode)


# --------------------------------------------------------------------------------------------- physics
def fields(rho, P: Params):
    kap = P.kappa_min + (1 - P.kappa_min) * ramp(rho, P.q_kappa)
    k = P.k_fluid + (P.k_solid - P.k_fluid) * ramp(1 - rho, P.q_k)
    return kap, k


def pressure_operator(kap, P: Params):
    tx = harmonic(kap[:, :-1], kap[:, 1:]); ty = harmonic(kap[:-1, :], kap[1:, :])
    d = jnp.zeros_like(kap).at[:, 0].add(2 * kap[:, 0]).at[:, -1].add(2 * kap[:, -1])
    b = jnp.zeros_like(kap).at[:, 0].set(2 * kap[:, 0] * P.p_in)
    return face_stencil(tx, ty, d=d), b, tx, ty


def solve_state(rho, P: Params, mode: str = "direct"):
    """rho of shape (ny, nx) -> dict with p, T and face fluxes."""
    kap, k = fields(rho, P)
    Ap, bp, tx, ty = pressure_operator(kap, P)
    p = linear_solve(Ap, bp, mode)
    Fx = tx * (p[:, :-1] - p[:, 1:]); Fy = ty * (p[:-1, :] - p[1:, :])
    F_in = 2 * kap[:, 0] * (P.p_in - p[:, 0]); F_out = 2 * kap[:, -1] * p[:, -1]
    gx = harmonic(k[:, :-1], k[:, 1:]); gy = harmonic(k[:-1, :], k[1:, :])
    d = (jnp.zeros_like(k).at[:, 0].add(P.C * jnp.maximum(-F_in, 0))
         .at[:, -1].add(P.C * jnp.maximum(F_out, 0)))
    AT = face_stencil(gx, gy, Fx, Fy, P.C, d)
    T = linear_solve(AT, P.heat_source().astype(rho.dtype), mode)
    return dict(p=p, T=T, Fx=Fx, Fy=Fy, F_in=F_in, F_out=F_out, kap=kap, k=k, Ap=Ap, AT=AT)


def objective(rho, P: Params, mode: str = "direct"):
    """p-norm surrogate of the peak temperature, as in reference.objective."""
    T = solve_state(rho, P, mode)["T"]
    Tp = jnp.maximum(T, 0.0)
    return jnp.mean(Tp ** P.pnorm) ** (1.0 / P.pnorm)


def balances(s, P: Params):
    """Global and per-cell mass and energy balances, and the Darcy power balance (momentum)."""
    Fx, Fy = s["Fx"], s["Fy"]
    net = jnp.zeros_like(s["p"]).at[:, :-1].add(Fx).at[:, 1:].add(-Fx).at[:-1, :].add(Fy).at[1:, :].add(-Fy)
    net = net.at[:, 0].add(-s["F_in"]).at[:, -1].add(s["F_out"])
    q = s["F_in"].sum()
    tx = harmonic(s["kap"][:, :-1], s["kap"][:, 1:]); ty = harmonic(s["kap"][:-1, :], s["kap"][1:, :])
    diss = (Fx ** 2 / tx).sum() + (Fy ** 2 / ty).sum() + (s["F_in"] ** 2 / (2 * s["kap"][:, 0])).sum() \
        + (s["F_out"] ** 2 / (2 * s["kap"][:, -1])).sum()
    heat_res = s["AT"].apply(s["T"]) - P.heat_source()
    q_out = P.C * (jnp.maximum(s["F_out"], 0) * s["T"][:, -1]).sum() + P.C * (jnp.maximum(-s["F_in"], 0) * s["T"][:, 0]).sum()
    n = s["T"].size
    return dict(mass_global_rel=(q - s["F_out"].sum()) / q, mass_cell_max_rel=jnp.abs(net).max() / q,
                momentum_power_closure_rel=(diss - P.p_in * q) / (P.p_in * q),
                energy_global_rel=(P.q_total - q_out) / P.q_total,
                energy_cell_max_rel=jnp.abs(heat_res).max() / (P.q_total / n))
