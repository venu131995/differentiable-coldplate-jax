# Re-platforming a Flow-Heat Solver onto the AI Stack: Differentiable, Batched and Mixed-Precision in JAX

Can a classical finite-volume solver with a hand-derived adjoint be moved onto accelerator-friendly tensor
operations with automatic differentiation, without losing a digit of correctness, and what does it buy?

The physics is the 2.5-D cold-plate model of my
[coldplate-topology-optimisation](https://github.com/venu131995/coldplate-topology-optimisation) project:
Darcy flow plus advection-diffusion of heat, two-point flux finite volumes with first-order upwinding, a RAMP
material interpolation, and a p-norm surrogate of the peak temperature, on a 120 x 60 grid. The original
SciPy solver (sparse LU) and its hand-derived discrete adjoint are kept in `src/jaxplate/reference*.py` as the
ground truth.

## In short

| Question | Answer |
|---|---|
| Does the JAX port reproduce the original? | Pressure to **1e-13**, temperature to **2.4e-13** (max relative difference), on a random grey design, 8 straight channels and an optimised design. |
| Is `jax.grad` the true gradient? | On the random and the optimised design it matches the hand-derived discrete adjoint to **1.5e-12** and 1.2e-13, and central finite differences to 5.9e-4 and 4.6e-6 (worst cell, relative to that cell's own gradient). On **straight channels** the two gradients differ, for the reason below. |
| Along a full optimisation (120 MMA iterations x 3 robust designs = 360 gradients)? | **357 of 360** agree to 1.5e-11 or better (median 5.5e-12). The other 3 differ by up to **4.6 %**, explained below. |
| Do the balances hold? | Mass (global and every cell), Darcy power balance (momentum) and energy (global and every cell) close to **2e-12 or better** (worst: 1.6e-12, per-cell energy). |
| float32 on the GPU? | Plain float32 gives 7e-6 to 5e-5 relative error. float32 solves with **float64-residual refinement** reach float64 accuracy in **2-3 steps**, also at a 1e8 permeability contrast: a 1e-15 residual (1e-13 error) in 2 steps on the machine that wrote `results/verify.json`; on an Apple-silicon CPU float32 round-off is larger, the residual after 2 steps is 3e-13 to 8e-13 and the RAMP q = 256 cases need a third step. |
| Speed (value + gradient per design) | SciPy reference: 102 ms. JAX on 3 CPU cores: 57-167 ms (direct path), 133-266 ms (refined path), depending on batch size and precision. **T4 GPU, batched: 6.3 ms in float32 (16x), 14.7 ms with refinement to float64 accuracy (7x).** The T4 was shared with another job at 100 % load during the runs. |
| Memory | Differentiating straight through the solver ran out of the GPU's memory at a batch of 256; the implicit adjoint (`custom_linear_solve`) runs 256 designs, **4x** the largest batch of the other path. |
| What does not work well? | A single design is **slower on the GPU** (125-520 ms) than on a CPU: the elimination sweeps 120 columns one after another, so the GPU only pays off with batches. |

## The 4.6 % gradient gap

The three disagreeing gradients are the first three calls of the optimisation: the uniform starting design,
projected three times by the robust (eroded / blueprint / dilated) formulation. In a uniform field the pressure
does not vary across the channel, so **720-1457 interior faces carry exactly zero flux**. The 8-straight-channel
reference design has the same property, and there the gradients differ by up to 93 % of the largest entry
(`results/verify.json`). Which faces come out at exactly zero flux depends on floating-point round-off: the
straight-channel check saved in `results/gradient_diagnosis.json` (run on an Apple-silicon CPU) finds 668 such
transverse faces and a 98 % difference. First-order upwinding
picks the upstream cell's temperature, and at zero flux the choice of upstream cell switches: the discrete model
has a kink there and is not differentiable.

* The hand-derived adjoint uses `np.where(F > 0, T_a, T_b)`: the one-sided derivative from one side.
* `jax.grad` differentiates `max(F, 0)` and splits the tie 50/50.
* Central finite differences (h = 1e-5 to 1e-7, all three agree) fall **between** the two, at every one of the
  6 worst cells of the uniform design and the 4 worst cells of the straight-channel design.

So neither code is wrong; the objective is not smooth at that point. After the first iteration no face has zero
flux and the two gradients agree to round-off again. For an optimiser started from a uniform design this is
harmless (MMA only needs a descent direction), but it is the kind of objective-integrity problem that has to be
known before trusting gradients. A smooth upwind blend, or a tiny symmetry-breaking perturbation of the start,
removes it. Details: `results/gradient_diagnosis.json`, `scripts/diagnose_gradient.py`.

Because of this kink, and because MMA amplifies differences of 1e-12, an optimisation driven only by `jax.grad`
follows its own path after the first iteration. It reaches a slightly better final objective (0.0454 vs 0.0463
for the hand-adjoint run) at the same 35 % coolant fraction. Since the paths split on differences of order 1e-12,
which run ends lower depends on the machine and library build; it shows that the two gradients drive the optimiser
equally well, not that one is better.

![Optimised design and its temperature field](figures/design_and_temperature.png)

*Optimised design (35 % coolant) and its temperature field computed by the JAX solver.*

![Objective along the two optimisation runs](figures/topopt_equivalence.png)

*Objective per MMA iteration for the run driven by the hand-derived adjoint and the run driven by `jax.grad`; the
dotted line marks where the two runs separate.*

## How it works

**Structure.** With the unknowns ordered column by column, both the pressure and the heat matrices are block
tri-diagonal: 120 dense 60 x 60 diagonal blocks (the y-couplings) and *diagonal* off-diagonal blocks (the
x-face couplings). Block-Thomas elimination is then a `lax.scan` over columns of small dense solves:

    forward:  S_i = D_i - diag(l_i) S_{i-1}^{-1} diag(u_{i-1}),   store W_i = S_i^{-1} diag(u_i), z_i = S_i^{-1} (b_i - l_i z_{i-1})
    backward: x_i = z_i - W_i x_{i+1}

No sparse formats and no pivoting are needed: both matrices are M-matrices (Darcy is symmetric and diagonally
dominant; upwind advection keeps the heat matrix an M-matrix). `jax.vmap` turns a batch of designs into batched
LU and GEMM calls.

**Operators** are stored as face coefficients (a 5-point stencil), so the same object gives the block-Thomas
blocks, a matrix-free `apply` (used for float64 residuals) and the exact transpose (for the adjoint).

**Two solve paths.**
* `direct`: block-Thomas in the working precision; `jax.grad` differentiates through the scan.
* `refined`: block-Thomas in float32, then iterative refinement with residuals in float64 until the float64
  relative residual is below 1e-12, wrapped in `lax.custom_linear_solve`. The adjoint is then a refined solve with
  the transposed stencil (implicit differentiation) instead of a reverse pass through the elimination, which is why
  it needs far less memory. Every solve reports the residual it reached.

## Verification

Measured values are from `results/verify.json` (120 x 60 grid). Entries marked "test" are the tolerances
asserted by `pytest tests` on a 24 x 12 grid (the tests pass, so the error is below that bound).

| Check | Result |
|---|---|
| Stencil `apply` vs the reference sparse matrix | < 1e-13 (test) |
| Transposed stencil: y.(A x) = x.(A^T y) | < 1e-12 relative (test) |
| Block-Thomas on the non-symmetric heat matrix | residual < 1e-11 (test) |
| Solution vs SciPy (3 designs) | 1e-13 (p), 2.4e-13 (T) |
| `jax.grad` vs hand adjoint (random, optimised design) | 1.5e-12, 1.2e-13 |
| Refined-path gradient vs hand adjoint (random, optimised design) | 2.6e-13, 6.8e-13 |
| `jax.grad` vs central finite differences (6 random cells) | 5.9e-4 (random design), 4.6e-6 (optimised); straight channels: kink, see above |
| Refined path vs direct path (value, gradient) | < 1e-10, < 1e-9 relative (test) |
| Mass, momentum (power), energy balances | 1.6e-12 or better, global and per cell (worst: per-cell energy, random design) |
| `vmap` batch vs loop | < 1e-14 (test) |
| float32 + refinement, kappa_min 1e-4 to 1e-8, RAMP q 8 and 256 | 2 refinement steps, residual 1e-15 in every case (in `results/verify.json`; 2-3 steps and <= 1e-12 on an Apple-silicon CPU) |

`pytest tests` (8 tests, on a 24 x 12 grid) and `python scripts/verify.py` (full grid) reproduce these.
Results: `results/verify.json`, `results/benchmark_gpu_T4.json`, `results/benchmark_cpu_3cores.json`.

## Limitations

* The speed-ups were measured on a **shared** T4 (another job held the GPU at 100 % utilisation); they are a lower
  bound for that card, and a T4 has weak float64 throughput, which is why the refined float32 path matters.
* Block-Thomas is sequential over columns: good for batches, poor for one large design. For one large problem,
  a cyclic-reduction or multigrid solver would be the next step.
* The model is 2.5-D and dimensionless, inherited from the original project.

## Run

    pip install -r requirements.txt     # jax (CPU or CUDA build), numpy, scipy, matplotlib, pytest
    python scripts/verify.py            # correctness, mixed precision, optimisation comparison (about 7 min, CPU)
    python scripts/diagnose_gradient.py # the 4.6 % gap, call by call
    python scripts/diagnose_gradient.py --straight   # adds the straight-channel check to the same file
    python scripts/benchmark.py gpu_T4  # throughput on the current device
    pytest tests
