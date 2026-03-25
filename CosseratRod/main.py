"""
main.py — Sweep POINT_LOAD_S0 from 0.5 → 1.0 (step 0.1) in a single
          batched solve.  All rods share the same stiffness / ICs; only
          the point-load arc-length differs per rod.
"""

import time

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from torchmin import minimize
from torch.special import erf

from params import RodParams
from rod_equation_gpu import CosseratRodODE, rk4_integrate, hs_integrate, compute_PE

"""
shooting_bvp.py — Shooting-method BVP solver for the Cosserat rod.

Goal
----
Find the base internal loads  m0, n0  (y0[:, 0:6])  such that the
tip conditions are satisfied:

    m(L) = 0,   n(L) = 0       ← free-tip boundary condition

The residual minimised is:

    J(m0, n0) = ‖ y[-1, :, 0:3] ‖² + ‖ y[-1, :, 3:6] ‖²
                  tip moment              tip force

Everything stays on the GPU; autograd differentiates through the
Hermite-Simpson integrator automatically.
"""


# ──────────────────────────────────────────────────────────────────────
# Functions
# ──────────────────────────────────────────────────────────────────────

def load_fn(s, N, device):
    s0    = S0_VALUES.to(device)                         # (N,)
    sigma = POINT_LOAD_WIDTH
    sqrt2 = sigma * (2.0 ** 0.5)

    # fraction of the Gaussian that lies within [0, L]
    mass  = 0.5 * (erf((L - s0) / sqrt2) - erf((0.0 - s0) / sqrt2))  # (N,)

    # norm now ensures ∫₀ᴸ kernel ds = 1 for every s0
    norm  = 1.0 / (sigma * (2.0 * torch.pi) ** 0.5 * mass)            # (N,)

    amp   = norm * torch.exp(-0.5 * ((s - s0) / sigma) ** 2)          # (N,)
    return amp.unsqueeze(1) * POINT_LOAD_VALUE.to(device).unsqueeze(0)


def make_y0(mn0: torch.Tensor, N: int) -> torch.Tensor:
    """
    mn0 : (N, 6)  — the 6 base loads being optimised [m0(3), n0(3)]
    Returns y0 : (N, 18)
    """
    y0 = torch.zeros(N, 18, dtype=dtype, device=device)
    y0[:, 0:6] = mn0                  # m0, n0  ← optimised
    y0[:, 9]   = 1.0                  # R = I
    y0[:, 13]  = 1.0
    y0[:, 17]  = 1.0
    return y0


def residual(mn0_flat: torch.Tensor, ode, N: int, L: float, n_steps: int) -> torch.Tensor:
    """
    mn0_flat : (N*6,)  flat vector consumed by torchmin
    Returns  : scalar loss  = sum over rods of ‖tip m‖² + ‖tip n‖²
    """
    mn0   = mn0_flat.reshape(N, 6)
    y0    = make_y0(mn0, N)
    _, y  = rk4_integrate(ode, y0, s_span=(0.0, L), n_steps=n_steps)
    tip_mn = y[-1, :, 0:6]           # (N, 6)  — m and n at s = L
    return (tip_mn ** 2).sum()


def solve(ode, N: int, L: float, n_steps: int):
    """Set up the initial guess, run the optimiser, and return the result."""
    mn0_init = torch.zeros(N * 6, dtype=dtype, device=device, requires_grad=True)

    print(f"Shooting BVP on '{device}' — {N} rods in parallel")
    print(f"Initial residual: {residual(mn0_init, ode, N, L, n_steps).item():.6e}\n")

    # ── Timing (GPU-accurate via CUDA events, falls back to perf_counter) ─
    if device == "cuda":
        t_start = torch.cuda.Event(enable_timing=True)
        t_end   = torch.cuda.Event(enable_timing=True)
        t_start.record()
    else:
        _t0 = time.perf_counter()

    result = minimize(
        lambda x: residual(x, ode, N, L, n_steps),
        mn0_init,
        method="l-bfgs",
        options=dict(
            max_iter=500,
            line_search="strong-wolfe",
            gtol=1e-8,
            xtol=1e-8,
        ),
    )

    if device == "cuda":
        t_end.record()
        torch.cuda.synchronize()
        elapsed_ms = t_start.elapsed_time(t_end)
        elapsed_s  = elapsed_ms / 1000.0
    else:
        elapsed_s  = time.perf_counter() - _t0
        elapsed_ms = elapsed_s * 1000.0

    print(f"\nOptimisation converged: {result.success}")
    print(f"Final residual        : {result.fun.item():.6e}")
    print(f"Total compute time    : {elapsed_s:.3f} s  ({elapsed_ms:.1f} ms)")

    return result


def reconstruct(result, ode, N: int, L: float, n_steps: int):
    """Reconstruct the full solution trajectories from the optimal base loads."""
    with torch.no_grad():
        mn0_opt = result.x.reshape(N, 6)
        y0_opt  = make_y0(mn0_opt, N)
        s_vals, y_vals = rk4_integrate(
            ode, y0_opt, s_span=(0.0, L), n_steps=n_steps
        )

    mn0_opt_np = mn0_opt
    s_np = s_vals.cpu().numpy()
    y_np = y_vals.cpu().numpy()

    for i, s0 in enumerate(S0_VALUES.tolist()):
        m0 = mn0_opt_np[i, 0:3].cpu().numpy()
        n0 = mn0_opt_np[i, 3:6].cpu().numpy()
        #print(f"  s0={s0:.1f}  m0={m0}  n0={n0}")

    for i, s0 in enumerate(S0_VALUES.tolist()):
        tip = y_np[-1, i, 0:6]
        #print(f"  s0={s0:.1f}  {tip}")

    return s_np, y_np


def visualize(s_np: np.ndarray, y_np: np.ndarray, N: int, S0_VALUES: torch.Tensor,
              save_path: str = "rod_bvp_solution.png"):
    """Plot centrelines, internal forces, and internal moments; save to file."""
    cmap_vals = plt.cm.viridis(np.linspace(0, 1, N))
    style_leg = [
        Line2D([0], [0], color="k", lw=1.5,          label="x"),
        Line2D([0], [0], color="k", lw=1.5, ls="--",  label="y"),
        Line2D([0], [0], color="k", lw=1.5, ls=":",   label="z"),
    ]

    fig = plt.figure(figsize=(18, 5))

    # 3-D centrelines
    ax3 = fig.add_subplot(131, projection="3d")
    for i in range(N):
        r = y_np[:, i, 6:9]
        ax3.plot(r[:, 0], r[:, 1], r[:, 2], lw=1.5, color=cmap_vals[i],
                 label=f"s0={S0_VALUES[i]:.1f}")
        ax3.scatter(*r[-1], color=cmap_vals[i], s=30)
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
    ax3.set_title("Centrelines — BVP solution (3-D)")
    ax3.set_box_aspect([1, 1, 1])
    ax3.legend(fontsize=7)

    # Internal forces
    ax_n = fig.add_subplot(132)
    for i in range(N):
        c = cmap_vals[i]
        ax_n.plot(s_np, y_np[:, i, 3], color=c, lw=1.2)
        ax_n.plot(s_np, y_np[:, i, 4], color=c, lw=1.2, ls="--")
        ax_n.plot(s_np, y_np[:, i, 5], color=c, lw=1.2, ls=":")
    ax_n.axhline(0, color="k", lw=0.6, ls=":")
    ax_n.legend(handles=style_leg, fontsize=8)
    ax_n.set_xlabel("arc-length s [m]")
    ax_n.set_ylabel("internal force (body frame) [N]")
    ax_n.set_title("Internal Forces  (tip → 0)")

    # Internal moments
    ax_m = fig.add_subplot(133)
    for i in range(N):
        c = cmap_vals[i]
        ax_m.plot(s_np, y_np[:, i, 0], color=c, lw=1.2)
        ax_m.plot(s_np, y_np[:, i, 1], color=c, lw=1.2, ls="--")
        ax_m.plot(s_np, y_np[:, i, 2], color=c, lw=1.2, ls=":")
    ax_m.axhline(0, color="k", lw=0.6, ls=":")
    ax_m.legend(handles=style_leg, fontsize=8)
    ax_m.set_xlabel("arc-length s [m]")
    ax_m.set_ylabel("internal moment (body frame) [Nm]")
    ax_m.set_title("Internal Moments  (tip → 0)")

    sm = cm.ScalarMappable(
        cmap="viridis",
        norm=mcolors.Normalize(vmin=S0_VALUES[0].item(), vmax=S0_VALUES[-1].item())
    )
    sm.set_array([])
    fig.colorbar(sm, ax=[ax_n, ax_m], label="load position s₀ [m]",
                 fraction=0.02, pad=0.04)

    plt.savefig(save_path, dpi=150)
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────

def main():
# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────

device  = "cuda" if torch.cuda.is_available() else "cpu"
dtype   = torch.float64
p       = RodParams()
L       = 2.0
n_steps = 20

S0_VALUES        = torch.arange(0.1, 2.01, 0.01, dtype=dtype)
N                = len(S0_VALUES)
POINT_LOAD_VALUE = torch.tensor([0., 0., 0., 2., 0., 0.], dtype=dtype)
POINT_LOAD_WIDTH = 2 * (L / n_steps)
    ode = CosseratRodODE(
        Ktra=p.Ktra, Krot=p.Krot, xi0=p.xi0,
        load_fn=load_fn, device=device, dtype=dtype,
    )

    result      = solve(ode, N, L, n_steps)
    s_np, y_np  = reconstruct(result, ode, N, L, n_steps)
    visualize(s_np, y_np, N, S0_VALUES)


if __name__ == "__main__":
    main()
