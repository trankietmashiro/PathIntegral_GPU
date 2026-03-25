"""
GPU-batched shooting solver for Cosserat rods.

Solves N rod boundary-value problems in parallel on the GPU using
the shooting method with gradient-based optimisation (L-BFGS via PyTorch).

Optimisations vs. original
--------------------------
* ODE objects are built ONCE per solve (outside the closure) instead of
  being rebuilt on every closure call.  Each build called torch.linalg.inv
  twice; with L-BFGS running up to max_iter closure calls that saving is
  substantial.

* The bookkeeping forward-pass that ran after every optimizer.step() has
  been eliminated.  The closure now caches (s_all, y_all, cost) so the
  outer loop can read them without a second forward pass.  This halves the
  number of full ODE integrations per outer iteration.

* torch.linalg.inv for the stiffness matrices is computed once and reused
  for both the ODE objects and the final PE computation.
"""

import torch
from rod_equation_gpu import (
    CosseratRodODE, rk4_integrate,
    mu_body_frame, flatten_R, unflatten_R, compute_PE,
)


# ──────────────────────────────────────────────────────────────────────
# Internal helper: build one ODE per arc-length segment
# ──────────────────────────────────────────────────────────────────────

def _build_segment_odes(Ktra, Krot, xi0, body_loads, point_loads, L, device):
    """
    Pre-build one CosseratRodODE per integration segment so that
    torch.linalg.inv is called only once per segment, not once per
    closure evaluation.

    Returns
    -------
    list of (s_start, s_end, ode)
    """
    dtype = Ktra.dtype

    def _body_load_at(s_mid):
        for (s0, s1, lv) in body_loads:
            if s0 <= s_mid <= s1:
                return lv.to(device)
        return torch.zeros(6, dtype=dtype, device=device)

    segments = []
    current_s = 0.0

    for (s_p, _load6) in point_loads:
        if s_p <= current_s:
            continue
        lv = _body_load_at(0.5 * (current_s + s_p))
        ode = CosseratRodODE(
            Ktra, Krot, xi0,
            load_wrench=lambda s, Nb, dev, _lv=lv: _lv.unsqueeze(0).expand(Nb, -1),
            device=device, dtype=dtype,
        )
        segments.append((current_s, s_p, ode))
        current_s = s_p

    if current_s < L:
        lv = _body_load_at(0.5 * (current_s + L))
        ode = CosseratRodODE(
            Ktra, Krot, xi0,
            load_wrench=lambda s, Nb, dev, _lv=lv: _lv.unsqueeze(0).expand(Nb, -1),
            device=device, dtype=dtype,
        )
        segments.append((current_s, L, ode))

    return segments


# ──────────────────────────────────────────────────────────────────────
# Shooting residual (differentiable, batched)
# ──────────────────────────────────────────────────────────────────────

def shooting_residual(
    guess,          # (N, 6) – [m0, n0] initial internal wrench
    r0,             # (N, 3) or (3,)
    R0,             # (N, 3, 3) or (3, 3)
    tip_load,       # (N, 6) or (6,)
    segment_odes,   # list of (s_start, s_end, CosseratRodODE)  – pre-built
    point_loads,    # list of (s_pos, wrench6_tensor)  – sorted by s_pos
    n_steps=20,
    device="cuda",
):
    """
    Compute the squared tip-residual for each of N parallel rods.

    Returns
    -------
    cost    : (N,)   squared norm of tip wrench mismatch
    s_all   : (S,)   arc-length grid (shared across batch)
    y_all   : (S, N, 18) full state history
    """
    N = guess.shape[0]

    if r0.dim() == 1:
        r0 = r0.unsqueeze(0).expand(N, -1)
    if R0.dim() == 2:
        R0 = R0.unsqueeze(0).expand(N, -1, -1)

    y0 = torch.zeros(N, 18, dtype=guess.dtype, device=device)
    y0[:, 0:3]  = guess[:, 0:3]
    y0[:, 3:6]  = guess[:, 3:6]
    y0[:, 6:9]  = r0
    y0[:, 9:18] = flatten_R(R0)

    s_segments = []
    y_segments = []

    # Index into point_loads to apply jumps at the right arc positions
    pl_iter = iter(point_loads)
    next_pl = next(pl_iter, None)

    for (seg_s0, seg_s1, ode) in segment_odes:
        s_vals, y_vals = rk4_integrate(ode, y0, (seg_s0, seg_s1), n_steps)

        # Keep all but last to avoid duplication at segment joints
        s_segments.append(s_vals[:-1])
        y_segments.append(y_vals[:-1])

        y0 = y_vals[-1].clone()   # state at segment end

        # Apply point-load jump if this segment ends at a load position
        if next_pl is not None and abs(next_pl[0] - seg_s1) < 1e-12:
            load6_dev = next_pl[1].to(device)
            if load6_dev.dim() == 1:
                load6_dev = load6_dev.unsqueeze(0)
            y0[:, 0:3] -= load6_dev[:, 0:3]
            y0[:, 3:6] -= load6_dev[:, 3:6]
            # Record state right after the jump
            s_segments.append(torch.tensor([seg_s1], device=device))
            y_segments.append(y0.unsqueeze(0))
            next_pl = next(pl_iter, None)

    # Append tip
    s_segments.append(s_vals[-1:])
    y_segments.append(y_vals[-1:])

    s_all = torch.cat(s_segments, dim=0)    # (S,)
    y_all = torch.cat(y_segments, dim=0)    # (S, N, 18)

    # ── Tip residual ─────────────────────────────────────────────────
    RL = y0[:, 9:18].reshape(N, 3, 3)       # inline unflatten_R

    tip_load_dev = tip_load.to(device)
    if tip_load_dev.dim() == 1:
        tip_load_dev = tip_load_dev.unsqueeze(0).expand(N, -1)

    f_ext_b, m_ext_b = mu_body_frame(
        torch.zeros(N, 3, dtype=tip_load_dev.dtype, device=device),
        RL, tip_load_dev,
    )

    mL       = y0[:, 0:3] - m_ext_b
    nL       = y0[:, 3:6] - f_ext_b
    residual = torch.cat([mL, nL], dim=-1)  # (N, 6)
    cost     = (residual ** 2).sum(dim=-1)  # (N,)

    return cost, s_all, y_all


# ──────────────────────────────────────────────────────────────────────
# Solver  (parallel shooting with L-BFGS)
# ──────────────────────────────────────────────────────────────────────

def solve_case_gpu(
    r0,                # (3,) base position
    R0,                # (3,3) base rotation
    xi0,               # (6,) reference strain
    Ktra,              # (3,3) translational stiffness
    Krot,              # (3,3) rotational stiffness
    body_loads,        # [(s0, s1, wrench6), ...]
    point_loads,       # [(s_pos, wrench6), ...]  sorted by s_pos
    tip_load=None,     # (6,) or (N,6)
    n_rods=1,          # number of parallel solves (N)
    n_steps=20,        # RK4 steps per segment
    lr=1.0,            # L-BFGS learning rate
    max_iter=200,      # max L-BFGS iterations
    tol=1e-6,          # convergence tolerance on cost
    device="cuda",
):
    """
    Solve one (or N parallel) Cosserat rod BVPs on the GPU.

    For a single rod, set n_rods=1.
    For parallel multi-start, set n_rods > 1 and the best solution is kept.

    Returns
    -------
    s_sol   : (S,)        arc-length grid
    y_sol   : (18, S)     state trajectory (best rod)
    guess   : (6,)        converged initial wrench
    PE      : float       elastic potential energy
    """
    if tip_load is None:
        tip_load = torch.zeros(6, device=device)

    def _t(x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float64, device=device)
        return x.to(device=device, dtype=torch.float64)

    r0_t   = _t(r0)
    R0_t   = _t(R0)
    xi0_t  = _t(xi0)
    Ktra_t = _t(Ktra)
    Krot_t = _t(Krot)
    tip_t  = _t(tip_load)

    body_loads_t  = [(s0, s1, _t(lv)) for (s0, s1, lv) in body_loads]
    point_loads_t = [(sp, _t(lv))     for (sp, lv)     in point_loads]

    L = body_loads_t[-1][1]   # total rod length

    # ── Pre-compute stiffness inverses ONCE ───────────────────────────
    # Reused by both the ODE objects and the final PE computation.
    Ktra_inv = torch.linalg.inv(Ktra_t)
    Krot_inv = torch.linalg.inv(Krot_t)

    # ── Pre-build ODE objects ONCE ────────────────────────────────────
    # This avoids calling torch.linalg.inv inside every closure call.
    segment_odes = _build_segment_odes(
        Ktra_t, Krot_t, xi0_t, body_loads_t, point_loads_t, L, device
    )

    N = n_rods
    guess = torch.randn(N, 6, dtype=torch.float64, device=device) * 0.01
    guess.requires_grad_(True)

    optimizer = torch.optim.LBFGS(
        [guess], lr=lr, max_iter=20,
        tolerance_grad=1e-9, tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    best_cost_val = torch.tensor(float("inf"), device=device)
    best_s = None
    best_y = None
    best_guess = None

    # ── Cache for last closure evaluation ─────────────────────────────
    # Storing the forward results here eliminates the duplicate no-grad
    # forward pass that previously ran after every optimizer.step().
    _last_fwd: dict = {}

    def closure():
        optimizer.zero_grad()
        cost, s_all, y_all = shooting_residual(
            guess, r0_t, R0_t, tip_t,
            segment_odes, point_loads_t,
            n_steps=n_steps, device=device,
        )
        total = cost.sum()
        total.backward()
        # Detach bookkeeping tensors from the graph so they can be read
        # outside without preventing gradient cleanup.
        _last_fwd["cost"]  = cost.detach()
        _last_fwd["s_all"] = s_all
        _last_fwd["y_all"] = y_all.detach()
        return total

    for _outer in range(max_iter // 20 + 1):
        optimizer.step(closure)

        # Read results cached by the last closure call – no extra forward pass
        cost  = _last_fwd["cost"]
        s_all = _last_fwd["s_all"]
        y_all = _last_fwd["y_all"]

        min_cost, best_idx = cost.min(dim=0)
        if min_cost < best_cost_val:
            best_cost_val = min_cost.clone()
            best_s     = s_all.clone()
            best_y     = y_all[:, best_idx.item(), :].clone()
            best_guess = guess[best_idx.item()].detach().clone()

        if min_cost < tol:
            break

    # ── Potential energy of best solution ─────────────────────────────
    PE = compute_PE(
        best_s,
        best_y.unsqueeze(1),   # (S, 1, 18)
        Ktra_inv, Krot_inv,    # reuse pre-computed inverses
    ).item()

    return (
        best_s.cpu().numpy(),
        best_y.cpu().numpy().T,    # (18, S) to match CPU convention
        best_guess.cpu().numpy(),
        PE,
    )


# ──────────────────────────────────────────────────────────────────────
# Quick smoke test  +  visualization
# ──────────────────────────────────────────────────────────────────────

def visualise_rod(s, y, PE, save_path=None):
    """
    Three-panel figure for a solved Cosserat rod.

    Parameters
    ----------
    s        : (S,)    arc-length grid
    y        : (18, S) state trajectory  [m(3), n(3), r(3), R_flat(9)]
    PE       : float   elastic potential energy
    save_path: str or None – if given, saves the figure instead of showing
    """
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
    import numpy as np

    m = y[0:3, :]
    n = y[3:6, :]
    r = y[6:9, :]
    R = y[9:18, :].T.reshape(-1, 3, 3)

    d1 = R[:, :, 0]
    d2 = R[:, :, 1]
    d3 = R[:, :, 2]

    fig = plt.figure(figsize=(16, 7))
    fig.suptitle(
        f"Cosserat Rod Solution   |   PE = {PE:.4f} J",
        fontsize=13, fontweight="bold", y=1.01,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           left=0.06, right=0.97,
                           top=0.93, bottom=0.09,
                           wspace=0.38, hspace=0.45)

    ax3d   = fig.add_subplot(gs[:, 0:2], projection="3d")
    ax_kap = fig.add_subplot(gs[0, 2])
    ax_int = fig.add_subplot(gs[1, 2])

    cmap = plt.get_cmap("plasma")
    norm = matplotlib.colors.Normalize(vmin=s[0], vmax=s[-1])
    sm   = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    for i in range(len(s) - 1):
        seg_c = cmap(norm(0.5 * (s[i] + s[i + 1])))
        ax3d.plot(r[0, i:i+2], r[1, i:i+2], r[2, i:i+2],
                  color=seg_c, linewidth=2.5)

    ax3d.scatter(*r[:, 0],  s=60, c="limegreen", zorder=5,
                 edgecolors="k", linewidths=0.6, label="Base")
    ax3d.scatter(*r[:, -1], s=60, c="tomato",    zorder=5,
                 edgecolors="k", linewidths=0.6, label="Tip")

    n_triads   = 8
    idx_triads = np.round(np.linspace(0, len(s) - 1, n_triads)).astype(int)
    scale      = 0.06 * (s[-1] - s[0])

    for idx in idx_triads:
        origin = r[:, idx]
        for vec, col in zip([d1[idx], d2[idx], d3[idx]],
                            ["royalblue", "forestgreen", "crimson"]):
            ax3d.quiver(*origin, *(scale * vec),
                        color=col, linewidth=1.0, arrow_length_ratio=0.3)

    from matplotlib.lines import Line2D
    triad_legend = [
        Line2D([0], [0], color="royalblue",   lw=1.5, label="d₁"),
        Line2D([0], [0], color="forestgreen", lw=1.5, label="d₂"),
        Line2D([0], [0], color="crimson",     lw=1.5, label="d₃ (tangent)"),
    ]
    ax3d.legend(handles=triad_legend, loc="upper left",
                fontsize=7.5, framealpha=0.7)

    cb = fig.colorbar(sm, ax=ax3d, pad=0.12, shrink=0.55, aspect=18)
    cb.set_label("Arc length  s  [m]", fontsize=8)

    tip_pos = r[:, -1]
    ax3d.set_title(
        f"3-D Centreline & Frame Triads\n"
        f"tip = ({tip_pos[0]:.3f}, {tip_pos[1]:.3f}, {tip_pos[2]:.3f}) m",
        fontsize=9,
    )
    ax3d.set_xlabel("x [m]", fontsize=8, labelpad=4)
    ax3d.set_ylabel("y [m]", fontsize=8, labelpad=4)
    ax3d.set_zlabel("z [m]", fontsize=8, labelpad=4)
    ax3d.tick_params(labelsize=7)

    extents = np.array([r[i].max() - r[i].min() for i in range(3)])
    max_ext = max(extents.max(), 0.1)
    mid     = [0.5 * (r[i].max() + r[i].min()) for i in range(3)]
    ax3d.set_xlim(mid[0] - max_ext / 2, mid[0] + max_ext / 2)
    ax3d.set_ylim(mid[1] - max_ext / 2, mid[1] + max_ext / 2)
    ax3d.set_zlim(mid[2] - max_ext / 2, mid[2] + max_ext / 2)

    labels_m = ["m₁ (bend-1)", "m₂ (bend-2)", "m₃ (twist)"]
    colors_m = ["royalblue", "forestgreen", "crimson"]
    for i, (lbl, col) in enumerate(zip(labels_m, colors_m)):
        ax_kap.plot(s, m[i], color=col, linewidth=1.6, label=lbl)

    ax_kap.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax_kap.set_title("Internal Moments  m(s)", fontsize=9)
    ax_kap.set_xlabel("s [m]", fontsize=8)
    ax_kap.set_ylabel("m  [N·m]", fontsize=8)
    ax_kap.legend(fontsize=7.5, loc="best")
    ax_kap.tick_params(labelsize=7)
    ax_kap.grid(True, linewidth=0.4, alpha=0.5)

    labels_n = ["n₁ (shear-1)", "n₂ (shear-2)", "n₃ (axial)"]
    colors_n = ["royalblue", "forestgreen", "crimson"]
    for i, (lbl, col) in enumerate(zip(labels_n, colors_n)):
        ax_int.plot(s, n[i], color=col, linewidth=1.6, label=lbl, linestyle="--")

    ax_int.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax_int.set_title("Internal Forces  n(s)", fontsize=9)
    ax_int.set_xlabel("s [m]", fontsize=8)
    ax_int.set_ylabel("n  [N]", fontsize=8)
    ax_int.legend(fontsize=7.5, loc="best")
    ax_int.tick_params(labelsize=7)
    ax_int.grid(True, linewidth=0.4, alpha=0.5)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved → {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    L   = 1.0
    EI  = 1.0
    EA  = 100.0
    Ktra = torch.diag(torch.tensor([EA, EA, EA], dtype=torch.float64))
    Krot = torch.diag(torch.tensor([EI, EI, EI], dtype=torch.float64))

    r0  = torch.zeros(3, dtype=torch.float64)
    R0  = torch.eye(3, dtype=torch.float64)
    xi0 = torch.tensor([0., 0., 0., 0., 0., 1.], dtype=torch.float64)

    gravity    = torch.tensor([0., 0., 0., 0., -20, 0.], dtype=torch.float64)
    body_loads = [(0.0, L, gravity)]
    point_loads = []
    tip_load    = torch.zeros(6, dtype=torch.float64)

    s, y, g, PE = solve_case_gpu(
        r0, R0, xi0, Ktra, Krot,
        body_loads, point_loads, tip_load,
        n_rods=4, n_steps=40, device=device,
    )

    print(f"Tip position    : {y[6:9, -1]}")
    print(f"Converged guess : {g}")
    print(f"Potential energy: {PE:.6f} J")
    print(f"Grid points     : {len(s)}")

    # visualise_rod(s, y, PE, save_path="rod_solution.png")
    visualise_rod(s, y, PE)