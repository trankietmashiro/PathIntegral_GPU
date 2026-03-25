"""
rod_equation_gpu.py — GPU-batched Cosserat rod ODE and utilities.

All functions operate on batches of shape (N, ...) so that N rod solves
run in parallel on the GPU.

State vector y (N, 18):
    y[:, 0:3]   m  – internal moment (body frame)
    y[:, 3:6]   n  – internal force  (body frame)
    y[:, 6:9]   r  – centreline position (world)
    y[:, 9:18]  R  – rotation matrix, row-major (world)
"""

import torch


# ──────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────

def hat(v: torch.Tensor) -> torch.Tensor:
    """Batched skew-symmetric matrix.  v: (N,3) → (N,3,3)"""
    H = torch.zeros(v.shape[0], 3, 3, dtype=v.dtype, device=v.device)
    H[:, 0, 1] = -v[:, 2];  H[:, 0, 2] =  v[:, 1]
    H[:, 1, 0] =  v[:, 2];  H[:, 1, 2] = -v[:, 0]
    H[:, 2, 0] = -v[:, 1];  H[:, 2, 1] =  v[:, 0]
    return H


# ──────────────────────────────────────────────────────────────────────
# Wrench frame transformations
# ──────────────────────────────────────────────────────────────────────

def world_to_body(r, R, wrench_world):
    """
    Transform a world-frame wrench to the body frame.

    Parameters
    ----------
    r             : (N,3)
    R             : (N,3,3)
    wrench_world  : (N,6) or (6,)  [moments(3), forces(3)]

    Returns
    -------
    f_body, l_body : (N,3), (N,3)
    """
    if wrench_world.dim() == 1:
        wrench_world = wrench_world.unsqueeze(0).expand(r.shape[0], -1)
    Rt  = R.transpose(1, 2)
    f_w = wrench_world[:, 3:6]
    l_w = wrench_world[:, 0:3]
    f_b = torch.bmm(Rt, f_w.unsqueeze(-1)).squeeze(-1)
    l_b = torch.bmm(Rt, (l_w + torch.linalg.cross(r, f_w)).unsqueeze(-1)).squeeze(-1)
    return f_b, l_b


def body_to_world(r, R, wrench_body):
    """
    Transform a body-frame wrench to the world frame.

    Parameters
    ----------
    r            : (N,3)
    R            : (N,3,3)
    wrench_body  : (N,6) or (6,)  [moments(3), forces(3)]

    Returns
    -------
    f_world, l_world : (N,3), (N,3)
    """
    if wrench_body.dim() == 1:
        wrench_body = wrench_body.unsqueeze(0).expand(r.shape[0], -1)
    f_b = wrench_body[:, 3:6]
    l_b = wrench_body[:, 0:3]
    f_w = torch.bmm(R, f_b.unsqueeze(-1)).squeeze(-1)
    l_w = torch.bmm(R, l_b.unsqueeze(-1)).squeeze(-1) - torch.linalg.cross(r, f_w)
    return f_w, l_w


# ──────────────────────────────────────────────────────────────────────
# Rod ODE
# ──────────────────────────────────────────────────────────────────────

class CosseratRodODE:
    """
    Batched Cosserat rod ODE:  dy/ds = f(s, y)

    Parameters
    ----------
    Ktra, Krot : (3,3) array-like  – translational / rotational stiffness
    xi0        : (6,)  array-like  – reference strain [u0(3), v0(3)];
                                     defaults to straight inextensible rod
    load_fn    : callable(s, N, device) → (N,6) world-frame wrench density
                 [moments(3), forces(3)].  None = zero load.
    device, dtype
    """

    def __init__(self, Ktra, Krot, xi0=None, load_fn=None,
                 device="cuda", dtype=torch.float64):
        self.device  = device
        self.dtype   = dtype
        self.load_fn = load_fn   # may be None → treated as zero below

        def _t(x):
            return torch.as_tensor(x, device=device, dtype=dtype)

        self.Ktra_inv_T = torch.linalg.inv(_t(Ktra)).T.contiguous()
        self.Krot_inv_T = torch.linalg.inv(_t(Krot)).T.contiguous()

        if xi0 is None:
            xi0 = [0., 0., 0., 0., 0., 1.]
        xi0 = _t(xi0)
        self.u0 = xi0[0:3].unsqueeze(0)   # (1,3)
        self.v0 = xi0[3:6].unsqueeze(0)   # (1,3)

    def __call__(self, s: float, y: torch.Tensor) -> torch.Tensor:
        N = y.shape[0]
        m = y[:, 0:3]
        n = y[:, 3:6]
        R = y[:, 9:18].reshape(N, 3, 3)

        # Constitutive law
        v = self.v0 + n @ self.Ktra_inv_T
        u = self.u0 + m @ self.Krot_inv_T

        # Kinematics
        drds = torch.bmm(R, v.unsqueeze(-1)).squeeze(-1)
        dRds = torch.bmm(R, hat(u))

        # Body loads
        if self.load_fn is not None:
            w6     = self.load_fn(s, N, y.device)
            f_body = w6[:, 3:6]
            l_body = w6[:, 0:3]
        else:
            f_body = l_body = torch.zeros(N, 3, dtype=y.dtype, device=y.device)

        # Equilibrium
        dnds = -torch.linalg.cross(u, n) + f_body
        dmds = -torch.linalg.cross(u, m) - torch.linalg.cross(v, n) + l_body

        dyds = torch.empty_like(y)
        dyds[:, 0:3]  = dmds
        dyds[:, 3:6]  = dnds
        dyds[:, 6:9]  = drds
        dyds[:, 9:18] = dRds.reshape(N, 9)
        return dyds


# ──────────────────────────────────────────────────────────────────────
# Fixed-step RK4 integrator
# ──────────────────────────────────────────────────────────────────────

def rk4_integrate(ode_fn, y0, s_span, n_steps):
    """
    Classical RK4 integrator (batched, GPU-friendly).

    Parameters
    ----------
    ode_fn  : callable(s, y) → dy/ds,  y is (N, D)
    y0      : (N, D)
    s_span  : (s_start, s_end)
    n_steps : int

    Returns
    -------
    s_vals : (n_steps+1,)
    y_vals : (n_steps+1, N, D)
    """
    s0, sf = s_span
    ds     = (sf - s0) / n_steps
    N, D   = y0.shape

    s_vals = torch.linspace(s0, sf, n_steps + 1, dtype=y0.dtype, device=y0.device)
    y_out  = torch.empty(n_steps + 1, N, D, dtype=y0.dtype, device=y0.device)
    y_out[0] = y0

    half_ds   = 0.5 * ds
    ds_over_6 = ds / 6.0
    s_list    = s_vals.tolist()   # single GPU→CPU sync

    y = y0
    for i in range(n_steps):
        s  = s_list[i]
        k1 = ode_fn(s,           y)
        k2 = ode_fn(s + half_ds, y + half_ds * k1)
        k3 = ode_fn(s + half_ds, y + half_ds * k2)
        k4 = ode_fn(s + ds,      y + ds      * k3)
        y  = y + ds_over_6 * (k1 + 2.0*k2 + 2.0*k3 + k4)
        y_out[i + 1] = y

    return s_vals, y_out

def hs_integrate(ode_fn, y0, s_span, n_steps):
    """
    Hermite-Simpson integrator (batched, GPU-friendly).
 
    Parameters
    ----------
    ode_fn  : callable(s, y) → dy/ds,  y is (N, D)
    y0      : (N, D) tensor
    s_span  : (s_start, s_end)
    n_steps : int
 
    Returns
    -------
    s_vals : (n_steps+1,)         arc-length grid
    y_vals : (n_steps+1, N, D)    solution trajectory
    """
    s0, sf = s_span
    ds      = (sf - s0) / n_steps
    half_ds = 0.5 * ds
    ds_8    = ds / 8.0
    ds_6    = ds / 6.0
 
    s_vals = torch.linspace(s0, sf, n_steps + 1,
                            dtype=y0.dtype, device=y0.device)
    N, D   = y0.shape
    y_out  = torch.empty(n_steps + 1, N, D,
                         dtype=y0.dtype, device=y0.device)
    y_out[0] = y0
 
    s_list = s_vals.tolist()          # single CPU sync, avoids per-step transfers
 
    y     = y0
    f_cur = ode_fn(s0, y)             # f at current state — reused every step
 
    for i in range(n_steps):
        s_i = s_list[i]
        s_m = s_i + half_ds           # midpoint arc-length
        s_n = s_list[i + 1]           # right endpoint arc-length
 
        # ── A. Predict endpoint (explicit midpoint rule) ──────────────
        y_mid_p = y + half_ds * f_cur
        f_mid_p = ode_fn(s_m, y_mid_p)           # eval 1
        y_pred  = y + ds * f_mid_p
 
        # ── B. Derivative at predicted endpoint ───────────────────────
        f_end_p = ode_fn(s_n, y_pred)            # eval 2
 
        # ── C. Hermite cubic midpoint ─────────────────────────────────
        #   Interpolates a cubic Hermite spline through (yᵢ, fᵢ) and
        #   (ŷ, f̂) and evaluates it at the midpoint.
        y_mid_h = 0.5 * (y + y_pred) + ds_8 * (f_cur - f_end_p)
        f_mid_h = ode_fn(s_m, y_mid_h)           # eval 3
 
        # ── D. Simpson corrector ──────────────────────────────────────
        y = y + ds_6 * (f_cur + 4.0 * f_mid_h + f_end_p)
        y_out[i + 1] = y
 
        # ── E. Refresh f_cur at *corrected* y_{i+1} ──────────────────
        f_cur = ode_fn(s_n, y)                   # eval 4
 
    return s_vals, y_out

# ──────────────────────────────────────────────────────────────────────
# Elastic potential energy
# ──────────────────────────────────────────────────────────────────────

def compute_PE(s_grid, y_sol, Ktra_inv, Krot_inv):
    """
    Total elastic potential energy for each rod in the batch.

    Parameters
    ----------
    s_grid   : (S,)
    y_sol    : (S, N, 18)
    Ktra_inv : (3,3)
    Krot_inv : (3,3)

    Returns
    -------
    PE : (N,)
    """
    m  = y_sol[:, :, 0:3]
    n  = y_sol[:, :, 3:6]
    pe = (0.5 * torch.einsum("snj,jk,snk->sn", m, Krot_inv, m)
        + 0.5 * torch.einsum("snj,jk,snk->sn", n, Ktra_inv, n))
    return torch.trapezoid(pe, s_grid, dim=0)
