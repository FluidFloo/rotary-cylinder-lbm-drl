# -*- coding: utf-8 -*-
"""
2D D2Q9-BGK rotating circular cylinder solver with diffuse solid interface
and Guo (2002) discrete forcing.

Sign conventions:
  - alpha = -Omega * R / U0  (clockwise positive, Badr et al. 1989; Kang et al. 1999)
  - beta_omega = Omega * R / U0 = -alpha  (counter-clockwise positive)

Adapted from LBM_rotating_cylinder.py, a baseline script derived from the
adjoint topology-optimization LBM codebase by Angka (lab_aeroComp). Because
that baseline was structured around RBF/adjoint topology optimization rather
than unsteady wake integration and closed-loop rotary control (Re = 20-160),
this standalone forward solver retains the same D2Q9-BGK and
smoothed-Heaviside diffuse-interface physics with six refinements:
  1. Separate double-buffered arrays (fp, fn = fn, fp) instead of f_m = f_mp1
     reference rebinding, preventing in-place pointer aliasing during BCs.
  2. Direct lattice-unit scaling in (ND, U0) with tau = 0.5 + 3*U0*ND/Re and
     qD = 0.5*rho0*U0^2*ND instead of diffusive dt_dim = dx_dim**2 coupling.
  3. Second-order Guo (2002) discrete forcing with half-force velocity shift
     and (1 - 0.5/tau) source factor across eps_s = 1 - H(phi) (r_shift = 0.35),
     replacing direct pre-collision velocity overwrite.
  4. Neighbor-density-extrapolated inflow, far-field equilibrium lateral walls,
     and zero-gradient outlet replacing the finite-difference ZNS BCs.
  5. Explicit runtime Omega argument plus torque (C_M) and actuation power
     (C_{P,+}) corrected by internal angular-momentum rate dL_int/dt
     (Feng & Michaelides, 2004).
  6. Standalone forward solver decoupled from unused RBF (1503 x 1503) and
     adjoint trajectory arrays (ux_tab).
"""

import math
import os
import time
import numpy as np
from numba import njit, prange, set_num_threads

set_num_threads(min(8, os.cpu_count() or 4))

W_D2Q9 = np.array(
    [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
     1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0],
    dtype=np.float64,
)
CX_D2Q9 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY_D2Q9 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)


class LBMCylinderConfig:
    def __init__(
        self,
        ND=24,
        Lx_D=40.0,
        Ly_D=30.0,
        xc_D=12.0,
        Re=100.0,
        U0=0.075,
        chi=0.5,
        r_shift=0.35,
    ):
        self.ND = int(ND)
        self.Lx_D = float(Lx_D)
        self.Ly_D = float(Ly_D)
        self.xc_D = float(xc_D)
        self.Re = float(Re)
        self.U0 = float(U0)
        self.chi = float(chi)
        self.r_shift = float(r_shift)

        self.nx = int(round(self.Lx_D * self.ND)) + 1
        self.ny = int(round(self.Ly_D * self.ND)) + 1
        self.R = 0.5 * self.ND
        self.xc = self.xc_D * self.ND
        self.yc = 0.5 * self.Ly_D * self.ND

        # Lattice-unit scaling decouples tau from grid spacing (unlike dt_dim = dx_dim**2 in baseline)
        self.nu_lat = self.U0 * self.ND / self.Re
        self.tau = 0.5 + 3.0 * self.nu_lat
        self.Ma_inf = math.sqrt(3.0) * self.U0
        self.blockage_ratio = 1.0 / self.Ly_D
        self.steps_per_conv_time = self.ND / self.U0


@njit(parallel=True, fastmath=True)
def step_guo_vp_kernel(fp, fn, eps_s, xr, yr, i_s0, i_s1, Omega, inv_tau, U0):
    """Single-step pull-stream, outer boundary conditions, and BGK + Guo collision."""
    nx, ny, _ = fp.shape
    Fx = 0.0
    Fy = 0.0
    Mz_raw = 0.0
    L_int = 0.0

    u2fs = 1.5 * U0 * U0
    c_guo = 1.0 - 0.5 * inv_tau

    feq0_fs = (4.0 / 9.0) * (1.0 - u2fs)
    feq1_fs = (1.0 / 9.0) * (1.0 + 3.0 * U0 + 4.5 * U0 * U0 - u2fs)
    feq2_fs = (1.0 / 9.0) * (1.0 - u2fs)
    feq3_fs = (1.0 / 9.0) * (1.0 - 3.0 * U0 + 4.5 * U0 * U0 - u2fs)
    feq4_fs = feq2_fs
    feq5_fs = (1.0 / 36.0) * (1.0 + 3.0 * U0 + 4.5 * U0 * U0 - u2fs)
    feq6_fs = (1.0 / 36.0) * (1.0 - 3.0 * U0 + 4.5 * U0 * U0 - u2fs)
    feq7_fs = feq6_fs
    feq8_fs = feq5_fs

    for i in prange(nx):
        xri = xr[i]
        for j in range(ny):
            if 0 < i < nx - 1 and 0 < j < ny - 1:
                f0 = fp[i, j, 0]
                f1 = fp[i - 1, j, 1]
                f2 = fp[i, j - 1, 2]
                f3 = fp[i + 1, j, 3]
                f4 = fp[i, j + 1, 4]
                f5 = fp[i - 1, j - 1, 5]
                f6 = fp[i + 1, j - 1, 6]
                f7 = fp[i + 1, j + 1, 7]
                f8 = fp[i - 1, j + 1, 8]
            elif i == nx - 1 and 0 < j < ny - 1:
                # Zero-gradient convective outlet (replaces baseline ZNS finite-difference BC)
                im = nx - 2
                f0 = fp[im, j, 0]
                f1 = fp[im - 1, j, 1]
                f2 = fp[im, j - 1, 2]
                f3 = fp[im + 1, j, 3]
                f4 = fp[im, j + 1, 4]
                f5 = fp[im - 1, j - 1, 5]
                f6 = fp[im + 1, j - 1, 6]
                f7 = fp[im + 1, j + 1, 7]
                f8 = fp[im - 1, j + 1, 8]
            elif i == 0 and 0 < j < ny - 1:
                # Left inlet (extrapolated neighbor density, uniform U0)
                f0 = fp[0, j, 0]
                f2 = fp[0, j - 1, 2]
                f3 = fp[1, j, 3]
                f4 = fp[0, j + 1, 4]
                f6 = fp[1, j - 1, 6]
                f7 = fp[1, j + 1, 7]
                rho_nb = (
                    fp[1, j, 0] + fp[1, j, 1] + fp[1, j, 2]
                    + fp[1, j, 3] + fp[1, j, 4] + fp[1, j, 5]
                    + fp[1, j, 6] + fp[1, j, 7] + fp[1, j, 8]
                )
                f1 = rho_nb * feq1_fs
                f5 = rho_nb * feq5_fs
                f8 = rho_nb * feq8_fs
            elif j == 0 and 0 < i < nx - 1:
                # Bottom far-field boundary
                f0 = fp[i, 0, 0]
                f1 = fp[i - 1, 0, 1]
                f3 = fp[i + 1, 0, 3]
                f4 = fp[i, 1, 4]
                f7 = fp[i + 1, 1, 7]
                f8 = fp[i - 1, 1, 8]
                f2 = feq2_fs
                f5 = feq5_fs
                f6 = feq6_fs
            elif j == ny - 1 and 0 < i < nx - 1:
                # Top far-field boundary
                jm = ny - 1
                f0 = fp[i, jm, 0]
                f1 = fp[i - 1, jm, 1]
                f2 = fp[i, jm - 1, 2]
                f3 = fp[i + 1, jm, 3]
                f5 = fp[i - 1, jm - 1, 5]
                f6 = fp[i + 1, jm - 1, 6]
                f4 = feq4_fs
                f7 = feq7_fs
                f8 = feq8_fs
            else:
                f0 = feq0_fs
                f1 = feq1_fs
                f2 = feq2_fs
                f3 = feq3_fs
                f4 = feq4_fs
                f5 = feq5_fs
                f6 = feq6_fs
                f7 = feq7_fs
                f8 = feq8_fs

            rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
            inv_r = 1.0 / rho
            ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_r
            uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_r

            es = eps_s[i, j] if (i_s0 <= i <= i_s1) else 0.0
            if es > 0.0:
                # Guo (2002) half-force shift and (1 - 0.5/tau) forcing using runtime Omega
                # (replaces direct pre-collision velocity overwrite in baseline)
                yrj = yr[j]
                sx = -Omega * yrj
                sy = Omega * xri

                Fdx = es * rho * (sx - ux)
                Fdy = es * rho * (sy - uy)

                uxeq = ux + 0.5 * Fdx * inv_r
                uyeq = uy + 0.5 * Fdy * inv_r

                u2 = 1.5 * (uxeq * uxeq + uyeq * uyeq)
                p5 = uxeq + uyeq
                p6 = -uxeq + uyeq

                fe0 = (4.0 / 9.0) * rho * (1.0 - u2)
                fe1 = (1.0 / 9.0) * rho * (1.0 + 3.0 * uxeq + 4.5 * uxeq * uxeq - u2)
                fe2 = (1.0 / 9.0) * rho * (1.0 + 3.0 * uyeq + 4.5 * uyeq * uyeq - u2)
                fe3 = (1.0 / 9.0) * rho * (1.0 - 3.0 * uxeq + 4.5 * uxeq * uxeq - u2)
                fe4 = (1.0 / 9.0) * rho * (1.0 - 3.0 * uyeq + 4.5 * uyeq * uyeq - u2)
                fe5 = (1.0 / 36.0) * rho * (1.0 + 3.0 * p5 + 4.5 * p5 * p5 - u2)
                fe6 = (1.0 / 36.0) * rho * (1.0 + 3.0 * p6 + 4.5 * p6 * p6 - u2)
                fe7 = (1.0 / 36.0) * rho * (1.0 - 3.0 * p5 + 4.5 * p5 * p5 - u2)
                fe8 = (1.0 / 36.0) * rho * (1.0 - 3.0 * p6 + 4.5 * p6 * p6 - u2)

                uF = uxeq * Fdx + uyeq * Fdy
                p5F = Fdx + Fdy
                p6F = -Fdx + Fdy

                fn[i, j, 0] = f0 - inv_tau * (f0 - fe0) + c_guo * (4.0 / 9.0) * (-3.0 * uF)
                fn[i, j, 1] = f1 - inv_tau * (f1 - fe1) + c_guo * (1.0 / 9.0) * (3.0 * Fdx + 9.0 * uxeq * Fdx - 3.0 * uF)
                fn[i, j, 2] = f2 - inv_tau * (f2 - fe2) + c_guo * (1.0 / 9.0) * (3.0 * Fdy + 9.0 * uyeq * Fdy - 3.0 * uF)
                fn[i, j, 3] = f3 - inv_tau * (f3 - fe3) + c_guo * (1.0 / 9.0) * (-3.0 * Fdx + 9.0 * uxeq * Fdx - 3.0 * uF)
                fn[i, j, 4] = f4 - inv_tau * (f4 - fe4) + c_guo * (1.0 / 9.0) * (-3.0 * Fdy + 9.0 * uyeq * Fdy - 3.0 * uF)
                fn[i, j, 5] = f5 - inv_tau * (f5 - fe5) + c_guo * (1.0 / 36.0) * (3.0 * p5F + 9.0 * p5 * p5F - 3.0 * uF)
                fn[i, j, 6] = f6 - inv_tau * (f6 - fe6) + c_guo * (1.0 / 36.0) * (3.0 * p6F + 9.0 * p6 * p6F - 3.0 * uF)
                fn[i, j, 7] = f7 - inv_tau * (f7 - fe7) + c_guo * (1.0 / 36.0) * (-3.0 * p5F + 9.0 * p5 * p5F - 3.0 * uF)
                fn[i, j, 8] = f8 - inv_tau * (f8 - fe8) + c_guo * (1.0 / 36.0) * (-3.0 * p6F + 9.0 * p6 * p6F - 3.0 * uF)

                dfx = -Fdx
                dfy = -Fdy
                Fx += dfx
                Fy += dfy
                Mz_raw += xri * dfy - yrj * dfx
                L_int += es * rho * (xri * uyeq - yrj * uxeq)
            else:
                u2 = 1.5 * (ux * ux + uy * uy)
                p5 = ux + uy
                p6 = -ux + uy

                fe0 = (4.0 / 9.0) * rho * (1.0 - u2)
                fe1 = (1.0 / 9.0) * rho * (1.0 + 3.0 * ux + 4.5 * ux * ux - u2)
                fe2 = (1.0 / 9.0) * rho * (1.0 + 3.0 * uy + 4.5 * uy * uy - u2)
                fe3 = (1.0 / 9.0) * rho * (1.0 - 3.0 * ux + 4.5 * ux * ux - u2)
                fe4 = (1.0 / 9.0) * rho * (1.0 - 3.0 * uy + 4.5 * uy * uy - u2)
                fe5 = (1.0 / 36.0) * rho * (1.0 + 3.0 * p5 + 4.5 * p5 * p5 - u2)
                fe6 = (1.0 / 36.0) * rho * (1.0 + 3.0 * p6 + 4.5 * p6 * p6 - u2)
                fe7 = (1.0 / 36.0) * rho * (1.0 - 3.0 * p5 + 4.5 * p5 * p5 - u2)
                fe8 = (1.0 / 36.0) * rho * (1.0 - 3.0 * p6 + 4.5 * p6 * p6 - u2)

                fn[i, j, 0] = f0 - inv_tau * (f0 - fe0)
                fn[i, j, 1] = f1 - inv_tau * (f1 - fe1)
                fn[i, j, 2] = f2 - inv_tau * (f2 - fe2)
                fn[i, j, 3] = f3 - inv_tau * (f3 - fe3)
                fn[i, j, 4] = f4 - inv_tau * (f4 - fe4)
                fn[i, j, 5] = f5 - inv_tau * (f5 - fe5)
                fn[i, j, 6] = f6 - inv_tau * (f6 - fe6)
                fn[i, j, 7] = f7 - inv_tau * (f7 - fe7)
                fn[i, j, 8] = f8 - inv_tau * (f8 - fe8)

    return Fx, Fy, Mz_raw, L_int


@njit(parallel=True)
def extract_macroscopic_kernel(fp):
    nx, ny, _ = fp.shape
    rho = np.empty((nx, ny), dtype=np.float64)
    ux = np.empty((nx, ny), dtype=np.float64)
    uy = np.empty((nx, ny), dtype=np.float64)
    for i in prange(nx):
        for j in range(ny):
            f0 = fp[i, j, 0]
            f1 = fp[i, j, 1]
            f2 = fp[i, j, 2]
            f3 = fp[i, j, 3]
            f4 = fp[i, j, 4]
            f5 = fp[i, j, 5]
            f6 = fp[i, j, 6]
            f7 = fp[i, j, 7]
            f8 = fp[i, j, 8]
            r = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
            rho[i, j] = r
            inv_r = 1.0 / r
            ux[i, j] = (f1 + f5 + f8 - f3 - f6 - f7) * inv_r
            uy[i, j] = (f2 + f5 + f6 - f4 - f7 - f8) * inv_r
    return rho, ux, uy


class LBMCylinderSolver:
    def __init__(self, config):
        self.cfg = config
        self.nx = config.nx
        self.ny = config.ny
        self.R = config.R
        self.xc = config.xc
        self.yc = config.yc
        self.tau = config.tau
        self.inv_tau = 1.0 / self.tau
        self.U0 = config.U0

        self.xr = np.arange(self.nx, dtype=np.float64) - self.xc
        self.yr = np.arange(self.ny, dtype=np.float64) - self.yc

        # Smoothed Heaviside profile H(phi) over [-chi, +chi]
        phi = np.sqrt(self.xr[:, None] ** 2 + self.yr[None, :] ** 2) - (
            self.R - config.r_shift
        )
        chi = config.chi
        H = np.where(
            phi >= chi,
            1.0,
            np.where(
                phi <= -chi,
                0.0,
                0.5 * (1.0 + phi / chi + np.sin(np.pi * phi / chi) / np.pi),
            ),
        )
        self.H = H
        self.eps_s = np.ascontiguousarray(1.0 - H, dtype=np.float64)
        solid_cols = np.where(np.any(self.eps_s > 0.0, axis=1))[0]
        self.i_s0 = int(solid_cols[0]) if len(solid_cols) > 0 else 0
        self.i_s1 = int(solid_cols[-1]) if len(solid_cols) > 0 else -1

        # Separate double buffers prevent f_m = f_mp1 pointer aliasing across steps
        self.fp = np.zeros((self.nx, self.ny, 9), dtype=np.float64)
        self.fn = np.zeros((self.nx, self.ny, 9), dtype=np.float64)
        self.step_count = 0
        self.prev_L_int = 0.0
        self.reset()

    def reset(self):
        u2 = 1.5 * self.U0 * self.U0
        for q in range(9):
            cu = CX_D2Q9[q] * self.U0
            self.fp[:, :, q] = W_D2Q9[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - u2)
        self.fn.fill(0.0)
        self.step_count = 0
        self.prev_L_int = 0.0

    def step(self, beta_omega, n_steps=1):
        Omega = beta_omega * self.U0 / self.R
        qD = 0.5 * self.U0 * self.U0 * self.cfg.ND
        qD2 = qD * self.cfg.ND
        qU3D = qD * self.U0

        Cd = np.empty(n_steps, dtype=np.float64)
        Cl = np.empty(n_steps, dtype=np.float64)
        Cm = np.empty(n_steps, dtype=np.float64)
        Cp_pos = np.empty(n_steps, dtype=np.float64)

        for k in range(n_steps):
            Fx, Fy, Mz_raw, L_int = step_guo_vp_kernel(
                self.fp,
                self.fn,
                self.eps_s,
                self.xr,
                self.yr,
                self.i_s0,
                self.i_s1,
                Omega,
                self.inv_tau,
                self.U0,
            )
            # Explicit buffer swap (avoids f_m = f_mp1 aliasing)
            self.fp, self.fn = self.fn, self.fp
            self.step_count += 1

            # Subtract internal fictitious-fluid angular momentum rate (Feng & Michaelides 2004)
            dL_dt = (L_int - self.prev_L_int) if self.step_count > 1 else 0.0
            self.prev_L_int = L_int
            Mf = Mz_raw - dL_dt

            Cd[k] = Fx / qD
            Cl[k] = Fy / qD
            Cm[k] = Mf / qD2
            Ph = -Mf * Omega
            Cp_pos[k] = (Ph if Ph > 0.0 else 0.0) / qU3D

        return Cd, Cl, Cm, Cp_pos

    def run_constant_rotation(self, alpha_cw, t_end_star, symmetric_kick=True, sample_every=5):
        self.reset()
        n_total = int(round(t_end_star * self.cfg.ND / self.U0))
        n_kick = int(round(2.0 * self.cfg.ND / self.U0))
        use_kick = symmetric_kick and (abs(alpha_cw) < 1e-12) and (self.cfg.Re >= 50.0)

        qD = 0.5 * self.U0 * self.U0 * self.cfg.ND
        qD2 = qD * self.cfg.ND
        qU3D = qD * self.U0

        n_samples = n_total // sample_every + 1
        t_star_arr = np.empty(n_samples, dtype=np.float64)
        Cd_arr = np.empty(n_samples, dtype=np.float64)
        Cl_arr = np.empty(n_samples, dtype=np.float64)
        Cm_arr = np.empty(n_samples, dtype=np.float64)
        Cp_pos_arr = np.empty(n_samples, dtype=np.float64)

        beta_target = -alpha_cw
        Omega_target = beta_target * self.U0 / self.R
        s_idx = 0

        t0 = time.perf_counter()
        for step in range(1, n_total + 1):
            if use_kick and step <= n_kick:
                t_st = step * self.U0 / self.cfg.ND
                beta_cur = 0.25 * math.sin(0.5 * math.pi * t_st)
                Omega_cur = beta_cur * self.U0 / self.R
            else:
                Omega_cur = Omega_target

            Fx, Fy, Mz_raw, L_int = step_guo_vp_kernel(
                self.fp,
                self.fn,
                self.eps_s,
                self.xr,
                self.yr,
                self.i_s0,
                self.i_s1,
                Omega_cur,
                self.inv_tau,
                self.U0,
            )
            # Explicit buffer swap (avoids f_m = f_mp1 aliasing)
            self.fp, self.fn = self.fn, self.fp
            self.step_count += 1

            dL_dt = (L_int - self.prev_L_int) if self.step_count > 1 else 0.0
            self.prev_L_int = L_int
            Mf = Mz_raw - dL_dt

            if step % sample_every == 0:
                if not (math.isfinite(Fx) and math.isfinite(Fy) and math.isfinite(Mf)):
                    raise RuntimeError(
                        f"Numerical instability at step {step} (Re={self.cfg.Re}, alpha={alpha_cw})"
                    )
                t_star_arr[s_idx] = step * self.U0 / self.cfg.ND
                Cd_arr[s_idx] = Fx / qD
                Cl_arr[s_idx] = Fy / qD
                Cm_arr[s_idx] = Mf / qD2
                Ph = -Mf * Omega_cur
                Cp_pos_arr[s_idx] = (Ph if Ph > 0.0 else 0.0) / qU3D
                s_idx += 1

        elapsed = time.perf_counter() - t0
        mlups = (n_total * self.nx * self.ny) / (1.0e6 * max(elapsed, 1e-9))

        return {
            "t_star": t_star_arr[:s_idx],
            "Cd": Cd_arr[:s_idx],
            "Cl": Cl_arr[:s_idx],
            "Cm": Cm_arr[:s_idx],
            "Cp_pos": Cp_pos_arr[:s_idx],
            "n_steps": n_total,
            "elapsed_s": elapsed,
            "mlups": mlups,
        }

    def get_surface_cp(self, n_sensors=16, dr_lattice=1.5):
        rho, _, _ = extract_macroscopic_kernel(self.fp)
        r_s = self.R + self.cfg.chi + dr_lattice
        angles = np.linspace(0.0, 2.0 * np.pi, n_sensors, endpoint=False)
        xs = self.xc + r_s * np.cos(angles)
        ys = self.yc + r_s * np.sin(angles)

        i0 = np.floor(xs).astype(np.int64)
        j0 = np.floor(ys).astype(np.int64)
        wx = xs - i0
        wy = ys - j0

        rho_s = (
            (1.0 - wx) * (1.0 - wy) * rho[i0, j0]
            + wx * (1.0 - wy) * rho[i0 + 1, j0]
            + (1.0 - wx) * wy * rho[i0, j0 + 1]
            + wx * wy * rho[i0 + 1, j0 + 1]
        )
        cs2 = 1.0 / 3.0
        q_dyn = 0.5 * self.U0 * self.U0
        return (rho_s - 1.0) * cs2 / q_dyn

    def get_macroscopic_fields(self):
        rho, ux, uy = extract_macroscopic_kernel(self.fp)
        duy_dx = np.zeros_like(uy)
        dux_dy = np.zeros_like(ux)
        duy_dx[1:-1, :] = 0.5 * (uy[2:, :] - uy[:-2, :])
        dux_dy[:, 1:-1] = 0.5 * (ux[:, 2:] - ux[:, :-2])
        vort_dimless = (duy_dx - dux_dy) * (self.cfg.ND / self.U0)
        return rho, ux / self.U0, uy / self.U0, vort_dimless


def analyze_force_history(t_star, Cd, Cl, Cm, Cp_pos, t_stat_star=None):
    if t_stat_star is None:
        t_stat_star = 0.6 * float(t_star[-1])

    mask = t_star >= t_stat_star
    if np.count_nonzero(mask) < 20:
        mask = t_star >= 0.5 * float(t_star[-1])

    tw = t_star[mask]
    cdw = Cd[mask]
    clw = Cl[mask]
    cmw = Cm[mask]
    cpw = Cp_pos[mask]

    cl_p2p = float(np.max(clw) - np.min(clw))
    if cl_p2p < 2.0e-3:
        return {
            "flow_regime": "Steady",
            "Cd_mean": float(np.mean(cdw)),
            "Cd_rms": float(np.std(cdw)),
            "Cl_mean": float(np.mean(clw)),
            "Cl_rms": float(np.std(clw)),
            "Cl_amp": 0.5 * cl_p2p,
            "Cm_mean": float(np.mean(cmw)),
            "Cp_pos_mean": float(np.mean(cpw)),
            "St": 0.0,
            "n_cycles": 0,
            "t_win_start": float(tw[0]),
            "t_win_end": float(tw[-1]),
        }

    cl_centered = clw - np.mean(clw)
    cross_idx = np.where((cl_centered[:-1] <= 0.0) & (cl_centered[1:] > 0.0))[0]

    cross_times = []
    for idx in cross_idx:
        y0 = cl_centered[idx]
        y1 = cl_centered[idx + 1]
        frac = -y0 / (y1 - y0) if (y1 - y0) != 0.0 else 0.0
        cross_times.append(tw[idx] + frac * (tw[idx + 1] - tw[idx]))

    clean_cross = []
    clean_idx = []
    for tc, ic in zip(cross_times, cross_idx):
        if not clean_cross or (tc - clean_cross[-1]) > 1.5:
            clean_cross.append(tc)
            clean_idx.append(ic)

    if len(clean_cross) >= 3:
        i_start = clean_idx[0]
        i_end = clean_idx[-1]
        n_cycles = len(clean_cross) - 1
        St = n_cycles / (clean_cross[-1] - clean_cross[0])

        cd_s = cdw[i_start:i_end]
        cl_s = clw[i_start:i_end]
        cm_s = cmw[i_start:i_end]
        cp_s = cpw[i_start:i_end]
        t_start_used = float(clean_cross[0])
        t_end_used = float(clean_cross[-1])
    else:
        n_cycles = 0
        St = 0.0
        cd_s, cl_s, cm_s, cp_s = cdw, clw, cmw, cpw
        t_start_used = float(tw[0])
        t_end_used = float(tw[-1])

    cl_mean = float(np.mean(cl_s))
    cl_rms = float(np.sqrt(np.mean((cl_s - cl_mean) ** 2)))
    cd_mean = float(np.mean(cd_s))
    cd_rms = float(np.sqrt(np.mean((cd_s - cd_mean) ** 2)))

    return {
        "flow_regime": "Periodic" if n_cycles >= 2 else "Steady",
        "Cd_mean": cd_mean,
        "Cd_rms": cd_rms,
        "Cl_mean": cl_mean,
        "Cl_rms": cl_rms,
        "Cl_amp": 0.5 * float(np.max(cl_s) - np.min(cl_s)),
        "Cm_mean": float(np.mean(cm_s)),
        "Cp_pos_mean": float(np.mean(cp_s)),
        "St": float(St),
        "n_cycles": int(n_cycles),
        "t_win_start": t_start_used,
        "t_win_end": t_end_used,
    }


if __name__ == "__main__":
    cfg = LBMCylinderConfig(ND=24, Lx_D=30.0, Ly_D=20.0, xc_D=10.0, Re=20.0, U0=0.06)
    solver = LBMCylinderSolver(cfg)
    print(f"Grid: {cfg.nx}x{cfg.ny}, ND={cfg.ND}, tau={cfg.tau:.4f}")

    for alpha_test in (0.4, 1.0):
        res = solver.run_constant_rotation(alpha_cw=alpha_test, t_end_star=50.0)
        stats = analyze_force_history(
            res["t_star"], res["Cd"], res["Cl"], res["Cm"], res["Cp_pos"], t_stat_star=35.0
        )
        print(
            f"alpha={alpha_test:.1f}: Cd={stats['Cd_mean']:.4f}, "
            f"Cl={stats['Cl_mean']:.4f}, Cm={stats['Cm_mean']:.4f} "
            f"({res['elapsed_s']:.1f} s)"
        )
