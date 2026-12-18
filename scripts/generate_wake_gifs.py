# -*- coding: utf-8 -*-
"""
Generate animated GIFs of the wake vorticity, velocity magnitude, and force
coefficients at Re = 100 (domain D3: 40D x 30D, ND = 24, U0 = 0.075).
"""

import io
import math
import sys
import time
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.lbm_cylinder_solver import LBMCylinderConfig, LBMCylinderSolver, step_guo_vp_kernel

FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GIF_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "axes.linewidth": 0.8,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
}


def simulate_and_capture(cfg, alpha_cw, t_capture_start=46.0, t_capture_end=57.66, n_frames=42):
    solver = LBMCylinderSolver(cfg)
    solver.reset()

    ND = cfg.ND
    U0 = cfg.U0
    n_total = int(round(t_capture_end * ND / U0))
    n_kick = int(round(2.0 * ND / U0))
    use_kick = (abs(alpha_cw) < 1e-12) and (cfg.Re >= 50.0)

    frame_steps = np.linspace(
        int(round(t_capture_start * ND / U0)),
        n_total,
        n_frames,
    ).astype(int)
    frame_step_set = set(int(s) for s in frame_steps)

    xc_D = cfg.xc_D
    yc_D = 0.5 * cfg.Ly_D
    ix0 = max(0, int(round((xc_D - 3.0) * ND)))
    ix1 = min(cfg.nx, int(round((xc_D + 16.0) * ND)) + 1)
    iy0 = max(0, int(round((yc_D - 4.5) * ND)))
    iy1 = min(cfg.ny, int(round((yc_D + 4.5) * ND)) + 1)
    extent = [ix0 / ND - xc_D, (ix1 - 1) / ND - xc_D, iy0 / ND - yc_D, (iy1 - 1) / ND - yc_D]

    qD = 0.5 * U0 * U0 * ND
    beta_target = -alpha_cw
    Omega_target = beta_target * U0 / cfg.R

    ts_hist = []
    cd_hist = []
    cl_hist = []

    frame_times = []
    vort_frames = []
    vmag_frames = []

    t0 = time.perf_counter()
    for step in range(1, n_total + 1):
        if use_kick and step <= n_kick:
            t_st = step * U0 / ND
            Omega_cur = (0.25 * math.sin(0.5 * math.pi * t_st)) * U0 / cfg.R
        else:
            Omega_cur = Omega_target

        Fx, Fy, _, L_int = step_guo_vp_kernel(
            solver.fp,
            solver.fn,
            solver.eps_s,
            solver.xr,
            solver.yr,
            solver.i_s0,
            solver.i_s1,
            Omega_cur,
            solver.inv_tau,
            solver.U0,
        )
        solver.fp, solver.fn = solver.fn, solver.fp
        solver.step_count += 1
        solver.prev_L_int = L_int

        if step % 8 == 0 or step in frame_step_set:
            t_cur = step * U0 / ND
            ts_hist.append(t_cur)
            cd_hist.append(Fx / qD)
            cl_hist.append(Fy / qD)

        if step in frame_step_set:
            _, ux_nd, uy_nd, vort_nd = solver.get_macroscopic_fields()
            vmag = np.sqrt(ux_nd[ix0:ix1, iy0:iy1] ** 2 + uy_nd[ix0:ix1, iy0:iy1] ** 2).T.astype(np.float32)
            vort = vort_nd[ix0:ix1, iy0:iy1].T.astype(np.float32)
            frame_times.append(step * U0 / ND)
            vort_frames.append(vort)
            vmag_frames.append(vmag)

    elapsed = time.perf_counter() - t0
    mlups = (n_total * cfg.nx * cfg.ny) / (1.0e6 * max(elapsed, 1e-9))
    print(f"Captured {len(frame_times)} frames for alpha={alpha_cw:.1f} in {elapsed:.1f}s ({mlups:.1f} MLUPS)")

    return {
        "alpha": alpha_cw,
        "extent": extent,
        "ts": np.array(ts_hist),
        "cd": np.array(cd_hist),
        "cl": np.array(cl_hist),
        "frame_times": np.array(frame_times),
        "vort_frames": vort_frames,
        "vmag_frames": vmag_frames,
    }


def fig_to_pil(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, stem, duration_ms=55):
    out_path = FIG_DIR / f"{stem}.gif"
    pal_img = frames[len(frames) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q_frames = [f.quantize(palette=pal_img, dither=Image.Dither.NONE) for f in frames]
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path.name} ({len(frames)} frames)")
    return out_path


def render_single_case_gif(data, stem):
    alpha = float(data["alpha"])
    extent = data["extent"]
    ts = data["ts"]
    cd = data["cd"]
    cl = data["cl"]
    ftimes = data["frame_times"]
    vorts = data["vort_frames"]
    vmags = data["vmag_frames"]

    t_min, t_max = float(ftimes[0]), float(ftimes[-1])
    m_win = (ts >= t_min - 6.0) & (ts <= t_max)

    pil_frames = []
    norm_vort = mpl.colors.TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    norm_vmag = mpl.colors.Normalize(vmin=0.0, vmax=max(1.65, 1.15 + 0.55 * alpha))

    with mpl.rc_context(GIF_RC):
        for tk, vort_k, vmag_k in zip(ftimes, vorts, vmags):
            fig = plt.figure(figsize=(6.7, 7.1), layout="constrained")
            gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.15, 0.85])
            ax_v = fig.add_subplot(gs[0])
            ax_u = fig.add_subplot(gs[1], sharex=ax_v)
            ax_f = fig.add_subplot(gs[2])

            im1 = ax_v.imshow(vort_k, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_vort, aspect="equal", interpolation="bilinear")
            ax_v.add_patch(Circle((0.0, 0.0), 0.5, facecolor="#D9D9D9", edgecolor="black", lw=0.9, zorder=5))
            ax_v.set_ylabel(r"$(y - y_c)/D$")
            ax_v.set_title(rf"(a) Spanwise vorticity $\omega_z D / U_\infty$ ($Re = 100,\ \alpha = {alpha:.1f},\ t^* = {tk:.2f}$)")
            cb1 = fig.colorbar(im1, ax=ax_v, pad=0.015, fraction=0.026)
            cb1.set_label(r"$\omega_z D / U_\infty$")

            im2 = ax_u.imshow(vmag_k, origin="lower", extent=extent, cmap="RdBu_r", norm=norm_vmag, aspect="equal", interpolation="bilinear")
            ax_u.add_patch(Circle((0.0, 0.0), 0.5, facecolor="#D9D9D9", edgecolor="black", lw=0.9, zorder=5))
            ax_u.set_ylabel(r"$(y - y_c)/D$")
            ax_u.set_xlabel(r"$(x - x_c)/D$")
            ax_u.set_title(r"(b) Dimensionless velocity magnitude $|\mathbf{u}| / U_\infty$")
            cb2 = fig.colorbar(im2, ax=ax_u, pad=0.015, fraction=0.026)
            cb2.set_label(r"$|\mathbf{u}| / U_\infty$")

            ax_f.grid(True, color="#D4D4D4", lw=0.45)
            ax_f.plot(ts[m_win], cd[m_win], color="#000000", lw=1.2, label=r"$C_D(t^*)$")
            ax_f.plot(ts[m_win], cl[m_win], color="#1f77b4", lw=1.2, ls="--", label=r"$C_L(t^*)$")

            idx_cur = int(np.argmin(np.abs(ts - tk)))
            ax_f.plot(ts[idx_cur], cd[idx_cur], "ko", ms=5.0)
            ax_f.plot(ts[idx_cur], cl[idx_cur], "o", color="#1f77b4", ms=5.0)
            ax_f.axvline(tk, color="#666666", ls=":", lw=0.8)
            ax_f.set_xlim(float(ts[m_win][0]), t_max)
            ax_f.set_xlabel(r"Convective time, $t^* = t U_\infty / D$")
            ax_f.set_ylabel(r"$C_D,\ C_L$")
            ax_f.set_title(rf"(c) Force coefficients: $C_D = {cd[idx_cur]:.3f}$, $C_L = {cl[idx_cur]:.3f}$")
            leg = ax_f.legend(loc="upper left", ncol=2, fancybox=False, edgecolor="black", framealpha=1.0)
            leg.get_frame().set_linewidth(0.6)

            pil_frames.append(fig_to_pil(fig, dpi=125))
            plt.close(fig)

    return save_gif(pil_frames, stem, duration_ms=55)


def render_three_regime_gif(datasets, stem):
    ftimes = datasets[0]["frame_times"]
    extent = datasets[0]["extent"]
    norm_vort = mpl.colors.TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    titles = [
        "(a) $\\alpha = 0.0$ (uncontrolled von K\u00e1rm\u00e1n vortex street)",
        r"(b) $\alpha = 1.0$ (upward-deflected periodic shedding wake)",
        r"(c) $\alpha = 2.0$ (near-critical attenuated wake, $\alpha \approx \alpha_L$)",
    ]

    pil_frames = []
    with mpl.rc_context(GIF_RC):
        for k in range(len(ftimes)):
            tk = float(ftimes[k])
            fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.6), sharex=True, layout="constrained")
            im = None
            for ax, d, ttl in zip(axes, datasets, titles):
                im = ax.imshow(
                    d["vort_frames"][k],
                    origin="lower",
                    extent=extent,
                    cmap="RdBu_r",
                    norm=norm_vort,
                    aspect="equal",
                    interpolation="bilinear",
                )
                ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="#D9D9D9", edgecolor="black", lw=0.9, zorder=5))
                ax.set_ylabel(r"$(y - y_c)/D$")
                ax.set_title(rf"{ttl} — $t^* = {tk:.2f}$")
            axes[-1].set_xlabel(r"$(x - x_c)/D$")
            cbar = fig.colorbar(im, ax=axes, shrink=0.84, pad=0.02)
            cbar.outline.set_linewidth(0.75)
            cbar.set_label(r"Dimensionless spanwise vorticity, $\omega_z D / U_\infty$")

            pil_frames.append(fig_to_pil(fig, dpi=125))
            plt.close(fig)

    return save_gif(pil_frames, stem, duration_ms=55)


if __name__ == "__main__":
    cfg = LBMCylinderConfig(ND=24, Lx_D=40.0, Ly_D=30.0, xc_D=12.0, Re=100.0, U0=0.075)
    _ = LBMCylinderSolver(cfg).step(0.0, 2)

    d0 = simulate_and_capture(cfg, alpha_cw=0.0, t_capture_start=46.0, t_capture_end=57.66, n_frames=42)
    d1 = simulate_and_capture(cfg, alpha_cw=1.0, t_capture_start=46.0, t_capture_end=57.66, n_frames=42)
    d2 = simulate_and_capture(cfg, alpha_cw=2.0, t_capture_start=46.0, t_capture_end=57.66, n_frames=42)

    render_single_case_gif(d0, "anim1_re100_alpha0.0_karman_street")
    render_single_case_gif(d1, "anim2_re100_alpha1.0_rotating_wake")
    render_three_regime_gif([d0, d1, d2], "anim3_re100_wake_comparison_a0_a1_a2")
