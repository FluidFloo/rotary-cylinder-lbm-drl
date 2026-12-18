# -*- coding: utf-8 -*-
"""
Plot verification figures (PDF + 350 DPI PNG) from CSV and snapshot outputs.
"""

import shutil
from pathlib import Path
import fitz
import matplotlib as mpl

USE_PGF = shutil.which("pdflatex") is not None
if USE_PGF:
    mpl.use("pgf")
else:
    mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
SNAP_DIR = ROOT_DIR / "snapshots"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COL_BLACK = "#000000"
COL_DARK = "#333333"
COL_GRAY = "#666666"
COL_BLUE = "#1f77b4"
COL_RED = "#b22222"

PLOT_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 9.8,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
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
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "axes.grid": True,
    "grid.color": "#D4D4D4",
    "grid.linestyle": "-",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.75,
    "legend.fancybox": False,
    "legend.edgecolor": "black",
    "legend.facecolor": "white",
    "legend.framealpha": 1.0,
}

if USE_PGF:
    PLOT_RC.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": "\n".join(
                [
                    r"\usepackage[utf8]{inputenc}",
                    r"\usepackage[T1]{fontenc}",
                    r"\usepackage{lmodern}",
                    r"\usepackage{amsmath,amssymb}",
                ]
            ),
        }
    )


def set_legend_border(leg):
    if leg is not None:
        leg.get_frame().set_linewidth(0.6)


def save_fig(fig, stem, dpi=350):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    pix.save(str(png_path))
    doc.close()

    print(f"Saved {pdf_path.name} and {png_path.name}")


def plot_fig1_domain():
    path = OUT_DIR / "study1_domain.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    order = ["D1_20x10", "D2_30x20", "D3_40x30", "D4_50x40"]
    labels = [
        r"$\mathrm{D1}$ ($20D\times 10D$)",
        r"$\mathrm{D2}$ ($30D\times 20D$)",
        r"$\mathbf{D3}$ ($40D\times 30D$)",
        r"$\mathrm{D4}$ ($50D\times 40D$)",
    ]

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
        x = np.arange(len(order))

        s20 = df[np.isclose(df["Re"], 20.0)].set_index("domain_label").reindex(order)
        s100 = df[np.isclose(df["Re"], 100.0)].set_index("domain_label").reindex(order)

        axes[0].plot(x, s20["Cd_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM ($Re=20,\ \alpha=1.0$)")
        axes[0].axhline(1.955, color="black", ls=":", lw=0.9, label=r"Badr et al.\ (1989), $Re=20$")
        axes[0].plot(x, s100["Cd_mean"], "ks--", lw=1.2, ms=5.2, mfc="white", mew=1.0, label=r"LBM ($Re=100,\ \alpha=1.0$)")
        axes[0].axhline(1.0979, color=COL_GRAY, ls="-.", lw=0.9, label=r"Kang et al.\ (1999), $Re=100$")

        axes[1].plot(x, s20["Cl_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM ($Re=20,\ \alpha=1.0$)")
        axes[1].axhline(2.765, color="black", ls=":", lw=0.9, label=r"Badr et al.\ (1989), $Re=20$")
        axes[1].plot(x, s100["Cl_mean"], "ks--", lw=1.2, ms=5.2, mfc="white", mew=1.0, label=r"LBM ($Re=100,\ \alpha=1.0$)")
        axes[1].axhline(2.4833, color=COL_GRAY, ls="-.", lw=0.9, label=r"Kang et al.\ (1999), $Re=100$")

        for ax, ylabel, title in [
            (axes[0], r"Mean drag coefficient, $\overline{C_D}$", r"(a) $\overline{C_D}$ versus domain size ($N_D=20$)"),
            (axes[1], r"Mean lift coefficient, $\overline{C_L}$", r"(b) $\overline{C_L}$ versus domain size ($N_D=20$)"),
        ]:
            ax.axvline(2, color=COL_GRAY, ls="--", lw=0.75)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.0)
            ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            set_legend_border(ax.legend(loc="best"))

        save_fig(fig, "fig1_domain_study")


def plot_fig2_grid_mach():
    path = OUT_DIR / "study2_grid_mach.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df_g = df[df["study"] == "Study2_Grid"]
    df_m = df[df["study"] == "Study2_Mach"]

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), layout="constrained")

        g20 = df_g[np.isclose(df_g["Re"], 20.0)].sort_values("ND")
        axes[0, 0].plot(g20["ND"], g20["Cd_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM $\overline{C_D}$")
        axes[0, 0].axhline(1.955, color="black", ls=":", lw=0.9, label=r"Badr et al.\ (1989) $C_D$")
        axes[0, 0].plot(g20["ND"], g20["Cl_mean"], "ks--", lw=1.2, ms=5.2, mfc="white", mew=1.0, label=r"LBM $\overline{C_L}$")
        axes[0, 0].axhline(2.765, color=COL_GRAY, ls="-.", lw=0.9, label=r"Badr et al.\ (1989) $C_L$")
        axes[0, 0].set(
            xlabel=r"Cylinder resolution, $N_D = D/\Delta x$",
            ylabel=r"Force coefficient",
            title=r"(a) Grid convergence ($Re=20,\ \alpha=1.0$)",
        )
        axes[0, 0].set_xticks([16, 24, 36])
        set_legend_border(axes[0, 0].legend(loc="center right", fontsize=7.6))

        g100 = df_g[np.isclose(df_g["Re"], 100.0)].sort_values("ND")
        axes[0, 1].plot(g100["ND"], g100["Cd_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM $\overline{C_D}$")
        axes[0, 1].axhline(1.34, color="black", ls=":", lw=0.9, label=r"Qu et al.\ (2013) $\overline{C_D}$")
        axes[0, 1].plot(g100["ND"], g100["Cl_rms"], "k^--", lw=1.2, ms=5.4, mfc="white", mew=1.0, label=r"LBM $C_{L,\mathrm{rms}}$")
        axes[0, 1].axhline(0.23, color=COL_GRAY, ls="--", lw=0.8, label=r"Qu et al.\ (2013) $C_{L,\mathrm{rms}}$")
        axes[0, 1].plot(g100["ND"], g100["St"], "kD-.", lw=1.1, ms=4.8, mfc=COL_GRAY, label=r"LBM $St$")
        axes[0, 1].axhline(0.165, color=COL_GRAY, ls=":", lw=0.85, label=r"Williamson (1996) $St$")
        axes[0, 1].set(
            xlabel=r"Cylinder resolution, $N_D = D/\Delta x$",
            ylabel=r"$\overline{C_D},\ C_{L,\mathrm{rms}},\ St$",
            title=r"(b) Grid convergence ($Re=100,\ \alpha=0.0$)",
        )
        axes[0, 1].set_xticks([16, 24, 36])
        set_legend_border(axes[0, 1].legend(loc="center right", ncol=2, fontsize=7.2))

        m1 = df_m[np.isclose(df_m["alpha_cw"], 1.0)].sort_values("Ma_inf")
        axes[1, 0].plot(m1["Ma_inf"], m1["Cd_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM $\overline{C_D}$")
        axes[1, 0].axhline(1.0979, color="black", ls=":", lw=0.9, label=r"Kang et al.\ (1999) $\overline{C_D}$")
        axes[1, 0].plot(m1["Ma_inf"], m1["St"], "ks--", lw=1.2, ms=5.2, mfc="white", mew=1.0, label=r"LBM $St$")
        axes[1, 0].axhline(0.1650, color=COL_GRAY, ls="-.", lw=0.9, label=r"Kang et al.\ (1999) $St$")
        axes[1, 0].set(
            xlabel=r"Free-stream lattice Mach number, $Ma_\infty = U_0 / c_s$",
            ylabel=r"$\overline{C_D},\ St$",
            title=r"(c) Mach sensitivity: $\overline{C_D}$ and $St$ ($Re=100,\ \alpha=1.0$)",
        )
        set_legend_border(axes[1, 0].legend(loc="center right", fontsize=7.6))

        axes[1, 1].plot(m1["Ma_inf"], m1["Cl_mean"], "ko-", lw=1.2, ms=5.2, mfc="black", label=r"LBM $\overline{C_L}$")
        axes[1, 1].axhline(2.4833, color="black", ls=":", lw=0.9, label=r"Kang et al.\ (1999) $\overline{C_L}$")
        axes[1, 1].plot(m1["Ma_inf"], m1["Cl_rms"], "k^--", lw=1.2, ms=5.4, mfc="white", mew=1.0, label=r"LBM $C_{L,\mathrm{rms}}$")
        axes[1, 1].set(
            xlabel=r"Free-stream lattice Mach number, $Ma_\infty = U_0 / c_s$",
            ylabel=r"$\overline{C_L},\ C_{L,\mathrm{rms}}$",
            title=r"(d) Mach sensitivity: $\overline{C_L}$ and $C_{L,\mathrm{rms}}$ ($Re=100,\ \alpha=1.0$)",
        )
        set_legend_border(axes[1, 1].legend(loc="center right", fontsize=7.6))

        save_fig(fig, "fig2_grid_mach_convergence")


def plot_fig3_re20_badr():
    path = OUT_DIR / "study3_re_alpha.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    sub = df[np.isclose(df["Re"], 20.0)].sort_values("alpha_cw")

    badr_a = np.array([0.1, 0.2, 0.4, 0.5, 1.0])
    badr_cl_steady = np.array([0.276, 0.552, 1.11, 1.39, 2.79])
    badr_cd_steady = np.array([1.99, 1.99, 1.97, 1.97, 1.91])
    badr_a_un = np.array([0.2, 0.4, 0.5, 1.0])
    badr_cl_un = np.array([0.531, 1.08, 1.34, 2.74])
    badr_cd_un = np.array([2.04, 2.02, 2.02, 2.00])

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
        nd_20 = int(sub["ND"].iloc[0]) if not sub.empty else 24

        axes[0].plot(sub["alpha_cw"], sub["Cl_mean"], "ko-", lw=1.25, ms=4.8, mfc="black", label=rf"Present LBM ($N_D={nd_20}$)")
        axes[0].plot(badr_a, badr_cl_steady, "ks", ms=5.8, mfc="white", mew=1.1, label=r"Badr et al.\ (1989), steady")
        axes[0].plot(badr_a_un, badr_cl_un, "^", color=COL_RED, ms=5.6, mfc="white", mew=1.1, label=r"Badr et al.\ (1989), unsteady limit")
        axes[0].set(
            xlabel=r"Dimensionless rotation rate, $\alpha = -\Omega R / U_\infty$",
            ylabel=r"Lift coefficient, $C_L$",
            title=r"(a) Steady lift coefficient at $Re = 20$",
        )
        set_legend_border(axes[0].legend(loc="upper left"))

        axes[1].plot(sub["alpha_cw"], sub["Cd_mean"], "ko-", lw=1.25, ms=4.8, mfc="black", label=rf"Present LBM ($N_D={nd_20}$)")
        axes[1].plot(badr_a, badr_cd_steady, "ks", ms=5.8, mfc="white", mew=1.1, label=r"Badr et al.\ (1989), steady")
        axes[1].plot(badr_a_un, badr_cd_un, "^", color=COL_RED, ms=5.6, mfc="white", mew=1.1, label=r"Badr et al.\ (1989), unsteady limit")
        axes[1].set(
            xlabel=r"Dimensionless rotation rate, $\alpha = -\Omega R / U_\infty$",
            ylabel=r"Drag coefficient, $C_D$",
            title=r"(b) Steady drag coefficient at $Re = 20$",
        )
        axes[1].set_ylim(1.45, 2.18)
        set_legend_border(axes[1].legend(loc="lower left"))

        save_fig(fig, "fig3_re20_badr_comparison")


def plot_fig4_re_alpha():
    path = OUT_DIR / "study3_re_alpha.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    styles = {
        20.0: (COL_GRAY, "o", ":", "white"),
        60.0: (COL_DARK, "s", "--", "white"),
        100.0: (COL_BLACK, "^", "-", "black"),
        160.0: (COL_BLUE, "D", "-.", "white"),
    }

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), layout="constrained")

        for Re_val, (col, mk, ls, mfc) in styles.items():
            sub = df[np.isclose(df["Re"], Re_val)].sort_values("alpha_cw")
            if sub.empty:
                continue
            lw = 1.45 if Re_val == 100.0 else 1.1
            lbl = rf"$Re = {int(Re_val)}$"
            kw = dict(color=col, marker=mk, ls=ls, lw=lw, ms=5.0, mfc=mfc, mew=1.0, label=lbl)
            axes[0, 0].plot(sub["alpha_cw"], sub["Cd_mean"], **kw)
            axes[0, 1].plot(sub["alpha_cw"], sub["Cl_mean"], **kw)
            axes[1, 0].plot(sub["alpha_cw"], sub["Cl_rms"], **kw)
            per = sub[(sub["St"] > 0.0) & (sub["Cl_rms"] >= 0.03)]
            if not per.empty:
                axes[1, 1].plot(per["alpha_cw"], per["St"], **kw)

        ref_kw = dict(marker="x", s=42, c=COL_RED, linewidths=1.2, zorder=6, label=r"Ref.\ ($Re=100$, Qu 2013 / Kang 1999)")
        axes[0, 0].scatter([0.0, 1.0], [1.34, 1.0979], **ref_kw)
        axes[0, 1].scatter([1.0], [2.4833], **ref_kw)
        axes[1, 0].scatter([0.0], [0.230], **ref_kw)
        axes[1, 1].scatter([0.0, 1.0], [0.165, 0.165], **ref_kw)

        axes[0, 0].set(xlabel=r"Rotation rate, $\alpha$", ylabel=r"Mean drag, $\overline{C_D}$", title=r"(a) Mean drag coefficient, $\overline{C_D}(\alpha)$")
        axes[0, 1].set(xlabel=r"Rotation rate, $\alpha$", ylabel=r"Mean lift, $\overline{C_L}$", title=r"(b) Mean Magnus lift coefficient, $\overline{C_L}(\alpha)$")
        axes[1, 0].set(xlabel=r"Rotation rate, $\alpha$", ylabel=r"Lift fluctuation, $C_{L,\mathrm{rms}}$", title=r"(c) Lift RMS fluctuation, $C_{L,\mathrm{rms}}(\alpha)$")
        axes[1, 1].set(xlabel=r"Rotation rate, $\alpha$", ylabel=r"Strouhal number, $St$", title=r"(d) Shedding frequency, $St(\alpha)$ (periodic regime)")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        leg = fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=5,
            fontsize=8.0,
            fancybox=False,
            edgecolor="black",
            framealpha=1.0,
        )
        set_legend_border(leg)

        save_fig(fig, "fig4_re_alpha_parametric")


def plot_fig5_wake_fields():
    alphas = [0.0, 1.0, 2.0]
    titles = [
        r"(a) $\alpha = 0.0$ (uncontrolled von K\'arm\'an vortex street)",
        r"(b) $\alpha = 1.0$ (upward-deflected periodic shedding wake)",
        r"(c) $\alpha = 2.0$ (near-critical attenuated wake, $\alpha \approx \alpha_L$)",
    ]
    snaps = [SNAP_DIR / f"wake_Re100_a{a:.1f}.npz" for a in alphas]
    if not all(p.exists() for p in snaps):
        return

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(3, 1, figsize=(7.4, 8.2), sharex=True, layout="constrained")
        norm = mpl.colors.TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
        cmap = mpl.colormaps["RdBu_r"]
        im = None

        for ax, spath, title in zip(axes, snaps, titles):
            data = np.load(spath)
            vort = data["vort_nd"]
            ND = int(data["ND"])
            Ly_D = float(data["Ly_D"])
            xc_D = float(data["xc_D"])
            yc_D = 0.5 * Ly_D

            x0, x1 = xc_D - 3.0, xc_D + 16.0
            y0, y1 = yc_D - 4.5, yc_D + 4.5
            ix0, ix1 = max(0, int(round(x0 * ND))), min(vort.shape[0], int(round(x1 * ND)) + 1)
            iy0, iy1 = max(0, int(round(y0 * ND))), min(vort.shape[1], int(round(y1 * ND)) + 1)

            sub_vort = vort[ix0:ix1, iy0:iy1].T
            # Physical domain coordinates with 1:1 aspect ratio (avoids baseline design-box extent distortion)
            extent = [ix0 / ND - xc_D, (ix1 - 1) / ND - xc_D, iy0 / ND - yc_D, (iy1 - 1) / ND - yc_D]

            im = ax.imshow(sub_vort, origin="lower", extent=extent, cmap=cmap, norm=norm, aspect="equal", interpolation="bilinear")
            cyl = Circle((0.0, 0.0), 0.5, facecolor="#D9D9D9", edgecolor="black", linewidth=0.9, zorder=5)
            ax.add_patch(cyl)
            ax.set_ylabel(r"$(y - y_c)/D$")
            ax.set_title(title)
            ax.grid(False)

        axes[-1].set_xlabel(r"$(x - x_c)/D$")
        cbar = fig.colorbar(im, ax=axes, shrink=0.84, pad=0.02)
        cbar.outline.set_linewidth(0.75)
        cbar.set_label(r"Dimensionless spanwise vorticity, $\omega_z D / U_\infty$")
        save_fig(fig, "fig5_re100_wake_fields")


def plot_fig6_time_history_re100():
    alphas = [0.0, 1.0, 2.0]
    styles = [
        (COL_BLUE, "-", r"$\alpha = 0.0$ (uncontrolled)"),
        (COL_BLACK, "-", r"$\alpha = 1.0$ (periodic shedding)"),
        (COL_RED, "--", r"$\alpha = 2.0$ (near-critical)"),
    ]
    snaps = [SNAP_DIR / f"wake_Re100_a{a:.1f}.npz" for a in alphas]
    if not all(p.exists() for p in snaps):
        return

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.5), sharex=True, layout="constrained")
        for spath, (col, ls, lbl) in zip(snaps, styles):
            d = np.load(spath)
            ts = d["t_star"]
            cd = d["Cd"]
            cl = d["Cl"]
            m = ts >= 1.0
            axes[0].plot(ts[m], cd[m], color=col, ls=ls, lw=1.15, label=lbl)
            axes[1].plot(ts[m], cl[m], color=col, ls=ls, lw=1.15, label=lbl)

        for ax in axes:
            ax.axvline(47.0, color=COL_GRAY, ls=":", lw=0.85)
            ax.set_xlim(0.0, 75.0)

        axes[0].set_ylabel(r"$C_D(t^*)$")
        axes[0].set_title(r"(a) Instantaneous drag coefficient at $Re = 100$ (domain $\mathrm{D3}$, $N_D = 24$)")
        axes[0].set_ylim(0.35, 1.75)
        set_legend_border(axes[0].legend(loc="upper right", ncol=3))

        axes[1].set_ylabel(r"$C_L(t^*)$")
        axes[1].set_xlabel(r"Convective time, $t^* = t U_\infty / D$")
        axes[1].set_title(r"(b) Instantaneous lift coefficient at $Re = 100$ (sampling window $t^* \ge 47$ right of dotted line)")
        axes[1].set_ylim(-1.6, 6.4)
        set_legend_border(axes[1].legend(loc="lower right", ncol=3))

        save_fig(fig, "fig6_cd_cl_time_history_re100")


def plot_fig7_time_history_re20():
    alphas = [0.4, 1.0]
    styles = [
        (COL_BLUE, "-", r"$\alpha = 0.4$"),
        (COL_BLACK, "--", r"$\alpha = 1.0$"),
    ]
    snaps = [SNAP_DIR / f"wake_Re20_a{a:.1f}.npz" for a in alphas]
    if not all(p.exists() for p in snaps):
        return

    with mpl.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
        for spath, (col, ls, lbl) in zip(snaps, styles):
            d = np.load(spath)
            ts = d["t_star"]
            cd = d["Cd"]
            cl = d["Cl"]
            m = ts >= 0.5
            axes[0].plot(ts[m], cd[m], color=col, ls=ls, lw=1.25, label=lbl)
            axes[1].plot(ts[m], cl[m], color=col, ls=ls, lw=1.25, label=lbl)

        for ax in axes:
            ax.axvline(25.0, color=COL_GRAY, ls=":", lw=0.85)
            ax.set_xlim(0.0, 35.0)
            ax.set_xlabel(r"Convective time, $t^* = t U_\infty / D$")

        axes[0].set_ylabel(r"$C_D(t^*)$")
        axes[0].set_title(r"(a) Drag time history at $Re = 20$")
        axes[0].set_ylim(1.55, 2.95)
        set_legend_border(axes[0].legend(loc="upper right"))

        axes[1].set_ylabel(r"$C_L(t^*)$")
        axes[1].set_title(r"(b) Lift time history at $Re = 20$")
        set_legend_border(axes[1].legend(loc="lower right"))

        save_fig(fig, "fig7_cd_cl_time_history_re20")


if __name__ == "__main__":
    plot_fig1_domain()
    plot_fig2_grid_mach()
    plot_fig3_re20_badr()
    plot_fig4_re_alpha()
    plot_fig5_wake_fields()
    plot_fig6_time_history_re100()
    plot_fig7_time_history_re20()
