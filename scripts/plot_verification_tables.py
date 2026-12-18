# -*- coding: utf-8 -*-
"""
Build LaTeX booktabs verification tables (.tex, .pdf, and 400 DPI .png)
from study1_domain.csv, study2_grid_mach.csv, and study3_re_alpha.csv.
"""

import shutil
import subprocess
from pathlib import Path
import fitz
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
BUILD_DIR = FIG_DIR / "_latex_build"
FIG_DIR.mkdir(parents=True, exist_ok=True)
BUILD_DIR.mkdir(parents=True, exist_ok=True)

PREAMBLE = r"""\documentclass[10pt,border=14pt,varwidth=26in]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,mathtools}
\usepackage[table]{xcolor}
\usepackage{array}
\usepackage{booktabs}
\usepackage{threeparttable}
\usepackage{caption}

\definecolor{hlrow}{gray}{0.90}

\captionsetup[table]{
  labelfont=bf,
  textfont=normalfont,
  labelsep=period,
  justification=raggedright,
  singlelinecheck=false,
  skip=5pt
}

\setlength{\aboverulesep}{0pt}
\setlength{\belowrulesep}{0pt}
\renewcommand{\arraystretch}{1.32}
\newcommand{\hdrstrut}{\rule[-0.65ex]{0pt}{2.65ex}}
"""


def fmt_signed(val, decimals=2):
    if abs(val) < 0.5 * 10 ** (-decimals):
        return f"0.{'0' * decimals}"
    sign = "+" if val > 0 else "-"
    return f"${sign}{abs(val):.{decimals}f}$"


def fmt_num(val, decimals=4, signed_zero_clean=True):
    if signed_zero_clean and abs(val) < 0.5 * 10 ** (-decimals):
        val = 0.0
    if val < 0:
        return f"$-{abs(val):.{decimals}f}$"
    return f"${val:.{decimals}f}$"


def compile_tex_to_pdf_and_png(stem, tex_body, dpi=400):
    tex_path = FIG_DIR / f"{stem}.tex"
    tex_path.write_text(tex_body, encoding="utf-8")

    tectonic = shutil.which("tectonic")
    pdflatex = shutil.which("pdflatex")

    if tectonic:
        cmd = [tectonic, "-X", "compile", str(tex_path), "--outdir", str(BUILD_DIR)]
    elif pdflatex:
        cmd = [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={BUILD_DIR}",
            str(tex_path),
        ]
    else:
        raise RuntimeError("No LaTeX compiler (tectonic or pdflatex) found on PATH.")

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"LaTeX build failed for {tex_path.name}:\n{res.stdout}\n{res.stderr}")

    built_pdf = BUILD_DIR / f"{stem}.pdf"
    out_pdf = FIG_DIR / f"{stem}.pdf"
    out_png = FIG_DIR / f"{stem}.png"
    shutil.copy2(built_pdf, out_pdf)

    doc = fitz.open(str(out_pdf))
    zoom = dpi / 72.0
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    pix.save(str(out_png))
    doc.close()

    print(f"Compiled {stem}.tex -> {out_pdf.name}, {out_png.name}")
    return out_png


def build_table1_domain_and_grid():
    df1 = pd.read_csv(OUT_DIR / "study1_domain.csv")
    df2 = pd.read_csv(OUT_DIR / "study2_grid_mach.csv")

    order = ["D1_20x10", "D2_30x20", "D3_40x30", "D4_50x40"]
    s20 = df1[np.isclose(df1["Re"], 20.0)].set_index("domain_label").reindex(order)
    s100 = df1[np.isclose(df1["Re"], 100.0)].set_index("domain_label").reindex(order)

    cd100_ref = float(s100.loc["D4_50x40", "Cd_mean"])
    cl100_ref = float(s100.loc["D4_50x40", "Cl_mean"])

    label_map = {
        "D1_20x10": r"$\mathrm{D1}$ (initial)",
        "D2_30x20": r"$\mathrm{D2}$",
        "D3_40x30": r"\textbf{D3}$^{\dagger}$ \textbf{(selected)}",
        "D4_50x40": r"$\mathrm{D4}$ (reference)",
    }

    rows_1a = []
    for d in order:
        r20 = s20.loc[d]
        r100 = s100.loc[d]
        lx, ly = int(r100["Lx_D"]), int(r100["Ly_D"])
        xc = int(r100["xc_D"])
        blk = float(r100["blockage_pct"])
        nx, ny = int(r100["nx"]), int(r100["ny"])

        if d == "D4_50x40":
            dcd_str = r"---"
            dcl_str = r"---"
        else:
            dcd = 100.0 * (float(r100["Cd_mean"]) - cd100_ref) / cd100_ref
            dcl = 100.0 * (float(r100["Cl_mean"]) - cl100_ref) / cl100_ref
            dcd_str = fmt_signed(dcd, 2)
            dcl_str = fmt_signed(dcl, 2)

        prefix = r"\rowcolor{hlrow} " if d == "D3_40x30" else ""
        rows_1a.append(
            f"{prefix}{label_map[d]} & ${lx}D \\times {ly}D$ & ${xc}$ & ${blk:.2f}$ & "
            f"${nx} \\times {ny}$ & {fmt_num(r20['Cd_mean'])} & {fmt_num(r20['Cl_mean'])} & "
            f"{fmt_num(r100['Cd_mean'])} & {dcd_str} & {fmt_num(r100['Cl_mean'])} & {dcl_str} & "
            f"{fmt_num(r100['St'])} \\\\"
        )

    g20 = df2[(df2["study"] == "Study2_Grid") & (np.isclose(df2["Re"], 20.0))].sort_values("ND")
    g100 = df2[(df2["study"] == "Study2_Grid") & (np.isclose(df2["Re"], 100.0))].sort_values("ND")
    m100 = df2[df2["study"] == "Study2_Mach"].sort_values("U0")

    # First-order (p = 1) Richardson extrapolation on r = 36 / 24 = 1.5
    r_ratio = 1.5
    r20_24 = g20[g20["ND"] == 24].iloc[0]
    r20_36 = g20[g20["ND"] == 36].iloc[0]
    cd20_inf = float(r20_36["Cd_mean"]) + (float(r20_36["Cd_mean"]) - float(r20_24["Cd_mean"])) / (r_ratio - 1.0)
    cl20_inf = float(r20_36["Cl_mean"]) + (float(r20_36["Cl_mean"]) - float(r20_24["Cl_mean"])) / (r_ratio - 1.0)
    cm20_inf = float(r20_36["Cm_mean"]) + (float(r20_36["Cm_mean"]) - float(r20_24["Cm_mean"])) / (r_ratio - 1.0)

    rows_1b = []
    for i, (_, r) in enumerate(g20.iterrows()):
        nd = int(r["ND"])
        is_sel = nd == 24
        prefix = r"\rowcolor{hlrow} " if is_sel else ""
        nd_str = rf"$\mathbf{{{nd}}}^{{\dagger}}$" if is_sel else f"${nd}$"
        label = r"Grid ($Re = 20,\ \alpha = 1.0$)" if i == 0 else ""
        rows_1b.append(
            f"{prefix}{label} & {nd_str} & ${int(r['nx'])} \\times {int(r['ny'])}$ & "
            f"${r['U0']:.3f}$ & ${r['Ma_inf']:.4f}$ & ${r['tau']:.4f}$ & "
            f"{fmt_num(r['Cd_mean'])} & {fmt_num(r['Cl_mean'])} & --- & "
            f"{fmt_num(r['Cm_mean'])} & Steady \\\\"
        )
    rows_1b.append(
        rf"\emph{{Richardson extrap.}}$^{{\mathrm{{a}}}}$ & $\infty$ & --- & "
        rf"$0.075$ & $0.1299$ & --- & {fmt_num(cd20_inf)} & {fmt_num(cl20_inf)} & --- & "
        rf"{fmt_num(cm20_inf)} & Steady \\"
    )
    rows_1b.append(r"\midrule")

    for i, (_, r) in enumerate(g100.iterrows()):
        nd = int(r["ND"])
        is_sel = nd == 24
        prefix = r"\rowcolor{hlrow} " if is_sel else ""
        nd_str = rf"$\mathbf{{{nd}}}^{{\dagger}}$" if is_sel else f"${nd}$"
        label = r"Grid ($Re = 100,\ \alpha = 0.0$)" if i == 0 else ""
        rows_1b.append(
            f"{prefix}{label} & {nd_str} & ${int(r['nx'])} \\times {int(r['ny'])}$ & "
            f"${r['U0']:.3f}$ & ${r['Ma_inf']:.4f}$ & ${r['tau']:.4f}$ & "
            f"{fmt_num(r['Cd_mean'])} & {fmt_num(r['Cl_mean'])} & {fmt_num(r['Cl_rms'])} & "
            f"{fmt_num(r['Cm_mean'])} & {fmt_num(r['St'])} \\\\"
        )
    rows_1b.append(r"\midrule")

    for i, (_, r) in enumerate(m100.iterrows()):
        u0 = float(r["U0"])
        is_sel = np.isclose(u0, 0.075)
        prefix = r"\rowcolor{hlrow} " if is_sel else ""
        u0_str = rf"$\mathbf{{{u0:.3f}}}^{{\dagger}}$" if is_sel else f"${u0:.3f}$"
        label = r"Mach ($Re = 100,\ \alpha = 1.0$)" if i == 0 else ""
        rows_1b.append(
            f"{prefix}{label} & ${int(r['ND'])}$ & ${int(r['nx'])} \\times {int(r['ny'])}$ & "
            f"{u0_str} & ${r['Ma_inf']:.4f}$ & ${r['tau']:.4f}$ & "
            f"{fmt_num(r['Cd_mean'])} & {fmt_num(r['Cl_mean'])} & {fmt_num(r['Cl_rms'])} & "
            f"{fmt_num(r['Cm_mean'])} & {fmt_num(r['St'])} \\\\"
        )

    tex = (
        PREAMBLE
        + r"""
\begin{document}
\setcounter{table}{0}%
\renewcommand{\thetable}{1a}%
\begin{threeparttable}
\captionsetup{type=table}
\caption{Computational domain independence study for a steadily rotating circular cylinder at $\alpha = -\Omega R / U_\infty = 1.0$ ($N_D = D/\Delta x = 20$, $U_0 = 0.075$, $Ma_\infty = U_0/c_s = 0.1299$).}
\begin{tabular}{l c c r c r r r r r r r}
\toprule
 & & & & & \multicolumn{2}{c}{\hdrstrut $Re = 20$ (steady)} & \multicolumn{5}{c}{\hdrstrut $Re = 100$ (periodic vortex shedding)} \\
\cmidrule(lr){6-7}\cmidrule(lr){8-12}
\hdrstrut Domain & $L_x \times L_y$ & $x_c / D$ & $D/L_y$ (\%) & $N_x \times N_y$ & $\overline{C_D}$ & $\overline{C_L}$ & $\overline{C_D}$ & $\delta\overline{C_D}$ (\%) & $\overline{C_L}$ & $\delta\overline{C_L}$ (\%) & $St$ \\
\midrule
"""
        + "\n".join(rows_1a)
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item \rule{0pt}{2.4ex}$\delta\overline{C_D}$ and $\delta\overline{C_L}$ denote relative percentage differences with respect to the largest domain $\mathrm{D4}$ ($50D \times 40D$).
\item $^{\dagger}$Highlighted domain $\mathrm{D3}$ ($40D \times 30D$, blockage $D/L_y = 3.33\%$) is selected for all subsequent studies ($|\delta\overline{C_D}| = 0.17\%$, $|\delta\overline{C_L}| = 0.05\%$ at $Re = 100$).
\end{tablenotes}
\end{threeparttable}

\par\vspace{18pt}\par

\setcounter{table}{0}%
\renewcommand{\thetable}{1b}%
\begin{threeparttable}
\captionsetup{type=table}
\caption{Grid convergence ($r = 1.5$) and lattice Mach-number sensitivity on the selected domain $\mathrm{D3}$ ($40D \times 30D$, $x_c / D = 12$).}
\begin{tabular}{l c c r r r r r r r c}
\toprule
\hdrstrut Test series & $N_D$ & $N_x \times N_y$ & $U_0$ & $Ma_\infty$ & $\tau$ & $\overline{C_D}$ & $\overline{C_L}$ & $C_{L,\mathrm{rms}}$ & $\overline{C_M}$ & $St$ \\
\midrule
"""
        + "\n".join(rows_1b)
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item \rule{0pt}{2.4ex}$^{\dagger}$Highlighted rows denote the baseline resolution and lattice speed ($N_D = 24$, $U_0 = 0.075$) adopted for the parametric sweep; at $Re = 100,\ \alpha = 0.0$, refining from $N_D = 24$ to $N_D = 36$ alters $\overline{C_D}$ by $0.29\%$, $C_{L,\mathrm{rms}}$ by $0.41\%$, and $St$ by $0.17\%$.
\item $^{\mathrm{a}}$First-order ($p = 1$) diffuse-interface Richardson extrapolation $f_\infty = f_{36} + (f_{36} - f_{24})/(r - 1)$ with $r = 1.5$ (cf.\ Badr et al.\ 1989: $C_D = 1.91\text{--}2.00$, $C_L = 2.74\text{--}2.79$).
\end{tablenotes}
\end{threeparttable}
\end{document}
"""
    )
    return compile_tex_to_pdf_and_png("table1_domain_and_grid_study", tex)


def build_table2_re_alpha_sweep():
    df3 = pd.read_csv(OUT_DIR / "study3_re_alpha.csv")
    rows = []
    prev_re = None

    for _, r in df3.iterrows():
        re_cur = int(r["Re"])
        a_val = float(r["alpha_cw"])
        if prev_re is not None and re_cur != prev_re:
            rows.append(r"\midrule")
            re_cell = f"${re_cur}$"
        elif prev_re is None:
            re_cell = f"${re_cur}$"
        else:
            re_cell = ""
        prev_re = re_cur

        if r["flow_regime"] == "Steady" or float(r["Cl_rms"]) < 0.005:
            regime = "Suppressed (steady)" if (a_val >= 1.5 and re_cur >= 60) else "Steady"
            st_str = "---"
        elif float(r["Cl_rms"]) < 0.03:
            regime = "Near-suppressed"
            st_str = f"$({r['St']:.4f})$"
        else:
            regime = "Periodic shedding"
            st_str = f"${r['St']:.4f}$"

        beta_val = 0.0 if abs(float(r["beta_omega_ccw"])) < 1e-9 else float(r["beta_omega_ccw"])
        beta_str = "$0.0$" if beta_val == 0.0 else f"$-{abs(beta_val):.1f}$"

        is_hl = re_cur == 100 and (np.isclose(a_val, 0.0) or np.isclose(a_val, 1.5))
        prefix = r"\rowcolor{hlrow} " if is_hl else ""
        a_str = rf"$\mathbf{{{a_val:.1f}}}^{{\dagger}}$" if is_hl else f"${a_val:.1f}$"

        rows.append(
            f"{prefix}{re_cell} & {a_str} & {beta_str} & ${r['tau']:.4f}$ & {regime} & "
            f"{fmt_num(r['Cd_mean'])} & {fmt_num(r['Cd_rms'])} & "
            f"{fmt_num(r['Cl_mean'])} & {fmt_num(r['Cl_rms'])} & "
            f"{fmt_num(r['Cm_mean'])} & {fmt_num(r['Cp_pos_mean'])} & {st_str} \\\\"
        )

    tex = (
        PREAMBLE
        + r"""
\begin{document}
\setcounter{table}{1}%
\begin{threeparttable}
\captionsetup{type=table}
\caption{Parametric variation of force, torque, and power coefficients and Strouhal number with Reynolds number $Re$ and rotation rate $\alpha$ on domain $\mathrm{D3}$ ($40D \times 30D$, $N_D = 24$, $U_0 = 0.075$).}
\begin{tabular}{c r r r l r r r r r r c}
\toprule
\hdrstrut $Re$ & $\alpha$ & $\beta_\Omega$ & $\tau$ & Wake regime & $\overline{C_D}$ & $C_{D,\mathrm{rms}}$ & $\overline{C_L}$ & $C_{L,\mathrm{rms}}$ & $\overline{C_M}$ & $\overline{C_{P,+}}$ & $St$ \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item \rule{0pt}{2.4ex}Sign convention: $\alpha = -\Omega R / U_\infty > 0$ denotes clockwise rotation yielding $\overline{C_L} > 0$ (Badr et al.\ 1989; Kang, Choi \& Lee 1999); $\beta_\Omega = \Omega R / U_\infty = -\alpha$ denotes the counter-clockwise rotation convention ($\Omega > 0$ counter-clockwise). Positive hydrodynamic actuation power is $C_{P,+} = \max(0, -M_f \Omega)/(\tfrac{1}{2}\rho_\infty U_\infty^3 D)$. Parenthesized Strouhal value at $(Re, \alpha) = (100, 2.2)$ indicates a weakly decaying residual oscillation ($C_{L,\mathrm{rms}} = 0.0217$).
\item $^{\dagger}$Highlighted rows mark the uncontrolled $Re = 100$ DRL normalization baseline ($\overline{C_{D,0}} = 1.3639$, $C_{L,\mathrm{rms},0} = 0.2421$, $St_0 = 0.1715$) and the proposed action-limit bound $|\beta_{\max}| = 1.5$ where vortex shedding remains active ($C_{L,\mathrm{rms}} = 0.2261$).
\end{tablenotes}
\end{threeparttable}
\end{document}
"""
    )
    return compile_tex_to_pdf_and_png("table2_re_alpha_parametric_sweep", tex)


def build_table3_literature_comparison():
    df2 = pd.read_csv(OUT_DIR / "study2_grid_mach.csv")
    df3 = pd.read_csv(OUT_DIR / "study3_re_alpha.csv")

    def get3(re_v, a_v):
        return df3[(np.isclose(df3["Re"], re_v)) & (np.isclose(df3["alpha_cw"], a_v))].iloc[0]

    r20_01 = get3(20, 0.1)
    r20_02 = get3(20, 0.2)
    r20_04 = get3(20, 0.4)
    r20_05 = get3(20, 0.5)
    r20_10_g24 = get3(20, 1.0)
    r20_10_g36 = df2[(df2["study"] == "Study2_Grid") & (df2["ND"] == 36) & (np.isclose(df2["Re"], 20.0))].iloc[0]

    r_ratio = 1.5
    cd20_inf = float(r20_10_g36["Cd_mean"]) + (float(r20_10_g36["Cd_mean"]) - float(r20_10_g24["Cd_mean"])) / (r_ratio - 1.0)
    cl20_inf = float(r20_10_g36["Cl_mean"]) + (float(r20_10_g36["Cl_mean"]) - float(r20_10_g24["Cl_mean"])) / (r_ratio - 1.0)

    r60_00 = get3(60, 0.0)
    r60_10 = get3(60, 1.0)
    r100_00_g36 = df2[(df2["study"] == "Study2_Grid") & (df2["ND"] == 36) & (np.isclose(df2["Re"], 100.0))].iloc[0]
    r100_10_u05 = df2[(df2["study"] == "Study2_Mach") & (np.isclose(df2["U0"], 0.05))].iloc[0]
    r160_00 = get3(160, 0.0)

    def pct(val, ref):
        return fmt_signed(100.0 * (val - ref) / ref, 1)

    rows = [
        f"Badr et al.\\ (1989), Tables 3--4 & $20$ & $0.1$ & $1.990$ & ${r20_01['Cd_mean']:.3f}$ & {pct(r20_01['Cd_mean'], 1.990)} & $\\overline{{C_L}} = 0.276$ & ${r20_01['Cl_mean']:.3f}$ & {pct(r20_01['Cl_mean'], 0.276)}$^{{\\mathrm{{a}}}}$ & Steady & Steady \\\\",
        f"Badr et al.\\ (1989), unsteady limit & $20$ & $0.2$ & $2.040$ & ${r20_02['Cd_mean']:.3f}$ & {pct(r20_02['Cd_mean'], 2.040)} & $\\overline{{C_L}} = 0.531$ & ${r20_02['Cl_mean']:.3f}$ & {pct(r20_02['Cl_mean'], 0.531)}$^{{\\mathrm{{a}}}}$ & Steady & Steady \\\\",
        f"Badr et al.\\ (1989), unsteady limit & $20$ & $0.4$ & $2.020$ & ${r20_04['Cd_mean']:.3f}$ & {pct(r20_04['Cd_mean'], 2.020)} & $\\overline{{C_L}} = 1.080$ & ${r20_04['Cl_mean']:.3f}$ & {pct(r20_04['Cl_mean'], 1.080)}$^{{\\mathrm{{a}}}}$ & Steady & Steady \\\\",
        f"Badr et al.\\ (1989), unsteady limit & $20$ & $0.5$ & $2.020$ & ${r20_05['Cd_mean']:.3f}$ & {pct(r20_05['Cd_mean'], 2.020)} & $\\overline{{C_L}} = 1.340$ & ${r20_05['Cl_mean']:.3f}$ & {pct(r20_05['Cl_mean'], 1.340)}$^{{\\mathrm{{a}}}}$ & Steady & Steady \\\\",
        f"Badr et al.\\ (1989) [$N_D = 36$] & $20$ & $1.0$ & $1.91\\text{{--}}2.00$ & ${r20_10_g36['Cd_mean']:.3f}$ & {pct(r20_10_g36['Cd_mean'], 1.955)} & $\\overline{{C_L}} = 2.74\\text{{--}}2.79$ & ${r20_10_g36['Cl_mean']:.3f}$ & {pct(r20_10_g36['Cl_mean'], 2.765)}$^{{\\mathrm{{a}}}}$ & Steady & Steady \\\\",
        f"Badr et al.\\ (1989) [Richardson $N_D \\to \\infty$] & $20$ & $1.0$ & $1.91\\text{{--}}2.00$ & ${cd20_inf:.3f}$ & {pct(cd20_inf, 1.955)} & $\\overline{{C_L}} = 2.74\\text{{--}}2.79$ & ${cl20_inf:.3f}$ & {pct(cl20_inf, 2.765)} & Steady & Steady \\\\",
        r"\midrule",
        f"Badr et al.\\ (1989); Kang et al.\\ (1999) & $60$ & $0.0$ & $1.390$ & ${r60_00['Cd_mean']:.3f}$ & {pct(r60_00['Cd_mean'], 1.390)} & $\\overline{{C_L}} = 0.000$ & ${abs(r60_00['Cl_mean']):.3f}$ & --- & $0.136\\text{{--}}0.140$ & ${r60_00['St']:.4f}$ \\\\",
        f"Kang, Choi \\& Lee (1999) & $60$ & $1.0$ & $\\approx 1.180$ & ${r60_10['Cd_mean']:.3f}$ & {pct(r60_10['Cd_mean'], 1.180)} & $\\overline{{C_L}} \\approx 2.380$ & ${r60_10['Cl_mean']:.3f}$ & {pct(r60_10['Cl_mean'], 2.380)} & $\\approx 0.137$ & ${r60_10['St']:.4f}$ \\\\",
        r"\midrule",
        f"\\rowcolor{{hlrow}} Qu et al.\\ (2013); Williamson (1996)$^{{\\dagger}}$ [$N_D = 36$] & $100$ & $0.0$ & $1.33\\text{{--}}1.35$ & ${r100_00_g36['Cd_mean']:.3f}$ & {pct(r100_00_g36['Cd_mean'], 1.340)} & $C_{{L,\\mathrm{{rms}}}} = 0.230$ & ${r100_00_g36['Cl_rms']:.3f}$ & {pct(r100_00_g36['Cl_rms'], 0.230)} & $0.165$ ($0.171^{{\\mathrm{{b}}}}$) & ${r100_00_g36['St']:.4f}$ \\\\",
        f"\\rowcolor{{hlrow}} Kang, Choi \\& Lee (1999)$^{{\\dagger}}$ [$U_0 = 0.050$] & $100$ & $1.0$ & $1.098$ & ${r100_10_u05['Cd_mean']:.3f}$ & {pct(r100_10_u05['Cd_mean'], 1.0979)} & $\\overline{{C_L}} = 2.483$ & ${r100_10_u05['Cl_mean']:.3f}$ & {pct(r100_10_u05['Cl_mean'], 2.4833)} & $0.165$ ($0.171^{{\\mathrm{{b}}}}$) & ${r100_10_u05['St']:.4f}$ \\\\",
        r"\midrule",
        f"Qu et al.\\ (2013); Kang et al.\\ (1999) & $160$ & $0.0$ & $\\approx 1.330$ & ${r160_00['Cd_mean']:.3f}$ & {pct(r160_00['Cd_mean'], 1.330)} & $\\overline{{C_L}} = 0.000$ & ${abs(r160_00['Cl_mean']):.3f}$ & --- & $\\approx 0.187$ & ${r160_00['St']:.4f}$ \\\\",
    ]

    tex = (
        PREAMBLE
        + r"""
\begin{document}
\setcounter{table}{2}%
\begin{threeparttable}
\captionsetup{type=table}
\caption{Quantitative validation of the D2Q9-BGK diffuse-interface LBM solver against published free-stream benchmarks.}
\begin{tabular}{l c r r r r l r r c c}
\toprule
 & & & \multicolumn{3}{c}{\hdrstrut Drag coefficient, $\overline{C_D}$} & \multicolumn{3}{c}{\hdrstrut Lift metric, $\overline{C_L}$ or $C_{L,\mathrm{rms}}$} & \multicolumn{2}{c}{\hdrstrut Strouhal number, $St$} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}
\hdrstrut Benchmark reference & $Re$ & $\alpha$ & Ref. & LBM & $\delta$ (\%) & Ref. & LBM & $\delta$ (\%) & Ref. & LBM \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item \rule{0pt}{2.4ex}Unless bracketed otherwise, LBM results correspond to domain $\mathrm{D3}$ ($40D \times 30D$, blockage $D/L_y = 3.33\%$), $N_D = 24$, and $U_0 = 0.075$. For range references, $\delta$ is evaluated against the range midpoint.
\item $^{\dagger}$Highlighted rows represent the primary $Re = 100$ uncontrolled and rotating benchmarks governing the closed-loop rotary flow-control problem.
\item $^{\mathrm{a}}$First-order $\mathcal{O}(1/N_D)$ diffuse-interface discretization offset on finite grids ($\chi = 0.5\Delta x$), which converges monotonically under grid refinement toward $-2.7\%$ under first-order ($p = 1$) Richardson extrapolation ($N_D \to \infty$).
\item $^{\mathrm{b}}$Unconfined Strouhal number adjusted for $3.33\%$ lateral domain blockage: $St_{\mathrm{unconf}} / (1 - D/L_y) = 0.165 / (1 - 0.0333) = 0.1707$.
\end{tablenotes}
\end{threeparttable}
\end{document}
"""
    )
    return compile_tex_to_pdf_and_png("table3_literature_validation_comparison", tex)


if __name__ == "__main__":
    build_table1_domain_and_grid()
    build_table2_re_alpha_sweep()
    build_table3_literature_comparison()
