# -*- coding: utf-8 -*-
"""
Batch script for 2D rotating circular cylinder LBM verification studies:
  1. Computational domain size study (D1..D4 at Re = 20 and Re = 100, alpha = 1.0)
  2. Grid convergence (ND = 16, 24, 36) and Mach sensitivity (U0 = 0.050, 0.075, 0.100)
  3. Parametric variation of Re (20, 60, 100, 160) and rotation rate alpha
"""

import csv
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.lbm_cylinder_solver import (
    LBMCylinderConfig,
    LBMCylinderSolver,
    analyze_force_history,
)

OUT_DIR = ROOT_DIR / "data"
SNAP_DIR = ROOT_DIR / "snapshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SNAP_DIR.mkdir(parents=True, exist_ok=True)

STUDY1_ND = 20
STUDY1_U0 = 0.075
PROD_DOMAIN = ("D3_40x30", 40.0, 30.0, 12.0)
PROD_U0 = 0.075

FIELDNAMES = [
    "study",
    "case_id",
    "domain_label",
    "Lx_D",
    "Ly_D",
    "xc_D",
    "blockage_pct",
    "ND",
    "nx",
    "ny",
    "U0",
    "Ma_inf",
    "Re",
    "tau",
    "alpha_cw",
    "beta_omega_ccw",
    "t_end_star",
    "t_win_start",
    "t_win_end",
    "flow_regime",
    "n_cycles",
    "Cd_mean",
    "Cd_rms",
    "Cl_mean",
    "Cl_rms",
    "Cl_amp",
    "Cm_mean",
    "Cp_pos_mean",
    "St",
    "n_steps",
    "elapsed_s",
    "mlups",
]


def load_completed_ids(csv_path):
    if not csv_path.exists():
        return set()
    done = set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("case_id"):
                done.add(row["case_id"])
    return done


def append_row(csv_path, row):
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def execute_case(study, case_id, domain_label, cfg, alpha_cw, t_end_star, t_stat_star, save_snapshot=None):
    solver = LBMCylinderSolver(cfg)
    res = solver.run_constant_rotation(
        alpha_cw=alpha_cw,
        t_end_star=t_end_star,
        symmetric_kick=True,
        sample_every=5,
    )
    stats = analyze_force_history(
        res["t_star"],
        res["Cd"],
        res["Cl"],
        res["Cm"],
        res["Cp_pos"],
        t_stat_star=t_stat_star,
    )

    if save_snapshot is not None:
        rho, ux_nd, uy_nd, vort_nd = solver.get_macroscopic_fields()
        cp_sensors = solver.get_surface_cp(n_sensors=32)
        np.savez_compressed(
            save_snapshot,
            rho=rho.astype(np.float32),
            ux_nd=ux_nd.astype(np.float32),
            uy_nd=uy_nd.astype(np.float32),
            vort_nd=vort_nd.astype(np.float32),
            cp_sensors=cp_sensors.astype(np.float64),
            t_star=res["t_star"].astype(np.float64),
            Cd=res["Cd"].astype(np.float64),
            Cl=res["Cl"].astype(np.float64),
            Cm=res["Cm"].astype(np.float64),
            Lx_D=cfg.Lx_D,
            Ly_D=cfg.Ly_D,
            xc_D=cfg.xc_D,
            ND=cfg.ND,
            Re=cfg.Re,
            alpha_cw=alpha_cw,
        )

    row = {
        "study": study,
        "case_id": case_id,
        "domain_label": domain_label,
        "Lx_D": cfg.Lx_D,
        "Ly_D": cfg.Ly_D,
        "xc_D": cfg.xc_D,
        "blockage_pct": round(100.0 * cfg.blockage_ratio, 3),
        "ND": cfg.ND,
        "nx": cfg.nx,
        "ny": cfg.ny,
        "U0": cfg.U0,
        "Ma_inf": round(cfg.Ma_inf, 5),
        "Re": cfg.Re,
        "tau": round(cfg.tau, 5),
        "alpha_cw": alpha_cw,
        "beta_omega_ccw": -alpha_cw,
        "t_end_star": t_end_star,
        "t_win_start": round(float(stats["t_win_start"]), 3),
        "t_win_end": round(float(stats["t_win_end"]), 3),
        "flow_regime": stats["flow_regime"],
        "n_cycles": stats["n_cycles"],
        "Cd_mean": round(float(stats["Cd_mean"]), 6),
        "Cd_rms": round(float(stats["Cd_rms"]), 6),
        "Cl_mean": round(float(stats["Cl_mean"]), 6),
        "Cl_rms": round(float(stats["Cl_rms"]), 6),
        "Cl_amp": round(float(stats["Cl_amp"]), 6),
        "Cm_mean": round(float(stats["Cm_mean"]), 6),
        "Cp_pos_mean": round(float(stats["Cp_pos_mean"]), 6),
        "St": round(float(stats["St"]), 6),
        "n_steps": res["n_steps"],
        "elapsed_s": round(float(res["elapsed_s"]), 2),
        "mlups": round(float(res["mlups"]), 1),
    }

    print(
        f"[{study}] {case_id:24s} | {cfg.nx}x{cfg.ny} tau={cfg.tau:.4f} | "
        f"Cd={stats['Cd_mean']:.4f}, Cl={stats['Cl_mean']:.4f}, "
        f"Cl_rms={stats['Cl_rms']:.4f}, St={stats['St']:.4f} ({res['elapsed_s']:.1f}s)"
    )
    return row


def run_study_1(resume=True):
    csv_path = OUT_DIR / "study1_domain.csv"
    if not resume and csv_path.exists():
        csv_path.unlink()
    done = load_completed_ids(csv_path) if resume else set()

    domains = [
        ("D1_20x10", 20.0, 10.0, 7.0),
        ("D2_30x20", 30.0, 20.0, 10.0),
        ("D3_40x30", 40.0, 30.0, 12.0),
        ("D4_50x40", 50.0, 40.0, 15.0),
    ]
    anchors = [
        (20.0, 1.0, 40.0, 28.0),
        (100.0, 1.0, 80.0, 50.0),
    ]

    print("\n--- Study 1: Domain Independence ---")
    for Re_val, alpha, t_end, t_stat in anchors:
        for dlabel, Lx_D, Ly_D, xc_D in domains:
            cid = f"{dlabel}_Re{int(Re_val)}_a{alpha:.1f}"
            if cid in done:
                continue
            cfg = LBMCylinderConfig(
                ND=STUDY1_ND, Lx_D=Lx_D, Ly_D=Ly_D, xc_D=xc_D, Re=Re_val, U0=STUDY1_U0
            )
            row = execute_case("Study1_Domain", cid, dlabel, cfg, alpha, t_end, t_stat)
            append_row(csv_path, row)
    return csv_path


def run_study_2(resume=True):
    csv_path = OUT_DIR / "study2_grid_mach.csv"
    if not resume and csv_path.exists():
        csv_path.unlink()
    done = load_completed_ids(csv_path) if resume else set()
    dlabel, Lx_D, Ly_D, xc_D = PROD_DOMAIN

    print(f"\n--- Study 2A: Grid Convergence ({dlabel}, r = 1.5) ---")
    grid_cases = [
        (20.0, 1.0, 16, PROD_U0, 35.0, 25.0),
        (20.0, 1.0, 24, PROD_U0, 35.0, 25.0),
        (20.0, 1.0, 36, PROD_U0, 35.0, 25.0),
        (100.0, 0.0, 16, PROD_U0, 75.0, 45.0),
        (100.0, 0.0, 24, PROD_U0, 75.0, 45.0),
        (100.0, 0.0, 36, PROD_U0, 75.0, 45.0),
    ]
    for Re_val, alpha, ND, U0, t_end, t_stat in grid_cases:
        cid = f"Grid_ND{ND}_Re{int(Re_val)}_a{alpha:.1f}"
        if cid in done:
            continue
        cfg = LBMCylinderConfig(ND=ND, Lx_D=Lx_D, Ly_D=Ly_D, xc_D=xc_D, Re=Re_val, U0=U0)
        row = execute_case("Study2_Grid", cid, dlabel, cfg, alpha, t_end, t_stat)
        append_row(csv_path, row)

    print("\n--- Study 2B: Mach Sensitivity (ND = 24, Re = 100, alpha = 1.0) ---")
    mach_cases = [
        (100.0, 1.0, 24, 0.05, 75.0, 45.0),
        (100.0, 1.0, 24, PROD_U0, 75.0, 45.0),
        (100.0, 1.0, 24, 0.10, 75.0, 45.0),
    ]
    for Re_val, alpha, ND, U0, t_end, t_stat in mach_cases:
        cid = f"Mach_U{U0:.3f}_Re{int(Re_val)}_a{alpha:.1f}"
        if cid in done:
            continue
        cfg = LBMCylinderConfig(ND=ND, Lx_D=Lx_D, Ly_D=Ly_D, xc_D=xc_D, Re=Re_val, U0=U0)
        row = execute_case("Study2_Mach", cid, dlabel, cfg, alpha, t_end, t_stat)
        append_row(csv_path, row)

    return csv_path


def run_study_3(resume=True):
    csv_path = OUT_DIR / "study3_re_alpha.csv"
    if not resume and csv_path.exists():
        csv_path.unlink()
    done = load_completed_ids(csv_path) if resume else set()
    dlabel, Lx_D, Ly_D, xc_D = PROD_DOMAIN

    sweep_groups = [
        (20.0, 24, PROD_U0, 35.0, 25.0, [0.0, 0.1, 0.2, 0.4, 0.5, 1.0, 1.5, 2.0], {0.4, 1.0}),
        (60.0, 24, PROD_U0, 75.0, 46.0, [0.0, 0.5, 1.0, 1.5, 2.0], set()),
        (100.0, 24, PROD_U0, 75.0, 46.0, [0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2], {0.0, 1.0, 2.0}),
        (160.0, 24, PROD_U0, 75.0, 46.0, [0.0, 1.0, 2.0], set()),
    ]

    print("\n--- Study 3: Parametric (Re, alpha) Sweep ---")
    for Re_val, ND, U0, t_end, t_stat, alphas, snap_set in sweep_groups:
        for alpha in alphas:
            cid = f"Re{int(Re_val)}_a{alpha:.1f}_ND{ND}"
            snap_path = (
                SNAP_DIR / f"wake_Re{int(Re_val)}_a{alpha:.1f}.npz"
                if alpha in snap_set
                else None
            )
            if cid in done and (snap_path is None or snap_path.exists()):
                continue
            cfg = LBMCylinderConfig(ND=ND, Lx_D=Lx_D, Ly_D=Ly_D, xc_D=xc_D, Re=Re_val, U0=U0)
            row = execute_case("Study3_Re_Alpha", cid, dlabel, cfg, alpha, t_end, t_stat, snap_path)
            append_row(csv_path, row)

    return csv_path


def export_excel_workbook():
    xlsx_path = OUT_DIR / "Verification_Results_Rotating_Cylinder.xlsx"
    s1_path = OUT_DIR / "study1_domain.csv"
    s2_path = OUT_DIR / "study2_grid_mach.csv"
    s3_path = OUT_DIR / "study3_re_alpha.csv"

    df1 = pd.read_csv(s1_path) if s1_path.exists() else pd.DataFrame()
    df2 = pd.read_csv(s2_path) if s2_path.exists() else pd.DataFrame()
    df3 = pd.read_csv(s3_path) if s3_path.exists() else pd.DataFrame()

    lit_rows = [
        ("Badr et al. (1989), Tables 3-4", 20.0, 0.1, 1.99, 0.276, np.nan, np.nan),
        ("Badr et al. (1989), unsteady limit", 20.0, 0.2, 2.04, 0.531, np.nan, np.nan),
        ("Badr et al. (1989), unsteady limit", 20.0, 0.4, 2.02, 1.080, np.nan, np.nan),
        ("Badr et al. (1989), unsteady limit", 20.0, 0.5, 2.02, 1.340, np.nan, np.nan),
        ("Badr et al. (1989), steady", 20.0, 1.0, 1.91, 2.790, np.nan, np.nan),
        ("Badr et al. (1989), unsteady limit", 20.0, 1.0, 2.00, 2.740, np.nan, np.nan),
        ("Badr et al. (1989); Kang et al. (1999)", 60.0, 0.0, 1.39, 0.000, np.nan, 0.136),
        ("Kang, Choi & Lee (1999)", 60.0, 1.0, 1.18, 2.380, np.nan, 0.137),
        ("Qu et al. (2013); Williamson (1996)", 100.0, 0.0, 1.34, 0.000, 0.230, 0.165),
        ("Kang, Choi & Lee (1999)", 100.0, 1.0, 1.0979, 2.4833, np.nan, 0.165),
        ("Qu et al. (2013); Kang et al. (1999)", 160.0, 0.0, 1.33, 0.000, np.nan, 0.187),
    ]

    comp_records = []
    for ref_name, Re_r, a_r, cd_ref, cl_ref, clrms_ref, st_ref in lit_rows:
        rec = {
            "Reference": ref_name,
            "Re": Re_r,
            "alpha_cw": a_r,
            "Cd_ref": cd_ref,
            "Cl_ref": cl_ref,
            "Cl_rms_ref": clrms_ref,
            "St_ref": st_ref,
            "Cd_LBM": np.nan,
            "Cl_LBM": np.nan,
            "Cl_rms_LBM": np.nan,
            "St_LBM": np.nan,
            "Cd_diff_pct": np.nan,
            "Cl_diff_pct": np.nan,
            "St_diff_pct": np.nan,
        }
        if not df3.empty:
            sub = df3[(np.isclose(df3["Re"], Re_r)) & (np.isclose(df3["alpha_cw"], a_r))]
            if not sub.empty:
                r0 = sub.iloc[-1]
                rec["Cd_LBM"] = float(r0["Cd_mean"])
                rec["Cl_LBM"] = float(r0["Cl_mean"])
                rec["Cl_rms_LBM"] = float(r0["Cl_rms"])
                rec["St_LBM"] = float(r0["St"])
                if not math.isnan(cd_ref) and cd_ref != 0:
                    rec["Cd_diff_pct"] = round(100.0 * (rec["Cd_LBM"] - cd_ref) / cd_ref, 2)
                if not math.isnan(cl_ref) and cl_ref != 0:
                    rec["Cl_diff_pct"] = round(100.0 * (rec["Cl_LBM"] - cl_ref) / cl_ref, 2)
                if not math.isnan(st_ref) and st_ref != 0:
                    rec["St_diff_pct"] = round(100.0 * (rec["St_LBM"] - st_ref) / st_ref, 2)
        comp_records.append(rec)
    df_lit = pd.DataFrame(comp_records)

    summary_rows = [
        ("Baseline Code", "LBM_rotating_cylinder.py by Angka (lab_aeroComp)"),
        ("Method", "2D D2Q9-BGK LBM with diffuse interface (chi = 0.5 dx) and Guo (2002) discrete forcing"),
        ("Rotation Sign Convention", "alpha > 0 clockwise (C_L > 0, Badr et al. 1989; Kang et al. 1999); beta_omega = -alpha"),
        ("Selected Domain (Study 1)", "D3: Lx = 40D, Ly = 30D, xc = 12D, yc = 15D (blockage D/Ly = 3.33%)"),
        ("Selected Baseline Grid (Study 2)", "ND = D/dx = 24 (961 x 721), U0 = 0.075 (Ma_inf = 0.1299)"),
        ("Parametric Matrix (Study 3)", "Re = 20, 60, 100, 160 across alpha = 0.0 to 2.2 (23 cases)"),
    ]
    df_summary = pd.DataFrame(summary_rows, columns=["Parameter", "Setting"])

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Overview", index=False)
        if not df1.empty:
            df1.to_excel(writer, sheet_name="1_Domain_Study", index=False)
        if not df2.empty:
            df2.to_excel(writer, sheet_name="2_Grid_and_Mach_Study", index=False)
        if not df3.empty:
            df3.to_excel(writer, sheet_name="3_Re_Alpha_Sweep", index=False)
        df_lit.to_excel(writer, sheet_name="4_Literature_Comparison", index=False)

    print(f"Saved workbook: {xlsx_path.name}")
    return xlsx_path


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if mode in ("1", "all"):
        run_study_1(resume=True)
    if mode in ("2", "all"):
        run_study_2(resume=True)
    if mode in ("3", "all"):
        run_study_3(resume=True)
    export_excel_workbook()
    print(f"Elapsed: {(time.perf_counter() - t0) / 60.0:.2f} min")
