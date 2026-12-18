# 2D Rotating Circular Cylinder LBM Solver and Verification

Two-dimensional D2Q9-BGK lattice Boltzmann solver for flow past a steadily or dynamically rotating circular cylinder, developed as the computational fluid dynamics foundation for closed-loop active flow control studies.

The project investigates closed-loop active flow control of vortex shedding at $Re = 100$ using rotary oscillations, comparing Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC) across single- and multi-objective reward formulations. This repository currently contains the verified LBM forward solver, domain and grid convergence studies, parametric $(Re, \alpha)$ benchmarks, and visualization scripts (Stages 1 and 2). The Gymnasium RL environment and PPO/SAC training pipeline will be added in subsequent updates.

![Three-regime wake vorticity comparison at Re = 100](figures/anim3_re100_wake_comparison_a0_a1_a2.gif)

| Uncontrolled Wake ($\alpha = 0.0$) | Steadily Rotating Wake ($\alpha = 1.0$) |
| :---: | :---: |
| ![Uncontrolled cylinder wake and force trace at Re = 100](figures/anim1_re100_alpha0.0_karman_street.gif) | ![Rotating cylinder wake and force trace at Re = 100](figures/anim2_re100_alpha1.0_rotating_wake.gif) |

---

## Solver Formulation

The forward solver (`src/lbm_cylinder_solver.py`) is adapted from `LBM_rotating_cylinder.py`, a baseline script derived from the adjoint topology-optimization LBM codebase by Angka (`lab_aeroComp`). Because that baseline was structured around RBF/adjoint topology optimization rather than unsteady wake simulations and dynamic rotary control ($Re = 20\text{--}160$), it was refactored into a standalone forward solver while retaining the same `D2Q9-BGK` and smoothed-Heaviside diffuse-interface physics:

- **Lattice model:** Single-pass, double-buffered `D2Q9-BGK` pull-stream and collide in `float64`, parallelized on multi-core CPU with Numba (`~95-135 MLUPS`).
- **Diffuse solid interface:** Signed-distance function $\phi$ with smoothed Heaviside solid volume fraction $\varepsilon_s = 1 - H(\phi)$ (half-width $\chi = 0.5\,\Delta x$, sub-cell radius shift $r_{\mathrm{shift}} = 0.35\,\Delta x$) coupled with second-order discrete forcing (Guo et al., 2002).
- **Outer boundaries:** Neighbor-density-extrapolated uniform inflow ($U_0$), far-field equilibrium lateral boundaries, and a zero-normal-gradient convective outlet ($\partial_x f_q = 0$).
- **Force, torque, and sensors:** Direct lattice-unit normalization of drag $C_D$, lift $C_L$, hydrodynamic torque $C_M$, and positive actuation power $C_{P,+}$ with internal fictitious-fluid angular-momentum correction $\Delta L_{\mathrm{int}}/\Delta t$ (Feng & Michaelides, 2004), plus bilinear circumferential surface pressure interpolation $C_p(\theta)$.
- **Rotation sign convention:** $\alpha = -\Omega R / U_\infty > 0$ denotes clockwise rotation yielding $\overline{C_L} > 0$ (Badr et al., 1989; Kang, Choi & Lee, 1999); $\beta_\Omega = \Omega R / U_\infty = -\alpha$.

---

## Verification Summary

All verification runs use domain `D3` ($L_x \times L_y = 40D \times 30D$, cylinder center $x_c = 12D$, blockage 3.33%), baseline cylinder resolution $N_D = D/\Delta x = 24$ ($961 \times 721$ nodes), and lattice speed $U_0 = 0.075$ ($Ma_\infty = 0.1299$), unless noted otherwise.

| Benchmark Case | Reference | $\overline{C_D}$ (Ref.) | $\overline{C_D}$ (LBM) | Lift Metric (Ref.) | Lift Metric (LBM) | $St$ (Ref.) | $St$ (LBM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $Re = 20,\ \alpha = 1.0$ (Richardson $N_D \to \infty$) | Badr et al. (1989) | $1.91\text{--}2.00$ | $1.944$ | $\overline{C_L} = 2.74\text{--}2.79$ | $2.689$ | Steady | Steady |
| $Re = 60,\ \alpha = 0.0$ | Badr et al. (1989); Kang et al. (1999) | $1.390$ | $1.419$ | $\overline{C_L} = 0.000$ | $0.001$ | $0.136\text{--}0.140$ | $0.1395$ |
| $Re = 60,\ \alpha = 1.0$ | Kang, Choi & Lee (1999) | $\approx 1.180$ | $1.222$ | $\overline{C_L} \approx 2.380$ | $2.386$ | $\approx 0.137$ | $0.1420$ |
| $Re = 100,\ \alpha = 0.0$ ($N_D = 36$) | Qu et al. (2013); Williamson (1996) | $1.33\text{--}1.35$ | $1.360$ | $C_{L,\mathrm{rms}} = 0.230$ | $0.241$ | $0.165$ ($0.171$<sup>*</sup>) | $0.1712$ |
| $Re = 100,\ \alpha = 1.0$ ($U_0 = 0.050$) | Kang, Choi & Lee (1999) | $1.098$ | $1.171$ | $\overline{C_L} = 2.483$ | $2.428$ | $0.165$ ($0.171$<sup>*</sup>) | $0.1698$ |
| $Re = 160,\ \alpha = 0.0$ | Qu et al. (2013); Kang et al. (1999) | $\approx 1.330$ | $1.365$ | $\overline{C_L} = 0.000$ | $0.000$ | $\approx 0.187$ | $0.1917$ |

<sup>*</sup>Unconfined Strouhal number adjusted for 3.33% lateral blockage: $St_{\mathrm{unconf}} / (1 - D/L_y) = 0.165 / (1 - 0.0333) = 0.1707$.

![Parametric variation of force coefficients and Strouhal number across Re and alpha](figures/fig4_re_alpha_parametric.png)

Full tables, domain/grid sensitivity details, and solver refinements relative to the baseline code are documented in [docs/verification_report.md](docs/verification_report.md).

---

## Repository Structure

```text
.
├── src/
│   └── lbm_cylinder_solver.py          # D2Q9-BGK Guo-VP solver and force-history analyzer
├── scripts/
│   ├── run_verification_studies.py     # Domain, grid/Mach, and parametric (Re, alpha) batch runner
│   ├── plot_verification_figures.py    # LaTeX PGF figure generator (fig1-fig7)
│   ├── plot_verification_tables.py     # LaTeX booktabs table generator (table1-table3)
│   └── generate_wake_gifs.py           # Re = 100 vorticity, velocity, and force GIF generator
├── data/
│   ├── study1_domain.csv
│   ├── study2_grid_mach.csv
│   ├── study3_re_alpha.csv
│   └── Verification_Results_Rotating_Cylinder.xlsx
├── figures/                            # Rendered PNGs, LaTeX tables (.tex/.pdf/.png), and GIFs
├── docs/
│   └── verification_report.md          # Detailed verification notes and baseline refinements
├── requirements.txt
└── LICENSE
```

---

## Usage

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

Run a quick standalone solver check ($Re = 20$):

```bash
python src/lbm_cylinder_solver.py
```

Reproduce verification studies or regenerate outputs:

```bash
python scripts/run_verification_studies.py all
python scripts/plot_verification_figures.py
python scripts/plot_verification_tables.py
python scripts/generate_wake_gifs.py
```

Compiling the LaTeX tables (`plot_verification_tables.py`) and PGF figures (`plot_verification_figures.py`) requires `tectonic` or `pdflatex` on `PATH`; `plot_verification_figures.py` falls back to Matplotlib's `Agg` backend if `pdflatex` is unavailable.

---

## Roadmap

- [x] Stage 1: Uncontrolled cylinder verification ($Re = 100$), domain independence, grid convergence, and Mach sensitivity.
- [x] Stage 2a: Constant-rotation verification across $Re \in \{20, 60, 100, 160\}$ and $\alpha \in [0, 2.2]$, torque/power validation, and action-limit check ($|\beta_{\max}| = 1.5$).
- [ ] Stage 2b: Gymnasium environment wrapper with circumferential surface-pressure observations and held rotary commands.
- [ ] Stage 3-5: Multi-seed PPO and SAC training across single- and multi-objective reward formulations (`L`, `LD`, `LA`, `LDA`).

---

## References

- Badr, H. M., Dennis, S. C. R., & Young, P. J. S. (1989). Steady and unsteady flow past a rotating circular cylinder at low Reynolds numbers. *Computers & Fluids*, 17(4), 579-609.
- Feng, Z.-G., & Michaelides, E. E. (2004). The immersed boundary-lattice Boltzmann method for solving fluid-particles interaction problems. *Journal of Computational Physics*, 195(2), 602-628.
- Guo, Z., Zheng, C., & Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann method. *Physical Review E*, 65(4), 046308.
- Kang, S., Choi, H., & Lee, S. (1999). Laminar flow past a rotating circular cylinder. *Physics of Fluids*, 11(11), 3312-3321.
- Qu, L., Norberg, C., Davidson, L., Peng, S.-H., & Wang, F. (2013). Quantitative numerical analysis of flow past a circular cylinder at Reynolds number between 50 and 200. *Journal of Fluids and Structures*, 39, 347-370.
- Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics*, 28, 477-539.
