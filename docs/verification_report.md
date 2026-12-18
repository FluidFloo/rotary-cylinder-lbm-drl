# Verification Notes: 2D D2Q9-BGK Rotating Circular Cylinder LBM Solver

---

## 1. Solver Configuration and Refinements (`lbm_cylinder_solver.py`)

### 1.1 Formulation Overview

The solver implements a 2D `D2Q9-BGK` lattice Boltzmann formulation with a diffuse solid interface defined by a signed distance function $\phi$ and smoothed Heaviside indicator $H(\phi)$ ($\varepsilon_s = 1 - H(\phi)$, interface half-width $\chi = 0.5\,\Delta x$, sub-cell calibration shift $r_{\mathrm{shift}} = 0.35\,\Delta x$), coupled with second-order discrete forcing (Guo et al., 2002).

- **Time integration and normalization:** Single-pass, double-buffered pull-stream and collide (`fp`, `fn` in `float64`) with direct lattice-unit force normalization $q_D = \tfrac{1}{2}\rho_0 U_0^2 N_D$.
- **Outer boundary conditions:** Uniform inlet velocity $U_0$ with neighbor-extrapolated density, far-field equilibrium top and bottom boundaries, and a zero-normal-gradient convective outlet ($\partial_x f_q = 0$).
- **Torque and hydrodynamic power:** Moment coefficient $C_M = M_f / (\tfrac{1}{2}\rho_0 U_0^2 D^2)$ and positive actuation power $C_{P,+} = \max(0, -M_f\Omega) / (\tfrac{1}{2}\rho_0 U_0^3 D)$ include the internal fictitious-fluid angular momentum correction $\Delta L_{\mathrm{int}}/\Delta t$ (Feng & Michaelides, 2004).
- **Rotation sign convention:** $\alpha = -\Omega R / U_\infty > 0$ denotes clockwise rotation yielding $\overline{C_L} > 0$ (Badr et al., 1989; Kang, Choi & Lee, 1999), whereas $\beta_\Omega = \Omega R / U_\infty = -\alpha$.

### 1.2 Refinements Relative to the Baseline Code (`LBM_rotating_cylinder.py`)

The baseline `LBM_rotating_cylinder.py` script by Angka (`lab_aeroComp`) derives from an adjoint topology-optimization LBM codebase and is kept unmodified as the reference code. Because its RBF/adjoint structure targets topology optimization rather than unsteady wake simulations and dynamic rotary control ($Re = 20\text{--}160$), `lbm_cylinder_solver.py` extracts a standalone forward solver with the same `D2Q9-BGK` and smoothed-Heaviside physics and six refinements:

| Aspect | Baseline (`LBM_rotating_cylinder.py`, Angka) | Present (`lbm_cylinder_solver.py`) |
| :--- | :--- | :--- |
| Time-step array swap | Rebinds `f_m = f_mp1` in the time loop | Explicit double-buffered swap `fp, fn = fn, fp` |
| Scaling and force factor | Diffusive `dt_dim = dx_dim**2`; fixed $\tau = 3\nu_{\mathrm{dim}} + 0.5$ | Lattice-unit $(N_D, U_0)$ scaling; direct $q_D = \tfrac{1}{2}\rho_0 U_0^2 N_D$ normalization |
| Solid-wall forcing | Direct pre-collision velocity overwrite on $\varepsilon_s$ | Second-order Guo (2002) forcing with $(1 - \tfrac{1}{2\tau})$ and $r_{\mathrm{shift}} = 0.35\,\Delta x$ |
| Outer boundaries | ZNS finite-difference terms (`2*nu*tau_in`, missing `/ dx`) | Density-extrapolated inlet, far-field equilibrium sides, zero-gradient outlet |
| Torque and rotation input | Module-level constant $\Omega$; no torque evaluation | Explicit `@njit` argument $\Omega$; $C_M$ and $C_{P,+}$ with $\Delta L_{\mathrm{int}}/\Delta t$ correction |
| Solver scope and plotting | Coupled $1503 \times 1503$ RBF/adjoint arrays; design-box `extent` | Standalone forward solver ($\sim 95\text{--}135\text{ MLUPS}$); true `aspect="equal"` coordinates |

1. **Double-buffered streaming and collision:** In the baseline loop, `f_m = f_mp1` aliases both array names to the same memory buffer after the first iteration, causing in-place boundary updates to read overwritten populations. Using two separate `(nx, ny, 9)` `float64` arrays with an explicit buffer swap keeps pre- and post-step populations strictly separated.
2. **Lattice-unit parametrization:** Decoupling the time step from diffusive scaling (`dt_dim = dx_dim**2`) allows $\tau = 0.5 + 3 U_0 N_D / Re$ to be controlled independently of grid refinement, avoids $16\times$ step-count growth per $2\times$ mesh refinement, and removes the implicit $\Delta x_{\mathrm{dim}}^2 / \Delta t_{\mathrm{dim}} = 1$ assumption in drag and lift integration.
3. **Second-order Guo (2002) diffuse-interface forcing:** While preserving the baseline signed-distance $\phi$ and smoothed Heaviside profile $\varepsilon_s = 1 - H(\phi)$ ($\chi = 0.5\,\Delta x$), upgrading the direct velocity overwrite to the half-force shifted equilibrium velocity $\mathbf{u}^{\mathrm{eq}} = \mathbf{u} + \mathbf{F}_d/(2\rho)$ and discrete source factor $(1 - \tfrac{1}{2\tau})$ removes $\tau$-dependent wall-slip error across Reynolds numbers, and `r_shift = 0.35` aligns the effective no-slip radius with $R$.
4. **Outer far-field and outlet boundaries:** Replacing the baseline ZNS boundary formulas (where the viscous factor omitted division by `dx` and corner velocities were pinned) with neighbor-density-extrapolated inflow, far-field equilibrium lateral boundaries, and a zero-normal-gradient outlet ($\partial_x f_q = 0$) improves stability at higher $Re$ and strong Magnus circulation.
5. **Torque accounting and runtime angular-velocity input:** Passing $\Omega$ explicitly into the `@njit` kernel (rather than freezing a global constant at compile time) enables time-varying rotation commands, while subtracting $\Delta L_{\mathrm{int}}/\Delta t$ (Feng & Michaelides, 2004) separates the true hydrodynamic torque $M_f$ from fictitious internal-fluid inertia.
6. **Forward-solver decoupling and true-aspect plotting:** Removing the unused $1503 \times 1503$ RBF solve and adjoint trajectory buffers (`ux_tab`) reduces memory footprint and reaches $\sim 95\text{--}135\text{ MLUPS}$ on multi-core CPU, and field plots map directly to physical domain coordinates (`aspect="equal"`) rather than the smaller optimization design box.

---

## 2. Study 1: Computational Domain Independence (`study1_domain.csv`)

Tested at fixed resolution $N_D = D/\Delta x = 20$ and lattice speed $U_0 = 0.075$ ($Ma_\infty = 0.1299$) for a steadily rotating cylinder at $\alpha = 1.0$ in both steady ($Re = 20$) and periodic vortex-shedding ($Re = 100$) regimes:

| Domain | $L_x \times L_y$ | $x_c / D$ | Blockage | $Re=20$: $C_D$ | $Re=20$: $C_L$ | $Re=100$: $\overline{C_D}$ | $Re=100$: $\overline{C_L}$ | $Re=100$: $St$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_20x10` | $20D \times 10D$ | $7$ | 10.00% | $2.1539$ | $2.6339$ | $1.2767$ | $2.4346$ | $0.1801$ |
| `D2_30x20` | $30D \times 20D$ | $10$ | 5.00% | $1.9655$ | $2.5297$ | $1.1881$ | $2.3748$ | $0.1738$ |
| **`D3_40x30`** | **$40D \times 30D$** | **12** | **3.33%** | **1.9202** | **2.5018** | **1.1612** | **2.3547** | **0.1717** |
| `D4_50x40` | $50D \times 40D$ | $15$ | 2.50% | $1.8950$ | $2.4815$ | $1.1632$ | $2.3558$ | $0.1705$ |

Domain `D3` ($40D \times 30D$, $x_c = 12D$, blockage 3.33%) is selected because differences relative to `D4` ($50D \times 40D$) at $Re = 100$ drop to -0.17% in $\overline{C_D}$ and -0.05% in $\overline{C_L}$.

---

## 3. Study 2: Grid Convergence and Mach Sensitivity (`study2_grid_mach.csv`)

### 3A. Grid Convergence on Domain `D3` ($U_0 = 0.075$, refinement ratio $r = 1.5$)

| Test Case | $N_D$ | Grid Size | $\tau$ | $\overline{C_D}$ | $\overline{C_L}$ | $C_{L,\mathrm{rms}}$ | $\overline{C_M}$ | $St$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $Re=20,\ \alpha=1.0$ | $16$ | $641 \times 481$ | $0.6800$ | $1.9192$ | $2.4735$ | -- | $0.6598$ | Steady |
| $Re=20,\ \alpha=1.0$ | **24** | **961 × 721** | **0.7700** | **1.9267** | **2.5329** | -- | **0.6726** | Steady |
| $Re=20,\ \alpha=1.0$ | $36$ | $1441 \times 1081$ | $0.9050$ | $1.9325$ | $2.5851$ | -- | $0.6846$ | Steady |
| *Richardson extrapolation* ($p=1$) | $\infty$ | -- | -- | *1.9443* | *2.6894* | -- | *0.7086* | Steady |
| $Re=100,\ \alpha=0.0$ | $16$ | $641 \times 481$ | $0.5360$ | $1.3682$ | $0.0001$ | $0.2309$ | $0.0000$ | $0.1709$ |
| $Re=100,\ \alpha=0.0$ | **24** | **961 × 721** | **0.5540** | **1.3639** | **−0.0003** | **0.2421** | **0.0000** | **0.1715** |
| $Re=100,\ \alpha=0.0$ | $36$ | $1441 \times 1081$ | $0.5810$ | $1.3599$ | $-0.0001$ | $0.2411$ | $0.0000$ | $0.1712$ |

At $Re = 100,\ \alpha = 0.0$, refining from $N_D = 24$ to $N_D = 36$ changes $\overline{C_D}$ by 0.29%, $C_{L,\mathrm{rms}}$ by 0.41%, and $St$ by 0.17%.

### 3B. Lattice Speed / Mach-Number Sensitivity ($Re=100,\ \alpha=1.0$, Domain `D3`, $N_D=24$)

| $U_0$ | $Ma_\infty$ | $\tau$ | $\overline{C_D}$ | $\overline{C_L}$ | $C_{L,\mathrm{rms}}$ | $\overline{C_M}$ | $St$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.050$ | $0.0866$ | $0.5360$ | $1.1707$ | $2.4278$ | $0.2672$ | $0.1919$ | $0.1698$ |
| **0.075** | **0.1299** | **0.5540** | **1.1599** | **2.3676** | **0.2504** | **0.1952** | **0.1718** |
| $0.100$ | $0.1732$ | $0.5720$ | $1.1985$ | $2.3314$ | $0.3022$ | $0.2006$ | $0.1722$ |

---

## 4. Study 3: Parametric Variation of $Re$ and Rotation Rate $\alpha$ (`study3_re_alpha.csv`)

A total of 23 cases were evaluated on domain `D3` ($40D \times 30D$, $N_D = 24$, $U_0 = 0.075$):

- **Re = 20** ($\alpha \in \{0.0, 0.1, 0.2, 0.4, 0.5, 1.0, 1.5, 2.0\}$): Steady flow across all rotation rates; $\overline{C_L}$ increases linearly ($0.0000 \to 5.2301$) while $\overline{C_D}$ decreases monotonically ($2.0758 \to 1.5366$), consistent with Badr et al. (1989).
- **Re = 60** ($\alpha \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$): Periodic vortex shedding persists up to $\alpha = 1.5$ ($C_{L,\mathrm{rms}} = 0.0432$) and is fully suppressed to a steady wake at $\alpha = 2.0$ ($C_{L,\mathrm{rms}} = 0.0026$).
- **Re = 100** ($\alpha \in \{0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2\}$): Lift fluctuations remain strong from $\alpha = 0.0$ ($C_{L,\mathrm{rms}} = 0.2421$) through $\alpha = 1.8$ ($0.2169$), weaken at $\alpha = 2.0$ ($0.1483$), and approach full suppression at $\alpha = 2.2$ ($0.0217$).
- **Re = 160** ($\alpha \in \{0.0, 1.0, 2.0\}$): Vortex shedding remains active up to $\alpha = 2.0$ ($C_{L,\mathrm{rms}} = 0.3299$).

---

## 5. Repository Files

- `src/lbm_cylinder_solver.py`: D2Q9-BGK rotating-cylinder solver module and force-history analysis routines.
- `scripts/run_verification_studies.py`: Batch runner for Studies 1 to 3 and Excel workbook export.
- `scripts/plot_verification_figures.py`: LaTeX PGF verification plotting script (`fig1` to `fig7` in `.pdf` and `.png`).
- `scripts/plot_verification_tables.py`: LaTeX `booktabs` verification table generator (`table1` to `table3` in `.tex`, `.pdf`, and `.png`).
- `scripts/generate_wake_gifs.py`: Script for generating `.gif` wake vorticity, velocity magnitude, and force-history animations at $Re = 100$.
- `data/study1_domain.csv`, `data/study2_grid_mach.csv`, `data/study3_re_alpha.csv`: Raw simulation outputs.
- `data/Verification_Results_Rotating_Cylinder.xlsx`: Five-sheet consolidated verification workbook.
- `figures/`: Rendered verification figures, compiled LaTeX tables, and wake animations.
