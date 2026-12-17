# Time-domain MR-WENO5 acoustic modeling — reproducible code

Code accompanying the manuscript

> **Time-domain multi-resolution fifth-order WENO finite-difference modeling
> of the acoustic wave equation in isotropic media**
> Xiaopeng Yue, Yayun Fu, Chongwang Yue\*
> submitted to *Computers & Geosciences* (2026).

The package solves the two-dimensional first-order velocity–pressure acoustic
system in conservation form with

- characteristic-wise fifth-order multi-resolution WENO (MR-WENO5) or
  classical WENO5-JS reconstruction (Zhu & Shu 2018; Jiang & Shu 1996),
- local Lax–Friedrichs flux,
- third-order TVD Runge–Kutta time integration,
- a Δt-scaled, operator-split exponentially decaying sponge absorbing layer.

Two independent, cross-verified implementations are provided:

| Directory  | Language | Purpose |
|------------|----------|---------|
| `matlab/`  | MATLAB   | Single self-contained file; the same code is printed in Appendix A of the paper. |
| `python/`  | Python 3 | Vectorized solver + the exact scripts that produced every figure and table of the paper. |

---

## 1. MATLAB version (`matlab/ACOUSTIC_MRWENO5.m`)

No toolboxes are required. Run any test from the MATLAB command window:

```matlab
acoustic_mrweno5                 % self tests (uniform-state preservation etc.)
acoustic_mrweno5('homogeneous')  % homogeneous-medium snapshots, MR-WENO5 vs WENO5-JS
acoustic_mrweno5('analytic')     % point source vs 2-D Green's function   (Sect. 5.3)
acoustic_mrweno5('convergence')  % 5th-order accuracy test, dt ~ dx^(5/3) (Sect. 5.2)
acoustic_mrweno5('absorption')   % oblique-incidence sponge test          (Sect. 5.5)
acoustic_mrweno5('layered')      % layered model, difference-method R     (Sect. 5.6)
acoustic_mrweno5('energy')       % energy evolution test
acoustic_mrweno5('cfl')          % CFL sensitivity
acoustic_mrweno5('marmousi')     % Marmousi2 case study (needs marm2vp.mat)(Sect. 5.7)
acoustic_mrweno5('drp')          % dispersion–dissipation curves          (Sect. 4)
```

An optional second argument overrides the grid size, e.g.
`acoustic_mrweno5('analytic', 300)`. Set `par.scheme = 'weno5'` inside the
file to switch from MR-WENO5 to WENO5-JS. The reconstruction kernels are
loop-based for readability; large grids take a while.

## 2. Python version (`python/`)

### 2.1 Requirements

Python ≥ 3.9 with `numpy`, `scipy`, `matplotlib`, `pillow`
(see `requirements.txt`). All scripts are run from the `python/` directory.

### 2.2 Solver core

`td_weno5.py` — class `Weno5Acoustic2D(nx, ny, bc=..., Na=..., alphaA=...,
CFL=..., scheme=...)` with `scheme` ∈ `'mrweno5'` (MR-WENO5), `'weno5'`
(WENO5-JS), `'cd2'` (second-order reference). Boundary options: `'periodic'`,
`'sponge'`, `'mix'` (x sponge, y periodic).

### 2.3 Reproducing each result of the paper

| Paper item | Commands (in `python/`) | Output |
|---|---|---|
| Fig. 1 (DRP curves) | `python rev_figs_pdf.py` (data-independent part) | `paper_cag_mr/fig_drp.pdf` |
| Phase error 2.07 % at θ = 0.4π (Sect. 4) | `python rev_drp.py` | printed numbers |
| Fig. 2 + fifth-order convergence (Sect. 5.2) | `python mr_conv2d.py 20,40,80,160` | `mr_conv2d.npz` |
| Fig. 3 + Table 2 (Green's function, Sect. 5.3) | `python rev_ana.py <n> <scheme>` for n = 100, 200, 300 and scheme = `weno5`, `mrweno5`; then `python compute_greens_metrics.py` | `rev_ana_*.npz`, printed table |
| Fig. 3 source data | `python td_verify2c_ana_cd2.py` and `python mr_run_ana.py 200` | `td_ana_data.npz`, `mr_ana_data_200.npz` |
| Sponge reflection ≈ 0.5 % at 39.8° (Sect. 5.5) | `python mr_run_oblique.py ref`, then `python mr_run_oblique.py 5,10,15,20,25,30` (MR-WENO5); `python td_verify3c_oblique.py` (WENO5-JS) | `mr_oblique_*.npz`, `td_absorb_oblique.npz` |
| Fig. 4 (snapshots) | `python mr_run_layered.py snap` | `mr_homo_snaps.npz` |
| Fig. 5 + reflection coefficient (Sect. 5.6) | `python mr_run_layered.py layered` / `homo` / `image`; `python mr_layered_analyze.py`; `python td_verify4c_diff.py`; grid refinement `python rev_layer.py <n> <scheme> <mode>`; then `python compute_layered_metrics.py` | `mr_layered_*.npz`, `rev_layer_*.npz`, printed metrics |
| Fig. 6 (Marmousi2, Sect. 5.7) | `python mr_run_marm.py` (MR-WENO5) and `python td_verify6_marm.py` (WENO5-JS) | `mr_marm_result.npz`, `td_marm_result.npz` |
| All vector figures | `python mr_figs.py en`, then `python rev_figs_pdf.py`, then `python mr_figs_cag.py en` | `paper_cag_mr/fig_*.pdf` |
| Graphical abstract | `python make_ga.py <dir-with-fig_pngs>` (e.g. `paper_en_td_mr`) | `graphical_abstract.pdf/.png` |

Runtimes: the n = 300 Green's-function runs and the Marmousi2 runs are the
most expensive (minutes to about an hour each on a desktop CPU). The Marmousi2
scripts write checkpoint files (`*_ckpt.npz`) and resume automatically.

### 2.4 External data

`mr_run_marm.py` and `td_verify6_marm.py` (and the MATLAB `'marmousi'` test)
require the Marmousi2 P-wave velocity model `marm2vp.mat`
(variable `marmvp`, 2801 × 13 601 samples at 1.25 m, in km/s;
Martin et al. 2006, *The Leading Edge* 25, 156–166). The file is **not**
included in this package; place it in the working directory.

## 3. Units

Homogeneous-medium tests use dimensionless units (c = 1, ρ = 1, domain
[−1, 1]², dominant frequency f₀ = 6.25). With the physical scaling
c = 4000 m/s and length unit 1000 m this corresponds to a 25 Hz Ricker
wavelet and a time unit of 0.25 s. The Marmousi2 test is run in physical
units (15 Hz Ricker source). See Sect. 5.1 of the paper.

## 4. Notes

- The MATLAB and Python implementations are algorithmically identical and
  were cross-verified test by test; the quantitative results reported in the
  paper were produced with the Python version.
- `compute_greens_metrics.py` and `compute_layered_metrics.py` are cleaned-up
  readers of the archived runs; the remaining `*.py` files are the original
  research scripts, kept verbatim for traceability.
- Default MR-WENO5 parameters: linear weights (1, 10, 100)/111, ε = 1e-10,
  sponge Na = 20 cells, αₐ = 10, CFL = 0.4.

## 5. Citation

If you use this code, please cite the paper:

> Yue, X., Fu, Y., Yue, C. Time-domain multi-resolution fifth-order WENO
> finite-difference modeling of the acoustic wave equation in isotropic
> media. *Computers & Geosciences* (submitted, 2026).
