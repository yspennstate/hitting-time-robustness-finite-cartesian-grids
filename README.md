# Hitting-time robustness of finite Cartesian grids

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
We determine the exact order $\rho_{\mathrm{hit}}(2) = \Theta_d(L^{-1})$ of the factor-two adaptive multiplicative hitting-time robustness radius on the $d$-dimensional finite Cartesian grid $\{1, \dots, L\}^d$ for every fixed dimension $d \ge 2$:
- **Lower bound (all $d \ge 2, L \ge 2$):** $\rho_{\mathrm{hit}}(2) \ge 1 / (900 d L)$, via a nonreversible $\ell^1$ combinatorial Green-function perturbation bound and linear heat-kernel edge variation $B(G_L) \le 50 d L$.
- **Upper bound ($L \ge \max(32, 8 d)$):** $\rho_{\mathrm{hit}}(2) \le e^{16 / L} - 1 \le 32 / L$, via a boundary-admissible reversible conductance tilt and corner cutsets.
- **Exact $2 \times 2$ formula:** $t_{\mathrm{hit}}^+(\varepsilon) = 4 / (1 - \varepsilon)$ and $\rho_{\mathrm{hit}}(2) = 1 / 2$.

## Contents
- `main.tex`, `main.pdf` — manuscript source and compiled PDF
- `figures/` — three vector PDF figures
- `explore.py` — policy iteration, Bellman LP comparison, and analytic bound checks
- `independent_audit.py` — exact-rational nonreversible $3 \times 3$ verification, 90-digit commute checks, and $2 \times 2$ policy enumeration
- `LICENSE`, `SHA256SUMS`

## Reproducing checks
```bash
python explore.py
python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
