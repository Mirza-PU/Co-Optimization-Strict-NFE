# Strict-NFE Benchmarking of Adaptive Loss-Weighting Strategies for PINNs in General Relativity and Cosmology

This repository contains the code, logged results, and plotting scripts for the manuscript:

> **Strict-NFE Benchmarking of Adaptive Loss-Weighting Strategies for Physics-Informed Neural Networks in General Relativity and Cosmology**  
> Mirza Mudassar Hussain (ORCID: [0009-0002-1897-5458](https://orcid.org/0009-0002-1897-5458))  
> Institute of Mathematics, University of the Punjab, Lahore 54590, Pakistan  
> Email: `mudasser.mh@gmail.com`

---

## Overview

Adaptive loss-weighting strategies for Physics-Informed Neural Networks (PINNs) are frequently compared in epochs rather than total function and derivative evaluations. That hides the extra automatic-differentiation overhead of gradient-matching methods and leaves second-order polishing inconsistent across baselines.

This benchmark removes both confounds using:
- **Strict NFE accounting (`NFECounter`):** Logs every forward pass and `torch.autograd.grad` call.
- **Equalized two-stage training:** 80% of the budget ($B_{\mathrm{Adam}} = 0.80B$) goes to Adam (`lr = 1e-3`) under the chosen weighting rule; the remaining 20% ($B_{\mathrm{L\text{-}BFGS}} = 0.20B$) goes to an identical L-BFGS polish (`lr = 1.0`, strong-Wolfe line search) on $\mathcal{L}_{\mathrm{pde}} + 10\mathcal{L}_{\mathrm{bc}}$.
- **Paired seeds:** Every method shares the same network architecture, collocation grid, `float64` precision, and 10 paired random seeds (`42–51`).
- **Non-parametric statistics:** Friedman omnibus tests, Holm–Bonferroni corrected Wilcoxon signed-rank tests, 95% bootstrap confidence intervals (10,000 resamples), win counts, and Cliff's $\delta$.

---

## Weighting Strategies

1. **`Fixed_Adam_LBFGS`** — Fixed weights $w_{\mathrm{pde}} = 1$, $w_{\mathrm{bc}} = 10$.
2. **`Homoscedastic`** — Learnable log-variances $s_1, s_2$ updated jointly with network weights $\theta$.
3. **`SA_PINN`** — Pointwise trainable weights updated by gradient ascent (`lr = 1e-2`) against descent on $\theta$.
4. **`GradNorm`** — Final-layer gradient-norm balancing updated every 10 steps (EMA-smoothed, clipped to $[0.1, 50]$), with all extra autograd calls billed to `NFECounter`.
5. **`PINNOpt_2Loop`** — Warm-started two-loop ratio controller that holds $(1, 10)$ for the first $0.30B_{\mathrm{Adam}}$, then updates weights every 15 steps from loss-decay ratios $r_k = \mathcal{L}_k^{(t)}/\mathcal{L}_k^{(t-15)}$ with exponent $\gamma = 0.5$ and clipping to $[0.1, 100]$.

---

## Six-Equation Benchmark Ladder

| Benchmark | Equation Type | Network (MLP) | Collocation ($N_{\mathrm{col}}$) | Budget ($B$) | Reference |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Order 1: Friedmann $\Lambda$CDM** | 1st-order ODE | 3 layers × 64 | 128 | 1500 | Analytical |
| **Order 2: (1+1)D Pöschl–Teller** | 2nd-order PDE | 3 layers × 64 | 128 | 2500 | Analytical |
| **Order 3: Cosmic Jerk $\Lambda$CDM** | 3rd-order ODE | 3 layers × 64 | 128 | 3000 | Analytical |
| **Order 4: Starobinsky Dynamics** | 4th-order ODE | 3 layers × 64 | 128 | 4000 | Analytical |
| **Order 5a: TOV Polytrope** | Coupled ODEs | 4 layers × 96 | 256 | 4000 | `DOP853` (`rtol=1e-12`) |
| **Order 5b: FLRW Quintessence** | Coupled ODEs | 4 layers × 96 | 256 | 4000 | `DOP853` (`rtol=1e-12`) |

---

## Key Findings

- **No universal winner:** No single weighting rule wins across all six equations, and no Friedman ($p \in [0.375, 0.891]$) or Holm–Bonferroni Wilcoxon test reaches $\alpha = 0.05$.
- **Polishing dominates smooth dynamics:** On Friedmann $\Lambda$CDM, mean relative $L^2$ errors cluster within $1.33\text{--}1.50 \times 10^{-3}$ ($\chi^2 = 1.12, p = 0.891$).
- **Equation-dependent trade-offs:** `SA_PINN` achieves the lowest error on Starobinsky dynamics ($4.031 \times 10^{-4}$ mean) and avoids outliers on Cosmic Jerk. On coupled quintessence, `GradNorm` and `PINNOpt_2Loop` best preserve the Friedmann constraint ($\max|x^2 + y^2 - 1| = 4.05 \times 10^{-2}$ and $4.37 \times 10^{-2}$).
- **Stiff scaling failure:** All five methods stall on the unscaled TOV polytrope within $B = 4000$ NFE (medians $15.76\text{--}68.81$).

---

## Generated Figures

- `fig1_convergence_2x2.png` — Median relative $L^2$ error (with IQR bands) vs. cumulative NFE for Orders 1–4.
- `fig2_boxplots_10seed.png` — Final 10-seed relative $L^2$ error distributions for Orders 1–4.
- `fig3_perf_analysis_exact.jpeg` — Multi-panel summary of wall-clock time, median errors, Order 5b Friedmann constraint violation, and paired win counts.

---

## Requirements

- Python 3.9+
- PyTorch (`float64` enabled)
- NumPy, SciPy, Pandas, Matplotlib

---

## Citation

If you use this benchmark or code, please cite:

```bibtex
@article{hussain2026strictnfe,
  title   = {Strict-NFE Benchmarking of Adaptive Loss-Weighting Strategies for Physics-Informed Neural Networks in General Relativity and Cosmology},
  author  = {Hussain, Mirza Mudassar},
  year    = {2026},
  note    = {Submitted to Computer Physics Communications}
}
