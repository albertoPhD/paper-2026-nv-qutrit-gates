# Fast arbitrary qutrit gates for NV centers in the low-field regime

**Alberto López-García, Marcel Morillas-Rozas, Alberto Mayorgas and Javier Cerrillo**  
EPJ Quantum Technology **13**, 96 (2026) · [DOI 10.1140/epjqt/s40507-026-00554-3](https://doi.org/10.1140/epjqt/s40507-026-00554-3)

[Read the final article (PDF)](article.pdf) · [Figure data](figure-data.zip) · [Figure 1 code](figure_1.py) · [Timing verification](verify_pulses.py) · [Preprint](https://arxiv.org/abs/2603.12984)

## Run the numerical checks

Use Python 3.12 in a clean environment, with [figure-data.zip](figure-data.zip) in the repository root. No manual extraction or external TeX installation is needed.

    python -m pip install -r requirements.txt
    python verify_pulses.py
    python figure_1.py
    python lambda8.py
    python reconstruct.py
    python check_readout.py

![Numerical reconstruction of phase, rotation angle, dephasing and gate infidelity](figures_3_to_6.png)

### Where each calculation comes from

| Paper material | Implementation | What the script tests |
| --- | --- | --- |
| Figure 1 | [Research notebook export](figure_1.py) | Two pulse sweeps against 2,000 rows of the archived tables |
| Figure 2 | [Independent geometry check](check_readout.py) | 300 projections of the evolving state onto the double-quantum subspace |
| Figures 3–4 | [Independent reconstruction](reconstruct.py) | Phase and rotation angle at three drive ratios, including both time intervals in Fig. 4 |
| Figure 5 | [Independent reconstruction](reconstruct.py) | Six trajectories of 1,200 density matrices each, with trace and positivity checks |
| Figure 6 | [Independent reconstruction](reconstruct.py) | All 40,000 average gate fidelities in the 200 × 200 sweep |
| Figures 7–8 | [Independent readout check](check_readout.py) | Eight fluorescence settings plus the trace constraint recover 100 pure and 100 mixed states in the noiseless model |
| λ₈ construction | [Research script](lambda8.py) | 600 phase settings against the spectral form and matrix exponential |

The original figure notebook and the λ₈ research script were available locally. The underlying source files for Figures 3–6 were unavailable. The reconstruction uses the paper's equations and tests its outputs against the authors' [Zenodo archive](https://zenodo.org/records/23126570). Figures 2, 7 and 8 are diagrams. Their checks use the same physics and explicit analysis unitaries, without assuming a particular hardware phase calibration.

### Numerical conventions

The basis is ordered **|+⟩, |−⟩, |0⟩**, with μB = 1. Figure 5 uses the exponential of a constant Lindblad generator with γ = 1/T₂* and S_z coupling the two double-quantum states. The archived calculation used Runge–Kutta integration. At t = 0, the double-quantum population vanishes and ξ takes its continuous limit π.

For Figure 6, only the central pulse experiences dephasing. The ideal rotations before and after that pulse cancel in the channel overlap. The script diagonalizes each generator once per dephasing ratio and cross-checks nine propagators using direct exponentiation.

| Maximum absolute discrepancy in a reference run | Value |
| --- | ---: |
| Figures 3–4, angle and time columns | 7.2 × 10⁻¹⁴ or less |
| Figure 5, density matrix entries | 1.3 × 10⁻¹² or less |
| Figure 6, average gate fidelity | 1.9 × 10⁻¹⁵ or less |

The figure scripts write to **figures/**. The λ₈ script writes four diagnostic plots to **numerical_analysis_figures/**. It retains the calculation from the original research script, uses Matplotlib mathtext and adds numerical assertions. In its convention the generator angle is √3 times the swept phase θ.

## Recreate Figure 1

The [simulation and plotting script](figure_1.py) comes from the last non-empty cell of the research notebook for this figure. It propagates the three-level states under the conventional drive and the two NV-ERC pulses, locates the conventional 98% fidelity threshold and plots duration and infidelity. These two pulse protocols address different transitions, as discussed in the article.

The script checks both 1,000-point sweeps against the archived CSV files before writing a PDF and PNG to **figures/**. The checks use an absolute tolerance of 1e-10. The final working cell extends the NV-ERC grid to 120. For comparison with Zenodo, this export uses the preceding cell’s upper bound of 100. The pulse equations are unchanged. This version also uses Matplotlib mathtext and adds the archive checks.

### Verify the pulse durations

Run **python verify_pulses.py** with Python 3.11 or later. No extraction or third-party packages are required.

For drive ratio r = Ω/(μB), the dimensionless angular frequency is w = √(1 + r²/4). The script evaluates the first transfer time arccos(−4/r²)/w and its complement within a period 2π/w. It also checks the conventional pulse duration π√2/r.

Across **2,000 archived rows** the maximum absolute timing error is **5.68 × 10⁻¹⁴** in dimensionless units. This is a new independent check of Fig. 1. The [original deposited archive](https://zenodo.org/records/23126570) provides data, not the authors' full gate synthesis notebooks.

## Attribution

The final PDF and the archive are unchanged copies of the publication and the authors' October 2026 v1.0 deposit. Both are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to any specific third-party credits in the paper. The ZIP is renamed from data_set_qutrit.zip. Related project · [NV control simulator](https://github.com/albertoPhD/quantum-control-simulator).

