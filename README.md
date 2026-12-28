# Fast arbitrary qutrit gates for NV centers in the low-field regime

**Alberto López-García, Marcel Morillas-Rozas, Alberto Mayorgas and Javier Cerrillo**  
EPJ Quantum Technology **13**, 96 (2026) · [DOI 10.1140/epjqt/s40507-026-00554-3](https://doi.org/10.1140/epjqt/s40507-026-00554-3)

[Read the final article (PDF)](article.pdf) · [Figure data](figure-data.zip) · [Timing verification](verify_pulses.py) · [Preprint](https://arxiv.org/abs/2603.12984)

## What is in this repository?

The paper studies how to implement arbitrary three-level gates using the ground-state manifold of a nitrogen-vacancy center. The archived numerical tables cover pulse durations, phases, rotation angles and decoherence.

| Figure | Archived material |
| --- | --- |
| 1 | Conventional and effective Raman pulse times and fidelities |
| 3–4 | Phase and gate-angle trajectories at three drive ratios |
| 5 | Ideal and dephasing trajectories |
| 6 | Gate parameters and fidelity grid |

## Verify the pulse durations

Run **python verify_pulses.py** with Python 3.11 or later. No extraction or third-party packages are required.

For drive ratio r = Ω/(μB), the dimensionless angular frequency is w = √(1 + r²/4). The script evaluates the first transfer time arccos(−4/r²)/w and its complement within a period 2π/w. It also checks the conventional pulse duration π√2/r.

Across **2,000 archived rows** the maximum absolute timing error is **5.68 × 10⁻¹⁴** in dimensionless units. This is a new independent check of Fig. 1. The [original deposited archive](https://zenodo.org/records/23126570) provides data, not the authors' full gate synthesis notebooks.

## Attribution

The final PDF and the archive are unchanged copies of the publication and the authors' October 2026 v1.0 deposit. Both are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to any specific third-party credits in the paper. The ZIP is renamed from data_set_qutrit.zip. Related project · [NV control simulator](https://github.com/albertoPhD/quantum-control-simulator).
