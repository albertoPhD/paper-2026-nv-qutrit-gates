# Fast arbitrary qutrit gates for NV centers in the low-field regime

Alberto López-García, Marcel Morillas-Rozas, Alberto Mayorgas and Javier Cerrillo  
*EPJ Quantum Technology* **13**, 96 (2026) · [DOI](https://doi.org/10.1140/epjqt/s40507-026-00554-3)

[Published article (PDF)](article.pdf) · [Figure guide](#figure-guide) · [Figure data (ZIP)](figure-data.zip) · [Zenodo](https://zenodo.org/records/23126570)

## Figure guide

| Figure | Calculation | Research material |
| --- | --- | --- |
| 1 | Pulse duration and infidelity for conventional and NV-ERC control | [Working notebook](figure_1.ipynb), cell 11 · [Portable script](figure_1.py) |
| 3 | Phase ξ during the first transfer for Ω/(μB) = 2, 3 and 5 | [Notebook](figures_3_4.ipynb) · [Python](figures_3_4.py) |
| 4 | Rotation angle θ₅ over time and ξ as a function of θ₅ | [Notebook](figures_3_4.ipynb) · [Python](figures_3_4.py) |
| 5 | Dephasing, angular deviation and the length of the double-quantum Bloch vector | [Notebook](figures_5_6.ipynb) · [Python](figures_5_6.py) |
| 6 | Average gate infidelity versus rotation angle and coherence time | [Notebook](figures_5_6.ipynb) · [Python](figures_5_6.py) |

Figures 2, 7 and 8 are diagrams. The data archive groups the numerical results by published figure number.

The [λ₈ research script](lambda8.py) studies the phase dependence of the gate construction. This edition uses Matplotlib mathtext and includes additional numerical checks.

## Run Figure 1

The [notebook](figure_1.ipynb) preserves all 12 non-empty code cells from the working file, including earlier plotting variants. Outputs, personal metadata and a trailing empty cell were removed. Use Jupyter with NumPy, SciPy, Matplotlib and LaTeX. For a system without LaTeX, change `text.usetex` to `False` in the plotting settings.

**Run cell 11 on its own** for the grid deposited on Zenodo. Its NV-ERC sweep ends at Ω/(μB) = 100. Cell 12 extends the sweep to 120 and writes to the same filenames. Save the output of cell 11 before running later variants.

To reproduce the deposited grid without TeX, run the [Python export](figure_1.py) with Python 3.12 and `figure-data.zip` in the repository root.

```bash
python -m pip install -r requirements.txt
python figure_1.py
```

The export uses the last plotting variant with the cell 11 sweep limit. It compares both 1,000-point sweeps with the archived tables before saving the plots in `figures/`.

## Run Figures 3–6

The Python files preserve the research code recovered from July 2026 for Figures 3–4 and June 2026 for Figures 5–6. The notebooks are new editions of those code blocks, with section headings and external LaTeX rendering switched off. The calculation and plotting instructions otherwise match the scripts.

Install the dependencies in [requirements.txt](requirements.txt) and JupyterLab. Open either notebook and run the cells in order. Each writes PDF and PNG files to the working directory. For the original typography, run the Python scripts with LaTeX installed.

| Published figure | Output filename stem |
| --- | --- |
| 3 | `xi_dynamics` |
| 4 | `theta5_and_xi_vs_theta5` |
| 5 | `fig_dephasing_xi_dq_trajectory_dimensionless` |
| 6 | `fig_lambda5_dephasing_infidelity_dimensionless` |

The scripts number their plots locally. The second script also exports an intermediate plot of the effective phase, `fig_xi_eff_under_dephasing_dimensionless`.

### Comparison with the deposited data

A reference run with Python 3.14, NumPy 2.5.1, SciPy 1.18.1 and Matplotlib 3.11.2 reproduced the following archived values. The maximum absolute difference was zero in each comparison on that system. Floating-point rounding can vary between platforms.

- **Figures 3–4** · All columns in the nine CSV files, covering 8,400 rows across both time intervals.
- **Figure 5** · All six trajectories, including 7,200 density matrices from the NPZ files and the corresponding CSV observables.
- **Figure 6** · Both axes, average fidelities and infidelities on the full 200 × 200 grid. Fidelity ranges from 0.99719257 to 0.99999476.

The comparisons cover the numerical data. The PDF and PNG rendering depends on the installed fonts and TeX configuration.

The published PDF and data archive are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the third-party credits in the article.
