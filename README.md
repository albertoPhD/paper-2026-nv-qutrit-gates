# Fast arbitrary qutrit gates for NV centers in the low-field regime

Alberto López-García, Marcel Morillas-Rozas, Alberto Mayorgas and Javier Cerrillo  
*EPJ Quantum Technology* **13**, 96 (2026) · [DOI](https://doi.org/10.1140/epjqt/s40507-026-00554-3)

[Published article (PDF)](article.pdf) · [Figure 1 notebook](figure_1.ipynb) · [Figure data (ZIP)](figure-data.zip) · [Zenodo](https://zenodo.org/records/23126570)

## Figure guide

| Figure | Calculation | Research material |
| --- | --- | --- |
| 1 | Pulse duration and infidelity for conventional and NV-ERC control | [Working notebook](figure_1.ipynb), cell 11 · [Portable script](figure_1.py) |
| 3 | Phase evolution for three drive strengths | `data_set_qutrit_fig_3/` in the [data archive](figure-data.zip) |
| 4 | Rotation angle and pulse timing | `data_set_qutrit_fig_4/` |
| 5 | Density matrix evolution under dephasing | `data_set_qutrit_fig_5/` |
| 6 | Average gate fidelity over the two-parameter sweep | `data_set_qutrit_fig_6/` |

Figures 2, 7 and 8 are diagrams. For Figures 3–6, the original numerical data are available. The original simulation notebooks have not been recovered.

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

The published PDF and data archive are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the third-party credits in the article.
