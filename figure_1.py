"""Figure 1 for López-García et al., EPJ Quantum Technology 13, 96 (2026).

Exported from the final non-empty cell of the research notebook. The sweep ends
at 100 as in the archive. Rendering uses Matplotlib mathtext. The archive comparison below was added separately.
Run as a script from a checkout with figure-data.zip beside this file.
"""
from zipfile import ZipFile

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.ticker import (
    MultipleLocator,
    FixedLocator,
    FixedFormatter,
    NullFormatter
)

from scipy.linalg import expm
from pathlib import Path


# ============ Paper-ready style ============
# Use Matplotlib mathtext so the figure runs without a TeX installation.
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "axes.linewidth": 1.1,
    "lines.linewidth": 2.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 5,
    "xtick.minor.size": 3,
    "ytick.major.size": 5,
    "ytick.minor.size": 3,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.transparent": True,
})


# =========================
# Parameters
# =========================
mu = 0.01
B = 10.0
muB = mu * B

F_min = 0.98

conventional_color = "red"
erc_color = "blue"
vertical_color = "black"
horizontal_color = "gray"


# =========================
# Conventional pulse
# =========================
Omega_normalized = np.logspace(
    -2,
    np.log10(100),
    1000
)

Omega = (
    Omega_normalized
    * muB
)

T_pi = (
    np.sqrt(2) * np.pi
    / Omega
)

psi_0 = np.array(
    [0, 1, 0],
    dtype=complex
)

F_conv = np.zeros(
    len(Omega)
)

for i in range(len(Omega)):

    g = (
        Omega[i]
        / (2 * np.sqrt(2))
    )

    H_conv = np.array([
        [2*muB, g, 0],
        [g, 0, g],
        [0, g, 0]
    ], dtype=complex)

    psi_final = (
        expm(
            -1j
            * H_conv
            * T_pi[i]
        )
        @ psi_0
    )

    F_conv[i] = (
        np.abs(psi_final[2])**2
    )


# =========================
# Conventional cutoff
# =========================
corte = np.where(
    F_conv < F_min
)[0][0]

# Interpolation at F = F_min
x1 = np.log(
    Omega_normalized[corte-1]
)

x2 = np.log(
    Omega_normalized[corte]
)

F1 = F_conv[corte-1]
F2 = F_conv[corte]

fraction = (
    (F_min - F1)
    / (F2 - F1)
)

Omega_cut = np.exp(
    x1
    + fraction * (x2 - x1)
)

# Dimensionless duration muB*T_pi
T_pi_cut = (
    np.sqrt(2) * np.pi
    / Omega_cut
)

Omega_conv_plot = np.append(
    Omega_normalized[:corte],
    Omega_cut
)

T_conv_plot = np.append(
    muB * T_pi[:corte],
    T_pi_cut
)


# =========================
# NV-ERC pulse
# =========================
Omega_normalized_ERC = np.logspace(
    np.log10(2),
    np.log10(100),  # Zenodo and the preceding notebook cell end at 100.
    1000
)

Omega_ERC = (
    Omega_normalized_ERC
    * muB
)

Omega_bar = np.sqrt(
    muB**2
    + Omega_ERC**2 / 4
)

T_prime = (
    np.arccos(
        -4 * muB**2
        / Omega_ERC**2
    )
    / Omega_bar
)

T_double_prime = (
    2 * np.pi / Omega_bar
    - T_prime
)

T_bar = (
    T_prime
    + T_double_prime
)


# Basis |+>, |0>, |->
psi_plus1 = np.array(
    [1, 0, 1],
    dtype=complex
) / np.sqrt(2)

psi_minus1 = np.array(
    [1, 0, -1],
    dtype=complex
) / np.sqrt(2)

F_ERC = np.zeros(
    len(Omega_ERC)
)

for i in range(len(Omega_ERC)):

    # First pulse: phase 0
    H_1 = np.array([
        [0, Omega_ERC[i]/2, muB],
        [Omega_ERC[i]/2, 0, 0],
        [muB, 0, 0]
    ], dtype=complex)

    # Second pulse: phase pi
    H_2 = np.array([
        [0, -Omega_ERC[i]/2, muB],
        [-Omega_ERC[i]/2, 0, 0],
        [muB, 0, 0]
    ], dtype=complex)

    psi_final = (
        expm(
            -1j
            * H_2
            * T_double_prime[i]
        )
        @ expm(
            -1j
            * H_1
            * T_prime[i]
        )
        @ psi_plus1
    )

    F_ERC[i] = np.abs(
        np.vdot(
            psi_minus1,
            psi_final
        )
    )**2


# =========================
# Infidelity
# =========================
error_conv = (
    1 - F_conv
)

error_ERC_numerico = (
    1 - F_ERC
)

# Remove only numerical round-off
error_ERC = np.maximum(
    error_ERC_numerico,
    0
)

error_ERC[
    error_ERC < 1e-12
] = 0


# Repository check added after publication. Compare the arrays before plotting.
def check_archive(archive, filename, columns):
    folder = "data_set_qutrit/data_set_qutrit_fig_1/"
    with archive.open(folder + filename) as handle:
        reference = np.genfromtxt(handle, delimiter=",", names=True)
    if len(reference) != 1000:
        raise ValueError(f"{filename} has an unexpected number of rows")
    for column, actual in columns.items():
        np.testing.assert_allclose(
            actual, reference[column], rtol=0, atol=1e-10,
            equal_nan=False, err_msg=f"{filename} / {column}"
        )
    print(f"Checked {filename} against {len(reference)} archived rows")


with ZipFile(Path(__file__).with_name("figure-data.zip")) as archive:
    check_archive(archive, "conventional_full.csv", {
        "Omega_over_muB": Omega_normalized,
        "muB_t": muB*T_pi,
        "fidelity": F_conv,
        "infidelity": error_conv,
    })
    check_archive(archive, "nv_erc.csv", {
        "Omega_over_muB": Omega_normalized_ERC,
        "muB_Tprime": muB*T_prime,
        "muB_Tdoubleprime": muB*T_double_prime,
        "muB_duration_pair": muB*T_bar,
        "fidelity": F_ERC,
        "infidelity_raw": error_ERC_numerico,
        "infidelity_plotted": error_ERC,
    })


# ==========================================================
# FIGURE
# ==========================================================
fig, axes = plt.subplots(
    2, 1,
    figsize=(6.8, 7.5),
    sharex=True,
    gridspec_kw={
        "hspace": 0.08
    }
)


# ==========================================================
# (a) Pulse duration
# ==========================================================
axes[0].plot(
    Omega_conv_plot,
    T_conv_plot,
    color=conventional_color,
    linewidth=2.2,
    label=r"Conventional $T_{\pi}$",
    zorder=3
)

axes[0].plot(
    Omega_normalized_ERC,
    muB * T_bar,
    color=erc_color,
    linewidth=2.2,
    label=r"NV-ERC $\bar{T}$",
    zorder=3
)


# Conventional cutoff point
axes[0].plot(
    Omega_cut,
    T_pi_cut,
    marker="o",
    markersize=7,
    color=conventional_color,
    markeredgecolor="black",
    markeredgewidth=0.8,
    linestyle="none",
    zorder=5
)


# Arrowhead integrated into the NV-ERC curve
Omega_arrow_start = 11
Omega_arrow_end = 28

T_arrow_start = (
    2 * np.pi
    / np.sqrt(
        1
        + Omega_arrow_start**2 / 4
    )
)

T_arrow_end = (
    2 * np.pi
    / np.sqrt(
        1
        + Omega_arrow_end**2 / 4
    )
)

axes[0].annotate(
    "",
    xy=(
        Omega_arrow_end,
        T_arrow_end
    ),
    xytext=(
        Omega_arrow_start,
        T_arrow_start
    ),
    arrowprops={
        "arrowstyle": "-|>,head_length=1.25,head_width=0.25",
        "color": erc_color,
        "linewidth": 2.2,
        "mutation_scale": 12,
        "shrinkA": 0,
        "shrinkB": 0
    },
    zorder=5
)

axes[0].text(
    10,
    2.0,
    r"$\bar{T}\propto\Omega^{-1}\rightarrow 0$",
    color=erc_color,
    fontsize=12,
    ha="left",
    va="center"
)

# NV-ERC condition
axes[0].axvline(
    x=2,
    color=vertical_color,
    linestyle=":",
    linewidth=1.4,
    label=r"NV-ERC condition: $\Omega\geq2\mu B$",
    zorder=1
)


# Panel label
axes[0].text(
    0.03,
    0.82,
    "(a)", fontweight="bold",
    transform=axes[0].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[0].set_ylabel(
    r"$\mu B\,t$"
)

axes[0].set_xscale(
    "log"
)

axes[0].set_yscale(
    "log"
)

axes[0].set_xlim(
    1e-2,
    120
)

axes[0].set_ylim(
    8e-2,
    600
)

axes[0].tick_params(
    labelbottom=False
)


# Legend
leg = axes[0].legend(
    frameon=True,
    fancybox=True,
    framealpha=1,
    loc="lower left",
    fontsize=12.5,
    borderpad=0.55,
    labelspacing=0.45,
    handlelength=2.3,
    handletextpad=0.7
)

leg.get_frame().set_edgecolor(
    "black"
)

leg.get_frame().set_linewidth(
    0.8
)

leg.get_frame().set_facecolor(
    "white"
)


# ==========================================================
# (b) Infidelity
# ==========================================================
axes[1].plot(
    Omega_normalized,
    error_conv,
    color=conventional_color,
    linewidth=2.2,
    zorder=3
)

axes[1].plot(
    Omega_normalized_ERC,
    error_ERC,
    color=erc_color,
    linewidth=2.2,
    zorder=4,
    clip_on=True
)


# Conventional cutoff point
axes[1].plot(
    Omega_cut,
    1-F_min,
    marker="o",
    markersize=7,
    color=conventional_color,
    markeredgecolor="black",
    markeredgewidth=0.8,
    linestyle="none",
    zorder=5
)


# Fidelity threshold
axes[1].axhline(
    y=1-F_min,
    color=horizontal_color,
    linestyle=(0, (6, 2)),
    linewidth=1.3,
    zorder=1
)


# NV-ERC condition
axes[1].axvline(
    x=2,
    color=vertical_color,
    linestyle=":",
    linewidth=1.4,
    zorder=1
)


# Panel label
axes[1].text(
    0.03,
    0.86,
    "(b)", fontweight="bold",
    transform=axes[1].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[1].set_xlabel(
    r"$\Omega/(\mu B)$"
)

axes[1].set_ylabel(
    r"$1-F$"
)

axes[1].set_xscale(
    "log"
)

axes[1].set_xlim(
    1e-2,
    120
)

# Small lower margin
axes[1].set_ylim(
    -0.01,
    0.72
)

axes[1].yaxis.set_major_locator(
    MultipleLocator(0.1)
)

axes[1].yaxis.set_minor_locator(
    MultipleLocator(0.02)
)

axes[1].spines["bottom"].set_position(
    ("outward", 4)
)


# ==========================================================
# Inset: high-fidelity region
# ==========================================================
axins = axes[1].inset_axes([
    0.15,
    0.56,
    0.35,
    0.35
])

axins.set_facecolor(
    "white"
)

axins.plot(
    Omega_normalized,
    error_conv,
    color=conventional_color,
    linewidth=1.8,
    zorder=3
)

axins.plot(
    Omega_normalized_ERC,
    error_ERC,
    color=erc_color,
    linewidth=1.8,
    zorder=4,
    clip_on=True
)

axins.axhline(
    y=1-F_min,
    color=horizontal_color,
    linestyle=(0, (6, 2)),
    linewidth=1,
    zorder=1
)

axins.axvline(
    x=2,
    color=vertical_color,
    linestyle=":",
    linewidth=1,
    zorder=1
)

axins.plot(
    Omega_cut,
    1-F_min,
    marker="o",
    markersize=5,
    color=conventional_color,
    markeredgecolor="black",
    markeredgewidth=0.6,
    linestyle="none",
    zorder=5
)


# Fidelity threshold text
axins.text(
    0.42,
    0.73,
    r"$1-F=0.02$",
    transform=axins.transAxes,
    color=horizontal_color,
    fontsize=8.5,
    va="bottom"
)


# Text at the bottom of the inset
axins.text(
    0.50,
    0.07,
    r"High-fidelity region",
    transform=axins.transAxes,
    fontsize=9,
    ha="center",
    va="bottom"
)

axins.set_xscale(
    "log"
)

axins.set_xlim(
    0.3,
    3.2
)

# Small lower margin
axins.set_ylim(
    -0.001,
    0.03
)


# Inset x ticks
axins.xaxis.set_major_locator(
    FixedLocator([
        0.3,
        0.5,
        1,
        2,
        3
    ])
)

axins.xaxis.set_major_formatter(
    FixedFormatter([
        r"$0.3$",
        r"$0.5$",
        r"$1$",
        r"$2$",
        r"$3$"
    ])
)

axins.xaxis.set_minor_formatter(
    NullFormatter()
)


# Inset y ticks
axins.yaxis.set_major_locator(
    FixedLocator([
        0,
        0.01,
        0.02,
        0.03
    ])
)

axins.yaxis.set_major_formatter(
    FixedFormatter([
        r"$0$",
        r"$0.01$",
        r"$0.02$",
        r"$0.03$"
    ])
)

axins.yaxis.set_minor_locator(
    MultipleLocator(0.005)
)

axins.yaxis.set_minor_formatter(
    NullFormatter()
)

axins.tick_params(
    which="both",
    direction="in",
    top=True,
    right=True,
    labelsize=8.5
)

axins.spines["bottom"].set_position(
    ("outward", 2)
)


# ==========================================================
# Region represented in the inset
# ==========================================================
x_zoom_left = 0.3
x_zoom_right = 3.2

y_zoom_top = 0.03
y_zoom_bottom = -0.006

axes[1].plot(
    [
        x_zoom_left,
        x_zoom_left,
        x_zoom_right,
        x_zoom_right,
        x_zoom_left
    ],
    [
        y_zoom_bottom,
        y_zoom_top,
        y_zoom_top,
        y_zoom_bottom,
        y_zoom_bottom
    ],
    color="black",
    linewidth=0.8,
    linestyle="-",
    zorder=2
)


# =========================
# General axes style
# =========================
for ax in axes:

    ax.tick_params(
        which="both",
        top=True,
        right=True
    )

    ax.grid(False)

    for spine in ax.spines.values():

        spine.set_color(
            "black"
        )


for spine in axins.spines.values():

    spine.set_color(
        "black"
    )

    spine.set_linewidth(
        0.9
    )


fig.align_ylabels(
    axes
)

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    bottom=0.10,
    top=0.98,
    hspace=0.08
)


# =========================
# Save PDF and PNG
# =========================
output_folder = Path.cwd() / "figures"
output_folder.mkdir(exist_ok=True)

pdf_path = (
    output_folder
    / "duration_and_infidelity.pdf"
)

png_path = (
    output_folder
    / "duration_and_infidelity.png"
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
    transparent=True
)

fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)


# =========================
# Numerical checks
# =========================
print(
    "PDF saved in:",
    pdf_path.resolve()
)

print(
    "PNG saved in:",
    png_path.resolve()
)

print(
    "Conventional cutoff =",
    Omega_cut
)

print(
    "Fidelity at cutoff =",
    F_min
)

print(
    "muB*T_pi at cutoff =",
    T_pi_cut
)

print(
    "Initial conventional infidelity =",
    error_conv[0]
)

print(
    "Maximum numerical NV-ERC infidelity =",
    np.max(
        np.abs(
            error_ERC_numerico
        )
    )
)