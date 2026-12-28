import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ============ Paper-ready style ============
# If LaTeX is not installed in your system, set "text.usetex": False
mpl.rcParams.update({
    "text.usetex": True,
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
ratios = [2, 3, 5]   # Omega / (mu B)

# =========================
# Model functions
# =========================
def barOmega(r):
    return np.sqrt(1 + r**2 / 4)

def Tprime(r):
    # \bar{T}' in dimensionless time tau = muB*t
    return np.arccos(-4 / r**2) / barOmega(r)

def Tmax_full_xi(r):
    # Dimensionless time where xi reaches 0
    return np.pi / barOmega(r)

def xi_of_taub(taub, r):
    x = barOmega(r) * taub
    c = np.cos(x)
    s = np.sin(x)

    num = 1 - c
    den = np.sqrt((1 - c)**2 + (1 + r**2 / 4) * s**2)

    val = np.empty_like(taub)
    mask = den > 1e-14
    val[mask] = num[mask] / den[mask]
    val[~mask] = 0.0

    xi = 2 * np.arccos(np.clip(val, -1.0, 1.0))
    xi[~mask] = np.pi
    return xi

def theta5_of_taub(taub, r):
    x = barOmega(r) * taub
    A = (4 + r**2 * np.cos(x)) / (4 + r**2)
    return np.arccos(np.clip(A, -1.0, 1.0))

# =========================
# Data for first two plots:
# up to Tbar'
# =========================
data_short = {}

for r in ratios:
    tau_max = Tprime(r)
    tau = np.linspace(0, tau_max, 800)
    time_tbar = tau / tau_max   # time in units of Tbar'
    xi = xi_of_taub(tau, r)
    theta5 = theta5_of_taub(tau, r)
    data_short[r] = (time_tbar, tau, xi, theta5, tau_max)

# =========================
# Data for xi vs theta5:
# up to pi/barOmega so that xi reaches 0
# =========================
data_full = {}

for r in ratios:
    tau_max_full = Tmax_full_xi(r)
    tau = np.linspace(0, tau_max_full, 1200)
    xi = xi_of_taub(tau, r)
    theta5 = theta5_of_taub(tau, r)
    data_full[r] = (tau, xi, theta5, tau_max_full)

colors = ["blue", "red", "black"]
linestyles = ["-", "--", "-."]

# ==========================================================
# FIGURE 1: xi(t)
# ==========================================================
fig1, ax1 = plt.subplots(figsize=(6.8, 4.8))

for i, r in enumerate(ratios):
    time_tbar, tau, xi, theta5, tau_max = data_short[r]
    ax1.plot(
        time_tbar,
        xi / np.pi,
        color=colors[i],
        linestyle=linestyles[i],
        label=fr"$\Omega = {r}\,\mu B$"
    )

ax1.set_xlabel(r"Time ($\bar{T}'$)")
ax1.set_ylabel(r"$\xi(t)/\pi$")

ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1.02)

ax1.xaxis.set_major_locator(MultipleLocator(0.2))
ax1.xaxis.set_minor_locator(MultipleLocator(0.05))
ax1.yaxis.set_major_locator(MultipleLocator(0.2))
ax1.yaxis.set_minor_locator(MultipleLocator(0.05))

ax1.tick_params(top=True, right=True)
ax1.grid(False)

for spine in ax1.spines.values():
    spine.set_color("black")

leg1 = ax1.legend(
    frameon=True,
    fancybox=True,
    framealpha=1,
    loc="best"
)
leg1.get_frame().set_edgecolor("black")
leg1.get_frame().set_linewidth(0.8)
leg1.get_frame().set_facecolor("white")

plt.tight_layout()

plt.savefig(
    "xi_dynamics.pdf",
    bbox_inches="tight",
    transparent=True
)

plt.savefig(
    "xi_dynamics.png",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.show()

# ==========================================================
# FIGURE 2: theta5(t) and xi(theta5)
# ==========================================================
fig2, axes = plt.subplots(2, 1, figsize=(6.8, 8.0))

# ---------- (a) theta5(t) ----------
for i, r in enumerate(ratios):
    time_tbar, tau, xi, theta5, tau_max = data_short[r]
    axes[0].plot(
        time_tbar,
        theta5 / np.pi,
        color=colors[i],
        linestyle=linestyles[i],
        label=fr"$\Omega = {r}\,\mu B$"
    )

axes[0].text(
    0.03, 0.82,
    r"\textbf{(a)}",
    transform=axes[0].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[0].set_xlabel(r"Time ($\bar{T}'$)")
axes[0].set_ylabel(r"$\theta_{5}(t)/\pi$")

axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)
axes[0].xaxis.set_major_locator(MultipleLocator(0.2))
axes[0].xaxis.set_minor_locator(MultipleLocator(0.05))
axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
axes[0].yaxis.set_minor_locator(MultipleLocator(0.05))

# ---------- (b) xi(theta5) ----------
for i, r in enumerate(ratios):
    tau, xi, theta5, tau_max_full = data_full[r]
    axes[1].plot(
        theta5 / np.pi,
        xi / np.pi,
        color=colors[i],
        linestyle=linestyles[i]
    )

axes[1].text(
    0.03, 0.82,
    r"\textbf{(b)}",
    transform=axes[1].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[1].set_xlabel(r"$\theta_{5}(t)/\pi$")
axes[1].set_ylabel(r"$\xi(t)/\pi$")

axes[1].set_xlim(0.0, 1.00)
axes[1].set_ylim(0.0, 1.02)
axes[1].xaxis.set_major_locator(MultipleLocator(0.2))
axes[1].xaxis.set_minor_locator(MultipleLocator(0.05))
axes[1].yaxis.set_major_locator(MultipleLocator(0.2))
axes[1].yaxis.set_minor_locator(MultipleLocator(0.05))

# Legend only in panel (a)
leg2 = axes[0].legend(
    frameon=True,
    fancybox=True,
    framealpha=1,
    loc="upper right"
)
leg2.get_frame().set_edgecolor("black")
leg2.get_frame().set_linewidth(0.8)
leg2.get_frame().set_facecolor("white")

for ax in axes:
    ax.tick_params(top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("black")

plt.tight_layout()

plt.savefig(
    "theta5_and_xi_vs_theta5.pdf",
    bbox_inches="tight",
    transparent=True
)

plt.savefig(
    "theta5_and_xi_vs_theta5.png",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.show()
