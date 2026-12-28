import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, LogLocator, MaxNLocator
from matplotlib.colors import LogNorm
from scipy.linalg import expm
from scipy.optimize import brentq


# ============================================================
# Paper-ready style
# ============================================================

USE_TEX = True  # If LaTeX is not installed, set this to False.

mpl.rcParams.update({
    "text.usetex": USE_TEX,
    "font.family": "serif",
    "axes.labelsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 12,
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


# ============================================================
# Basis and operators
# Basis: {|+>, |->, |0>}
# ============================================================

ket_plus  = np.array([1, 0, 0], dtype=complex)
ket_minus = np.array([0, 1, 0], dtype=complex)
ket_0     = np.array([0, 0, 1], dtype=complex)

I3 = np.eye(3, dtype=complex)

sigma_x = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

sigma_y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

sigma_z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)

lambda_5 = np.array([
    [0, 0, -1j],
    [0, 0, 0],
    [1j, 0, 0]
], dtype=complex)

# Spin-1 Sz written in the {|+>, |->, |0>} basis.
# Same collapse operator as in the original code.
Sz_pm0 = np.array([
    [0, 1, 0],
    [1, 0, 0],
    [0, 0, 0]
], dtype=complex)


# ============================================================
# Dimensionless ERC model
# ============================================================
#
# Physical effective Hamiltonian:
#
#     H' = muB h_r
#
# where
#
#     r = Omega / muB.
#
# Dimensionless time:
#
#     tau = muB t.
#
# Characteristic time:
#
#     Tp = muB * Tbar'.
#
# Plot/simulation time:
#
#     s = t / Tbar' = tau / Tp.
#
# Therefore, in the variable s:
#
#     d rho / ds = -i [Tp h_r, rho] + (1/T2bar) D[L] rho
#
# with
#
#     T2bar = T2* / Tbar'.
#
# Hence the simulation depends only on:
#
#     r = Omega/muB
#     T2bar = T2*/Tbar'
#
# No absolute Omega, muB, B, D, ns, us, MHz or GHz is used.
# ============================================================


def h_erc_dimless(r, alpha=0.0):
    """
    Dimensionless ERC Hamiltonian h_r = H'/muB.

    h_r = |-><+| + |+><-| 
        + r/2 ( e^{i alpha}|+><0| + e^{-i alpha}|0><+| )

    Basis: {|+>, |->, |0>}.
    """
    H = np.zeros((3, 3), dtype=complex)

    H[0, 1] = 1.0
    H[1, 0] = 1.0

    H[0, 2] = (r / 2.0) * np.exp(1j * alpha)
    H[2, 0] = (r / 2.0) * np.exp(-1j * alpha)

    return H


def Omega_bar_dimless(r):
    """
    Dimensionless Omega_bar/muB.
    """
    return np.sqrt(1.0 + r**2 / 4.0)


def Tprime_dimless(r):
    """
    Dimensionless characteristic time:

        Tp = muB * Tbar'

    Valid for r = Omega/muB >= 2.
    """
    if r < 2.0:
        raise ValueError("The NV-ERC expression for Tbar' requires r = Omega/muB >= 2.")

    return np.arccos(-4.0 / r**2) / Omega_bar_dimless(r)


def tau_from_s(s, r):
    """
    Convert normalized time s=t/Tbar' to tau=muB*t.
    """
    return np.asarray(s) * Tprime_dimless(r)


def xi_of_tau(tau, r):
    """
    xi(tau), where tau = muB*t is dimensionless.
    """
    tau = np.asarray(tau)

    ob = Omega_bar_dimless(r)
    x = ob * tau

    c = np.cos(x)
    st = np.sin(x)

    num = 1.0 - c
    den = np.sqrt((1.0 - c)**2 + (ob * st)**2)

    val = np.empty_like(tau, dtype=float)
    mask = den > 1e-14

    val[mask] = num[mask] / den[mask]
    val[~mask] = 0.0

    xi = 2.0 * np.arccos(np.clip(val, -1.0, 1.0))
    xi[~mask] = np.pi

    return xi


def xi_of_s(s, r):
    """
    xi(s), where s=t/Tbar' lies in [0,1].
    """
    return xi_of_tau(tau_from_s(s, r), r)


def theta5_of_tau(tau, r):
    """
    theta_5(tau), where tau = muB*t is dimensionless.
    """
    tau = np.asarray(tau)
    ob = Omega_bar_dimless(r)

    A = (
        np.cos(ob * tau) * (r / (2.0 * ob))**2
        + (1.0 / ob)**2
    )

    return np.arccos(np.clip(A, -1.0, 1.0))


def theta5_of_s(s, r):
    """
    theta_5(s), where s=t/Tbar' lies in [0,1].
    """
    return theta5_of_tau(tau_from_s(s, r), r)


def xi_of_s_scalar(s, r):
    return float(xi_of_s(np.array([s]), r)[0])


def theta5_of_s_scalar(s, r):
    return float(theta5_of_s(np.array([s]), r)[0])


def s_for_theta5(theta5_target, r):
    """
    Find s_gate = t_gate/Tbar' such that theta5(s_gate)=theta5_target.
    """
    theta_max = theta5_of_s_scalar(1.0, r)

    if theta5_target < 1e-12:
        return 0.0

    if theta5_target > theta_max + 1e-10:
        raise ValueError(
            f"theta5_target={theta5_target} exceeds maximum reachable theta5={theta_max}"
        )

    if abs(theta5_target - theta_max) < 1e-10:
        return 1.0

    f = lambda ss: theta5_of_s_scalar(ss, r) - theta5_target
    return brentq(f, 0.0, 1.0)


# ============================================================
# Lindblad evolution in normalized time s=t/Tbar'
# ============================================================

def lindblad_rhs(rho, H, collapse_ops):
    drho = -1j * (H @ rho - rho @ H)

    for gamma, L in collapse_ops:
        Ld = L.conj().T
        LdL = Ld @ L

        drho += gamma * (
            L @ rho @ Ld
            - 0.5 * (LdL @ rho + rho @ LdL)
        )

    return drho


def rk4_step(rho, ds, H, collapse_ops):
    k1 = lindblad_rhs(rho, H, collapse_ops)
    k2 = lindblad_rhs(rho + 0.5 * ds * k1, H, collapse_ops)
    k3 = lindblad_rhs(rho + 0.5 * ds * k2, H, collapse_ops)
    k4 = lindblad_rhs(rho + ds * k3, H, collapse_ops)

    rho_next = rho + (ds / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    rho_next = 0.5 * (rho_next + rho_next.conj().T)
    rho_next = rho_next / np.trace(rho_next)

    return rho_next


def simulate_rho_dimless(r, alpha, T2bar, nsteps=1200):
    """
    Simulate from s=0 to s=1, where s=t/Tbar'.

    Inputs:
        r      : Omega/muB
        T2bar  : T2*/Tbar'

    Internal equation:
        d rho / ds = -i [Tp h_r, rho] + (1/T2bar) D[L]rho
    """
    Tp = Tprime_dimless(r)

    H_s = Tp * h_erc_dimless(r, alpha)

    if np.isinf(T2bar):
        collapse_ops = []
    else:
        gamma_phi_s = 1.0 / T2bar
        collapse_ops = [(gamma_phi_s, Sz_pm0)]

    s_grid = np.linspace(0.0, 1.0, nsteps)
    ds = s_grid[1] - s_grid[0]

    rho = np.outer(ket_0, ket_0.conj())
    rhos = [rho.copy()]

    for _ in range(nsteps - 1):
        rho = rk4_step(rho, ds, H_s, collapse_ops)
        rhos.append(rho.copy())

    return s_grid, np.array(rhos)


# ============================================================
# Extract effective DQ angle and Bloch-vector norm
# ============================================================

def xi_eff_from_rho(rho, eps=1e-12):
    """
    Extract xi_eff and DQ Bloch-vector norm from rho.
    """
    rho_dq = rho[:2, :2]
    p_dq = np.real(np.trace(rho_dq))

    if p_dq < eps:
        return np.pi, 1.0, p_dq

    rho_dq_norm = rho_dq / p_dq

    rx = np.real(np.trace(rho_dq_norm @ sigma_x))
    ry = np.real(np.trace(rho_dq_norm @ sigma_y))
    rz = np.real(np.trace(rho_dq_norm @ sigma_z))

    rnorm = np.sqrt(rx**2 + ry**2 + rz**2)

    if rnorm < eps:
        return np.nan, rnorm, p_dq

    # Ideal trajectory convention:
    # r_DQ = (0, -sin xi, -cos xi)
    xi_eff = np.arctan2(-ry, -rz)

    if xi_eff < 0:
        xi_eff += 2.0 * np.pi

    if xi_eff > np.pi:
        xi_eff = 2.0 * np.pi - xi_eff

    return xi_eff, rnorm, p_dq


# ============================================================
# Superoperator tools for average gate fidelity
# ============================================================

def dagger(A):
    return A.conj().T


def unitary_super(U):
    """
    Column-stacking convention:
    vec(U rho U^dagger) = (U.conj() kron U) vec(rho).
    """
    return np.kron(U.conj(), U)


def dissipator_super(L):
    d = L.shape[0]
    I = np.eye(d, dtype=complex)
    LdL = dagger(L) @ L

    return (
        np.kron(L.conj(), L)
        - 0.5 * np.kron(I, LdL)
        - 0.5 * np.kron(LdL.T, I)
    )


def liouvillian(H, collapse_ops):
    d = H.shape[0]
    I = np.eye(d, dtype=complex)

    Lvec = -1j * (np.kron(I, H) - np.kron(H.T, I))

    for gamma, Lop in collapse_ops:
        Lvec += gamma * dissipator_super(Lop)

    return Lvec


def average_gate_fidelity(S_E, U_target):
    d = U_target.shape[0]
    S_U = unitary_super(U_target)

    F_e = np.trace(dagger(S_U) @ S_E) / (d * d)
    F_avg = (d * F_e + 1.0) / (d + 1.0)

    return float(np.real(F_avg))


def U_lambda5(theta5):
    return expm(1j * theta5 * lambda_5)


def outer(a, b):
    return np.outer(a, b.conj())


def xi_states_from_s(s_gate, r):
    """
    Return |xi>, |-xi>, |pi+xi>, |pi-xi> at s_gate=t_gate/Tbar'.
    """
    tau = float(tau_from_s(s_gate, r))
    ob = Omega_bar_dimless(r)

    x = ob * tau
    c = np.cos(x)
    st = np.sin(x)

    eta = np.sqrt((c - 1.0)**2 + (ob * st)**2)

    if eta < 1e-14:
        raise ValueError("xi states are undefined at s=0.")

    ket_xi = np.array([
        -1j * ob * st / eta,
        (c - 1.0) / eta,
        0
    ], dtype=complex)

    ket_minus_xi = np.array([
        1j * ob * st / eta,
        (c - 1.0) / eta,
        0
    ], dtype=complex)

    ket_pi_plus_xi = np.array([
        (c - 1.0) / eta,
        -1j * ob * st / eta,
        0
    ], dtype=complex)

    ket_pi_minus_xi = np.array([
        (c - 1.0) / eta,
        1j * ob * st / eta,
        0
    ], dtype=complex)

    return ket_xi, ket_minus_xi, ket_pi_plus_xi, ket_pi_minus_xi


def lambda5_noisy_channel_dimless(theta5, r, T2bar):
    """
    Effective lambda5 noisy channel in dimensionless units.

    Inputs:
        theta5 : target lambda5 angle
        r      : Omega/muB
        T2bar  : T2*/Tbar'

    Returns:
        S_total : noisy superoperator
        s_gate  : t_gate/Tbar'
        xi_gate : xi(s_gate)
    """
    alpha = 0.0
    Tp = Tprime_dimless(r)

    s_gate = s_for_theta5(theta5, r)
    xi_gate = xi_of_s_scalar(s_gate, r)

    if s_gate < 1e-14:
        return unitary_super(I3), s_gate, xi_gate

    ket_xi, ket_minus_xi, ket_pi_plus_xi, ket_pi_minus_xi = xi_states_from_s(
        s_gate, r
    )

    P = np.column_stack([
        ket_minus_xi,
        ket_pi_minus_xi,
        ket_0
    ])

    Q = (
        outer(ket_plus, ket_xi)
        + outer(ket_minus, ket_pi_plus_xi)
        + outer(ket_0, ket_0)
    )

    Dcorr = np.diag([-1, -1, 1]).astype(complex)

    H_s = Tp * h_erc_dimless(r, alpha)

    if np.isinf(T2bar):
        collapse_ops = []
    else:
        gamma_phi_s = 1.0 / T2bar
        collapse_ops = [(gamma_phi_s, Sz_pm0)]

    Lvec = liouvillian(H_s, collapse_ops)
    S_noisy_pulse = expm(Lvec * s_gate)

    S_total = (
        unitary_super(Q)
        @ S_noisy_pulse
        @ unitary_super(P)
        @ unitary_super(Dcorr)
    )

    return S_total, s_gate, xi_gate


# ============================================================
# Helpers for labels
# ============================================================

def sci_tex_clean(x):
    """
    Clean scientific notation for LaTeX labels.
    Example:
        3549 -> 3.5 x 10^3
        1775 -> 1.8 x 10^3
        887  -> 8.9 x 10^2
    """
    exponent = int(np.floor(np.log10(x)))
    coeff = x / (10 ** exponent)

    if np.isclose(coeff, 1.0, rtol=0.05):
        return rf"10^{{{exponent}}}"

    coeff_str = f"{coeff:.1f}".rstrip("0").rstrip(".")
    return rf"{coeff_str}\times10^{{{exponent}}}"


def contour_label_fmt(x):
    exponent = int(np.floor(np.log10(x)))
    coeff = x / (10 ** exponent)

    if np.isclose(coeff, 1.0):
        return rf"$10^{{{exponent}}}$"
    else:
        coeff_str = f"{coeff:.0f}"
        return rf"${coeff_str}\times10^{{{exponent}}}$"


def T2bar_label(value):
    return rf"$T_2^*/\bar{{T}}' \simeq {sci_tex_clean(value)}$"


def T2bar_short(value):
    return rf"{sci_tex_clean(value)}"


# ============================================================
# Global dimensionless parameters
# ============================================================

r = 3.0
alpha = 0.0
Tp = Tprime_dimless(r)  # Tp = muB * Tbar'

# These values reproduce the same effective T2*/Tbar' ratios
# as the previous physical-units code with:
#
#     muB = 0.1 ns^{-1}
#     Omega = 0.3 ns^{-1}
#     T2* = 40, 20, 10, 5, 2 us
#
# but here they are used only as dimensionless T2*/Tbar' values.
# No physical value of T2* is used in the simulation.

T2bar_list = [
    np.inf,
    4000.0 / Tp,
    2000.0 / Tp,
    1000.0 / Tp,
    500.0 / Tp,
    200.0 / Tp,
]

finite_T2bar_list = [
    4000.0 / Tp,
    2000.0 / Tp,
    1000.0 / Tp,
    500.0 / Tp,
    200.0 / Tp,
]

labels = {np.inf: r"ideal"}

for T2bar in finite_T2bar_list:
    labels[T2bar] = T2bar_label(T2bar)

COLORS = {
    "ideal": "black",
    finite_T2bar_list[0]: "purple",
    finite_T2bar_list[1]: "red",
    finite_T2bar_list[2]: "blue",
    finite_T2bar_list[3]: "green",
    finite_T2bar_list[4]: "orange",
}

LINESTYLES = {
    "ideal": ":",
    finite_T2bar_list[0]: "-",
    finite_T2bar_list[1]: "-",
    finite_T2bar_list[2]: "--",
    finite_T2bar_list[3]: "-.",
    finite_T2bar_list[4]: "-",
}

print("Dimensionless simulation parameters")
print("-----------------------------------")
print(f"r = Omega/muB        = {r:.6f}")
print(f"muB*Tbar'            = {Tp:.6f}")
print("No absolute Omega, muB, B, D, ns, us, MHz or GHz is used in the simulation.")
print("-----------------------------------")
print("Dephasing values")
print("-----------------------------------")
for T2bar in finite_T2bar_list:
    print(f"T2*/Tbar' = {T2bar:10.3f}")
print("-----------------------------------")


# ============================================================
# Simulation: xi_eff and DQ Bloch-vector norm
# ============================================================

results = {}

for T2bar in T2bar_list:

    s_grid, rhos = simulate_rho_dimless(
        r=r,
        alpha=alpha,
        T2bar=T2bar,
        nsteps=1200
    )

    xi_vals = []
    rnorm_vals = []
    p_dq_vals = []

    for rho in rhos:
        xi_eff, rnorm, p_dq = xi_eff_from_rho(rho)

        xi_vals.append(xi_eff)
        rnorm_vals.append(rnorm)
        p_dq_vals.append(p_dq)

    results[T2bar] = {
        "time_tbar": s_grid,
        "xi": np.array(xi_vals),
        "rnorm": np.array(rnorm_vals),
        "p_dq": np.array(p_dq_vals),
    }

xi_ideal = results[np.inf]["xi"]

# Consistency check with analytical xi(s)
xi_analytic = xi_of_s(results[np.inf]["time_tbar"], r)
max_err = np.nanmax(np.abs(xi_ideal - xi_analytic))

print("\nCheck")
print("-----")
print(f"max |xi_from_rho - xi_analytic| = {max_err:.3e} rad")
print("-----")


# ============================================================
# Figure 1: xi_eff(t)/pi
# ============================================================

fig1, ax1 = plt.subplots(figsize=(6.8, 4.8))

for T2bar in T2bar_list:

    time_tbar = results[T2bar]["time_tbar"]
    xi_plot = results[T2bar]["xi"] / np.pi

    key = "ideal" if np.isinf(T2bar) else T2bar

    ax1.plot(
        time_tbar,
        xi_plot,
        color=COLORS[key],
        linestyle=LINESTYLES[key],
        linewidth=2.2,
        label=labels[T2bar],
    )

ax1.set_xlabel(r"Time ($\bar{T}'$)")
ax1.set_ylabel(r"$\xi_{\rm eff}(t)/\pi$")

ax1.set_xlim(0, 1)
ax1.set_ylim(0.52, 1.02)

ax1.xaxis.set_major_locator(MultipleLocator(0.2))
ax1.xaxis.set_minor_locator(MultipleLocator(0.05))
ax1.yaxis.set_major_locator(MultipleLocator(0.1))
ax1.yaxis.set_minor_locator(MultipleLocator(0.025))

leg1 = ax1.legend(
    frameon=True,
    fancybox=True,
    framealpha=1,
    loc="upper right"
)

leg1.get_frame().set_edgecolor("black")
leg1.get_frame().set_linewidth(0.8)
leg1.get_frame().set_facecolor("white")

ax1.tick_params(top=True, right=True)
ax1.grid(False)

for spine in ax1.spines.values():
    spine.set_color("black")

plt.tight_layout()

plt.savefig(
    "fig_xi_eff_under_dephasing_dimensionless.pdf",
    bbox_inches="tight",
    transparent=True
)

plt.savefig(
    "fig_xi_eff_under_dephasing_dimensionless.png",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.show()


# ============================================================
# Figure 2: two-panel plot
# ============================================================

fig2, axes = plt.subplots(2, 1, figsize=(6.8, 8.0), sharex=False)

time_ideal = results[np.inf]["time_tbar"]

# ---------- Panel (a): angular deviation ----------

axes[0].plot(
    time_ideal,
    np.zeros_like(time_ideal),
    color=COLORS["ideal"],
    linestyle=LINESTYLES["ideal"],
    linewidth=2.0,
    label=labels[np.inf],
)

for T2bar in finite_T2bar_list:

    time_tbar = results[T2bar]["time_tbar"]
    delta_xi_scaled = 1e4 * (results[T2bar]["xi"] - xi_ideal) / np.pi

    axes[0].plot(
        time_tbar,
        delta_xi_scaled,
        color=COLORS[T2bar],
        linestyle=LINESTYLES[T2bar],
        linewidth=2.2,
        label=labels[T2bar],
    )

axes[0].text(
    0.03, 0.83,
    r"\textbf{(a)}",
    transform=axes[0].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[0].set_xlabel(r"Time ($\bar{T}'$)")
axes[0].set_ylabel(r"$\Delta\xi_{\rm eff}(t)/\pi$ ($10^{-4}$)")

axes[0].set_xlim(0, 1)
axes[0].xaxis.set_major_locator(MultipleLocator(0.2))
axes[0].xaxis.set_minor_locator(MultipleLocator(0.05))

ymax_scaled = 1.15 * max(
    np.nanmax(np.abs(1e4 * (results[T2bar]["xi"] - xi_ideal) / np.pi))
    for T2bar in finite_T2bar_list
)

axes[0].set_ylim(-0.05 * ymax_scaled, ymax_scaled)
axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))

leg2 = axes[0].legend(
    frameon=True,
    fancybox=True,
    framealpha=1,
    loc="upper left",
    bbox_to_anchor=(0.13, 0.88),
    borderaxespad=0.0
)

leg2.get_frame().set_edgecolor("black")
leg2.get_frame().set_linewidth(0.8)
leg2.get_frame().set_facecolor("white")


# ---------- Panel (b): DQ Bloch-vector loss ----------

for T2bar in T2bar_list:

    time_tbar = results[T2bar]["time_tbar"]
    rloss_plot = 1e3 * (1.0 - results[T2bar]["rnorm"])

    key = "ideal" if np.isinf(T2bar) else T2bar

    axes[1].plot(
        time_tbar,
        rloss_plot,
        color=COLORS[key],
        linestyle=LINESTYLES[key],
        linewidth=2.2,
        label=labels[T2bar],
    )

axes[1].text(
    0.03, 0.83,
    r"\textbf{(b)}",
    transform=axes[1].transAxes,
    fontsize=mpl.rcParams["axes.labelsize"]
)

axes[1].set_xlabel(r"Time ($\bar{T}'$)")
axes[1].set_ylabel(r"$1-|\vec{r}_{\rm DQ}(t)|$ ($10^{-3}$)")

axes[1].set_xlim(0, 1)

max_rloss = 1.15 * max(
    np.nanmax(1e3 * (1.0 - results[T2bar]["rnorm"]))
    for T2bar in finite_T2bar_list
)

# Small visual margin below zero, so the 0.0 tick is not glued to the corner
bottom_margin = 0.04 * max_rloss
axes[1].set_ylim(-bottom_margin, max_rloss)

yticks_b = np.linspace(0, max_rloss, 5)
axes[1].set_yticks(yticks_b)
axes[1].set_yticklabels([f"{y:.1f}" for y in yticks_b])

axes[1].xaxis.set_major_locator(MultipleLocator(0.2))
axes[1].xaxis.set_minor_locator(MultipleLocator(0.05))

for ax in axes:
    ax.tick_params(top=True, right=True)
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_color("black")

plt.tight_layout()

plt.savefig(
    "fig_dephasing_xi_dq_trajectory_dimensionless.pdf",
    bbox_inches="tight",
    transparent=True
)

plt.savefig(
    "fig_dephasing_xi_dq_trajectory_dimensionless.png",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.show()


# ============================================================
# Heatmap: lambda5 gate infidelity
# ============================================================

# Much higher resolution for the heatmap
N_THETA = 200
N_T2 = 200

theta_grid = np.linspace(0.02 * np.pi, 0.5 * np.pi, N_THETA)

# Direct dimensionless T2*/Tbar' grid.
# Same effective range as the previous physical code:
# T2* = 2--40 us with muB = 0.1 ns^{-1}.
T2bar_grid = np.geomspace(200.0 / Tp, 4000.0 / Tp, N_T2)

F_grid = np.zeros((len(T2bar_grid), len(theta_grid)))

for j, theta5 in enumerate(theta_grid):

    for i, T2bar in enumerate(T2bar_grid):

        S_gate, _, _ = lambda5_noisy_channel_dimless(
            theta5=theta5,
            r=r,
            T2bar=T2bar
        )

        F_grid[i, j] = average_gate_fidelity(
            S_gate,
            U_lambda5(theta5)
        )

infid_grid = np.maximum(1.0 - F_grid, 1e-15)


# ============================================================
# Figure 3: heatmap
# ============================================================

vmin = 1e-5
vmax = 1e-2
infid_plot = np.clip(infid_grid, vmin, vmax)

fig3, ax3 = plt.subplots(figsize=(6.8, 4.8))

pcm = ax3.pcolormesh(
    theta_grid / np.pi,
    T2bar_grid,
    infid_plot,
    shading="auto",
    norm=LogNorm(vmin=vmin, vmax=vmax),
    cmap="inferno",
    rasterized=True
)

ax3.set_yscale("log")

ax3.set_xlabel(r"$\theta_5/\pi$")
ax3.set_ylabel(r"$T_2^*/\bar{T}'$")

ax3.set_xlim(theta_grid[0] / np.pi, theta_grid[-1] / np.pi)
ax3.set_ylim(T2bar_grid[0], T2bar_grid[-1])

ax3.xaxis.set_major_locator(MultipleLocator(0.1))
ax3.xaxis.set_minor_locator(MultipleLocator(0.02))

# Manual y ticks for a cleaner logarithmic axis
yticks = [2e2, 5e2, 1e3, 2e3, 3e3]
yticklabels = [
    r"$2\times10^2$",
    r"$5\times10^2$",
    r"$10^3$",
    r"$2\times10^3$",
    r"$3\times10^3$",
]

ax3.set_yticks(yticks)
ax3.set_yticklabels(yticklabels)

# Minor log ticks without labels
ax3.yaxis.set_minor_locator(
    LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
)

Theta, T2mesh = np.meshgrid(theta_grid / np.pi, T2bar_grid)

# Contours: added one extra line and placed labels manually
contour_levels = [1e-4, 3e-4, 1e-3, 3e-3]

contour_levels = [
    lv for lv in contour_levels
    if np.nanmin(infid_grid) < lv < np.nanmax(infid_grid)
]

# Manual label positions: move labels away from the right boundary
manual_label_positions = {
    1e-4:  [(0.20, 2.80e3)],
    3e-4: [(0.30, 1.35e3)],
    1e-3: [(0.40, 4.70e2)],
    3e-3: [(0.30, 2.35e2)],
}

for lv in contour_levels:

    cs = ax3.contour(
        Theta,
        T2mesh,
        infid_grid,
        levels=[lv],
        colors="white",
        linewidths=0.9,
        alpha=0.95
    )

    # Only label if the contour actually exists
    has_contour = any(seg.size > 0 for seg in cs.allsegs[0])

    if has_contour:
        ax3.clabel(
            cs,
            inline=True,
            fontsize=10,
            fmt=contour_label_fmt,
            manual=manual_label_positions.get(lv, None)
        )

cbar = fig3.colorbar(pcm, ax=ax3)
cbar.set_label(r"Gate infidelity, $1-F_{\rm avg}$")
cbar.ax.yaxis.set_major_locator(LogLocator(base=10))

ax3.tick_params(top=True, right=True, which="both")
ax3.grid(False)

for spine in ax3.spines.values():
    spine.set_color("black")

plt.tight_layout()

plt.savefig(
    "fig_lambda5_dephasing_infidelity_dimensionless.pdf",
    bbox_inches="tight",
    transparent=True
)

plt.savefig(
    "fig_lambda5_dephasing_infidelity_dimensionless.png",
    dpi=800,
    bbox_inches="tight",
    transparent=True
)

plt.show()


# ============================================================
# Representative values
# ============================================================

theta_table = [np.pi/8, np.pi/4, np.pi/2]

# Same ordering as the old table: lowest to highest coherence time.
T2bar_table = [
    200.0 / Tp,
    500.0 / Tp,
    1000.0 / Tp,
    2000.0 / Tp,
    4000.0 / Tp,
]

print("\nRepresentative effective lambda5 gate fidelities")
print("-------------------------------------------------------------------------------------------------------------")
print(
    "theta5/pi     t_gate/Tbar'   xi/pi       "
    + "   ".join([f"F({T2bar_short(x)})" for x in T2bar_table])
)
print("-------------------------------------------------------------------------------------------------------------")

for theta5 in theta_table:

    s_gate = s_for_theta5(theta5, r)
    xi_gate = xi_of_s_scalar(s_gate, r)

    fidelities = []

    for T2bar in T2bar_table:

        S_gate, _, _ = lambda5_noisy_channel_dimless(
            theta5=theta5,
            r=r,
            T2bar=T2bar
        )

        F = average_gate_fidelity(
            S_gate,
            U_lambda5(theta5)
        )

        fidelities.append(F)

    print(
        f"{theta5/np.pi:9.3f}   "
        f"{s_gate:11.5f}   "
        f"{xi_gate/np.pi:8.4f}   "
        + "   ".join([f"{F:8.5f}" for F in fidelities])
    )

print("-------------------------------------------------------------------------------------------------------------")