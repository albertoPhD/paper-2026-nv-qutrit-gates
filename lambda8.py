#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.linalg import expm

# ============================================================
# Estilo LaTeX "paper-ready"
# ============================================================

mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 17,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 15,
    "axes.linewidth": 1.1,
    "lines.linewidth": 2.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 5,
    "xtick.minor.size": 3,
    "ytick.major.size": 5,
    "ytick.minor.size": 3,
    "xtick.top": True,
    "ytick.right": True,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
    "savefig.edgecolor": "none",
    "savefig.transparent": True,
})

# ============================================================
# Output directory
# ============================================================

OUTDIR = Path("numerical_analysis_figures")
OUTDIR.mkdir(exist_ok=True)

# ============================================================
# Physical parameters
# ============================================================

MU_B = 1.0
OMEGA = 3.0 * MU_B
ALPHA_PLOT = 0.37

# ============================================================
# Linear algebra helpers
# ============================================================

def outer(ket, bra):
    return np.outer(ket, np.conjugate(bra))

def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-15:
        raise ValueError("Attempted to normalize a near-zero vector.")
    return v / n

def process_fidelity(U, V):
    d = U.shape[0]
    return np.abs(np.trace(np.conjugate(U.T) @ V) / d) ** 2

def wrap_to_pi(x):
    return np.angle(np.exp(1j * x))

def matrix_in_basis(U, basis):
    n = len(basis)
    M = np.zeros((n, n), dtype=complex)
    for i, bi in enumerate(basis):
        for j, bj in enumerate(basis):
            M[i, j] = np.vdot(bi, U @ bj)
    return M

# ============================================================
# Basis {|+>, |->, |0>}
# ============================================================

ket_plus  = np.array([1.0, 0.0, 0.0], dtype=complex)
ket_minus = np.array([0.0, 1.0, 0.0], dtype=complex)
ket_0     = np.array([0.0, 0.0, 1.0], dtype=complex)

# ============================================================
# NV-ERC exact evolution
# ============================================================

def Omega_bar(muB=MU_B, Omega=OMEGA):
    return np.sqrt(muB**2 + (Omega**2) / 4.0)

def H_rwa(alpha, muB=MU_B, Omega=OMEGA):
    return np.array([
        [0.0,                               muB,                  0.5 * Omega * np.exp(1j * alpha)],
        [muB,                               0.0,                  0.0],
        [0.5 * Omega * np.exp(-1j * alpha), 0.0,                  0.0]
    ], dtype=complex)

def U_exact(t, alpha, muB=MU_B, Omega=OMEGA):
    return expm(-1j * H_rwa(alpha, muB, Omega) * t)

def T_prime(muB=MU_B, Omega=OMEGA):
    ob = Omega_bar(muB, Omega)
    return np.arccos(-(4.0 * muB**2) / (Omega**2)) / ob

def T_double_prime(muB=MU_B, Omega=OMEGA):
    ob = Omega_bar(muB, Omega)
    return 2.0 * np.pi / ob - T_prime(muB, Omega)

def phi_angle(muB=MU_B, Omega=OMEGA):
    return 2.0 * np.arccos(2.0 * muB / Omega)

# ============================================================
# Equatorial states
# ============================================================

def equatorial_state(theta):
    v = -1j * np.sin(theta / 2.0) * ket_plus - np.cos(theta / 2.0) * ket_minus
    return normalize(v)

def phi_basis(muB=MU_B, Omega=OMEGA):
    phi = phi_angle(muB, Omega)
    ket_minus_phi = equatorial_state(-phi)
    ket_pi_minus_phi = equatorial_state(np.pi - phi)
    return phi, ket_minus_phi, ket_pi_minus_phi, ket_0

# ============================================================
# Characteristic pair used in lambda_8
# ============================================================

def U_pair(theta, alpha, muB=MU_B, Omega=OMEGA):
    Tp = T_prime(muB, Omega)
    Td = T_double_prime(muB, Omega)
    return U_exact(Td, alpha + theta, muB, Omega) @ U_exact(Tp, alpha, muB, Omega)

def U_pair_ideal(theta, muB=MU_B, Omega=OMEGA):
    _, ket_minus_phi, ket_pi_minus_phi, ket0 = phi_basis(muB, Omega)
    return (
        np.exp(-1j * theta) * outer(ket0, ket0)
        + np.exp(1j * theta) * outer(ket_minus_phi, ket_minus_phi)
        + outer(ket_pi_minus_phi, ket_pi_minus_phi)
    )

# ============================================================
# DQ pi rotation exchanging |-phi> and |pi-phi>
# ============================================================

def R_DQ_perp(muB=MU_B, Omega=OMEGA):
    _, ket_minus_phi, ket_pi_minus_phi, ket0 = phi_basis(muB, Omega)
    return (
        outer(ket_pi_minus_phi, ket_minus_phi)
        - outer(ket_minus_phi, ket_pi_minus_phi)
        + outer(ket0, ket0)
    )

# ============================================================
# Implemented lambda_8 sequence
# ============================================================

def U_lambda8_impl(theta, alpha, muB=MU_B, Omega=OMEGA):
    Rperp = R_DQ_perp(muB, Omega)
    Upair = U_pair(theta, alpha, muB, Omega)
    return Rperp @ Upair @ np.conjugate(Rperp.T) @ Upair

# ============================================================
# Target operators
# ============================================================

def U_lambda8_spectral(theta, muB=MU_B, Omega=OMEGA):
    _, ket_minus_phi, ket_pi_minus_phi, ket0 = phi_basis(muB, Omega)
    return (
        np.exp(1j * theta) * (
            outer(ket_minus_phi, ket_minus_phi)
            + outer(ket_pi_minus_phi, ket_pi_minus_phi)
        )
        + np.exp(-2j * theta) * outer(ket0, ket0)
    )

def lambda8_generator(muB=MU_B, Omega=OMEGA):
    _, ket_minus_phi, ket_pi_minus_phi, ket0 = phi_basis(muB, Omega)
    return (
        outer(ket_minus_phi, ket_minus_phi)
        + outer(ket_pi_minus_phi, ket_pi_minus_phi)
        - 2.0 * outer(ket0, ket0)
    ) / np.sqrt(3.0)

def U_lambda8_general(theta, muB=MU_B, Omega=OMEGA):
    phi8 = np.sqrt(3.0) * theta
    lam8 = lambda8_generator(muB, Omega)
    return expm(1j * phi8 * lam8)

# ============================================================
# Diagnostics
# ============================================================

def phase_diagnostics(U, muB=MU_B, Omega=OMEGA):
    _, ket_minus_phi, ket_pi_minus_phi, ket0 = phi_basis(muB, Omega)
    basis = [ket_minus_phi, ket_pi_minus_phi, ket0]
    M = matrix_in_basis(U, basis)

    dq_mean = 0.5 * (M[0, 0] + M[1, 1])
    phase_dq = np.angle(dq_mean)
    phase_0 = np.angle(M[2, 2])
    phase_rel = wrap_to_pi(phase_dq - phase_0)

    dq_split = np.abs(M[0, 0] - M[1, 1])
    offdiag = np.linalg.norm(M - np.diag(np.diag(M)))

    return phase_dq, phase_0, phase_rel, dq_split, offdiag, M

# ============================================================
# Tick style helper
# ============================================================

def apply_ticks(ax):
    ax.tick_params(
        axis="both", which="major",
        direction="in",
        top=True, right=True,
        labeltop=False, labelright=False
    )
    ax.tick_params(
        axis="both", which="minor",
        direction="in",
        top=False, right=False
    )

# ============================================================
# Final paper figure
# ============================================================

def make_lambda8_paper_figure():
    thetas = np.linspace(0.0, 2.0 * np.pi, 600)

    rel_num = []
    rel_th = []

    phase_dq_num = []
    phase_0_num = []

    phase_dq_th = []
    phase_0_th = []

    f_spec = []
    f_gen = []
    err_spec = []
    err_pair = []
    dq_split_list = []
    offdiag_list = []

    for th in thetas:
        Uimpl = U_lambda8_impl(th, ALPHA_PLOT, MU_B, OMEGA)
        Uspec = U_lambda8_spectral(th, MU_B, OMEGA)
        Ugen = U_lambda8_general(th, MU_B, OMEGA)
        Upair = U_pair(th, ALPHA_PLOT, MU_B, OMEGA)
        Upair_id = U_pair_ideal(th, MU_B, OMEGA)

        phase_dq, phase_0, phase_rel, dq_split, offdiag, _ = phase_diagnostics(Uimpl, MU_B, OMEGA)

        rel_num.append(phase_rel / np.pi)
        rel_th.append(wrap_to_pi(3.0 * th) / np.pi)

        phase_dq_num.append(phase_dq / np.pi)
        phase_0_num.append(phase_0 / np.pi)

        phase_dq_th.append(wrap_to_pi(th) / np.pi)
        phase_0_th.append(wrap_to_pi(-2.0 * th) / np.pi)

        f_spec.append(process_fidelity(Uimpl, Uspec))
        f_gen.append(process_fidelity(Uimpl, Ugen))
        err_spec.append(np.linalg.norm(Uimpl - Uspec))
        err_pair.append(np.linalg.norm(Upair - Upair_id))
        dq_split_list.append(dq_split)
        offdiag_list.append(offdiag)

    rel_num = np.array(rel_num)
    rel_th = np.array(rel_th)
    phase_dq_num = np.array(phase_dq_num)
    phase_0_num = np.array(phase_0_num)
    phase_dq_th = np.array(phase_dq_th)
    phase_0_th = np.array(phase_0_th)
    f_spec = np.array(f_spec)
    f_gen = np.array(f_gen)
    err_spec = np.array(err_spec)
    err_pair = np.array(err_pair)
    dq_split_list = np.array(dq_split_list)
    offdiag_list = np.array(offdiag_list)

    fig, axes = plt.subplots(
        2, 1, figsize=(7.2, 8.6), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05]}
    )

    axes[0].plot(thetas / np.pi, rel_num, label="numeric")
    axes[0].plot(thetas / np.pi, rel_th, "--", label=r"$3\theta\ \mathrm{mod}\ 2\pi$")
    axes[0].set_ylabel(r"$\Phi_{\mathrm{rel}}/\pi$")
    leg0 = axes[0].legend(
        frameon=True,
        facecolor=(1, 1, 1, 0.02),
        edgecolor="black",
        loc="center right",
        fancybox=True
    )
    leg0.get_frame().set_linewidth(1.0)
    leg0.get_frame().set_linewidth(1.0)
    apply_ticks(axes[0])
    axes[0].text(
        0.03, 0.88, r"(a)",
        transform=axes[0].transAxes,
        fontsize=18
    )

    axes[1].plot(thetas / np.pi, phase_dq_num, label=r"numeric $\varphi_{DQ}$")
    axes[1].plot(thetas / np.pi, phase_dq_th, "--", label=r"$\theta\ \mathrm{mod}\ 2\pi$")
    axes[1].plot(thetas / np.pi, phase_0_num, label=r"numeric $\varphi_{|0\rangle}$")
    axes[1].plot(thetas / np.pi, phase_0_th, "--", label=r"$-2\theta\ \mathrm{mod}\ 2\pi$")
    axes[1].set_xlabel(r"$\theta/\pi$")
    axes[1].set_ylabel(r"phase$/\pi$")
    leg1 = axes[1].legend(
        frameon=True,
        facecolor=(1, 1, 1, 0.02),
        edgecolor="black",
        ncol=1,
        loc="upper center",
        fancybox=True
    )
    leg1.get_frame().set_linewidth(1.0)
    apply_ticks(axes[1])
    axes[1].text(
        0.03, 0.88, r"(b)",
        transform=axes[1].transAxes,
        fontsize=18
    )

    fig.tight_layout()
    fig.savefig(OUTDIR / "lambda8_paper_check.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "lambda8_paper_check.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(thetas / np.pi, err_spec)
    ax.set_xlabel(r"$\theta/\pi$")
    ax.set_ylabel(r"$\|U_{\mathrm{impl}}-U_{\mathrm{spectral}}\|$")
    apply_ticks(ax)
    fig.tight_layout()
    fig.savefig(OUTDIR / "lambda8_operator_norm_error.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "lambda8_operator_norm_error.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(thetas / np.pi, err_pair)
    ax.set_xlabel(r"$\theta/\pi$")
    ax.set_ylabel(r"$\|U_{\mathrm{pair}}(\theta,\alpha)-U_{\mathrm{pair}}^{\mathrm{ideal}}(\theta)\|$")
    apply_ticks(ax)
    fig.tight_layout()
    fig.savefig(OUTDIR / "lambda8_pair_operator_error.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "lambda8_pair_operator_error.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(thetas / np.pi, dq_split_list, label=r"$|M_{11}-M_{22}|$")
    ax.plot(thetas / np.pi, offdiag_list, label=r"$\|M-\mathrm{diag}(M)\|$")
    ax.set_xlabel(r"$\theta/\pi$")
    ax.set_ylabel("diagnostic error")
    ax.legend(
        frameon=True,
        framealpha=0.82,
        edgecolor="black",
        facecolor="white"
    )
    apply_ticks(ax)
    fig.tight_layout()
    fig.savefig(OUTDIR / "lambda8_diagonality_checks.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "lambda8_diagonality_checks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "thetas": thetas,
        "rel_num": rel_num,
        "rel_th": rel_th,
        "phase_dq_num": phase_dq_num,
        "phase_0_num": phase_0_num,
        "phase_dq_th": phase_dq_th,
        "phase_0_th": phase_0_th,
        "f_spec": f_spec,
        "f_gen": f_gen,
        "err_spec": err_spec,
        "err_pair": err_pair,
        "dq_split": dq_split_list,
        "offdiag": offdiag_list,
    }

# ============================================================
# Console summary
# ============================================================

def print_summary(data):
    theta0 = 0.73 * np.pi
    Up = U_pair(theta0, ALPHA_PLOT, MU_B, OMEGA)
    Up_id = U_pair_ideal(theta0, MU_B, OMEGA)

    alpha_list = np.linspace(0.0, 2.0 * np.pi, 9)
    pair_alpha_dep = 0.0
    impl_alpha_dep = 0.0
    Uref_pair = U_pair(theta0, alpha_list[0], MU_B, OMEGA)
    Uref_impl = U_lambda8_impl(theta0, alpha_list[0], MU_B, OMEGA)

    for a in alpha_list[1:]:
        pair_alpha_dep = max(pair_alpha_dep, np.linalg.norm(U_pair(theta0, a, MU_B, OMEGA) - Uref_pair))
        impl_alpha_dep = max(impl_alpha_dep, np.linalg.norm(U_lambda8_impl(theta0, a, MU_B, OMEGA) - Uref_impl))

    idx_worst = np.argmax(data["err_spec"])
    theta_worst = data["thetas"][idx_worst]
    Uworst = U_lambda8_impl(theta_worst, ALPHA_PLOT, MU_B, OMEGA)
    phase_dq, phase_0, rel_phase_worst, dq_split, offdiag, Mworst = phase_diagnostics(Uworst, MU_B, OMEGA)

    print("=" * 70)
    print("FINAL NUMERICAL CHECK OF THE LAMBDA_8 SECTION")
    print("=" * 70)
    print(f"mu B         = {MU_B:.6f}")
    print(f"Omega        = {OMEGA:.6f}")
    print(f"Omega_bar    = {Omega_bar(MU_B, OMEGA):.6f}")
    print(f"T'           = {T_prime(MU_B, OMEGA):.6f}")
    print(f"T''          = {T_double_prime(MU_B, OMEGA):.6f}")
    print(f"phi          = {phi_angle(MU_B, OMEGA):.6f} rad = {phi_angle(MU_B, OMEGA)/np.pi:.6f} pi")
    print(f"Output dir   = {OUTDIR.resolve()}")

    print("-" * 70)
    print("Characteristic-pair check")
    print(f"theta        = {theta0:.6f} rad = {theta0/np.pi:.6f} pi")
    print(f"pair fidelity= {process_fidelity(Up, Up_id):.12f}")
    print(f"alpha indep. = {pair_alpha_dep:.6e}")

    print("-" * 70)
    print("Corrected lambda_8 construction")
    print(f"worst theta  = {theta_worst:.6f} rad = {theta_worst/np.pi:.6f} pi")
    print(f"min fidelity = {np.min(data['f_spec']):.12f}")
    print(f"min fid gen. = {np.min(data['f_gen']):.12f}")
    print(f"max error    = {np.max(data['err_spec']):.6e}")
    print(f"rel. phase   = {rel_phase_worst:.6f} rad = {rel_phase_worst/np.pi:.6f} pi")
    print(f"phi_DQ       = {phase_dq:.6f} rad = {phase_dq/np.pi:.6f} pi")
    print(f"phi_|0>      = {phase_0:.6f} rad = {phase_0/np.pi:.6f} pi")
    print(f"DQ split     = {dq_split:.6e}")
    print(f"offdiag norm = {offdiag:.6e}")
    print(f"impl alpha   = {impl_alpha_dep:.6e}")

    print("-" * 70)
    print("Representative matrix in basis {|-phi>, |pi-phi>, |0>} at worst theta:")
    np.set_printoptions(precision=6, suppress=False)
    print(Mworst)

    print("=" * 70)
    print("\nDone. Figures saved in:", OUTDIR.resolve())

# ============================================================
# Main
# ============================================================

def main():
    data = make_lambda8_paper_figure()
    print_summary(data)
    # Repository regression checks on the full angle sweep.
    np.testing.assert_allclose(data["f_spec"], 1, rtol=0, atol=1e-11)
    np.testing.assert_allclose(data["f_gen"], 1, rtol=0, atol=1e-11)
    np.testing.assert_allclose(data["err_spec"], 0, rtol=0, atol=1e-11)

if __name__ == "__main__":
    main()