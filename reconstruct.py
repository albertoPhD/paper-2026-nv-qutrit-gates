"""Independent numerical reconstruction of Figs. 3–6, EPJ Quantum Technol. 13, 96.

Use units mu*B=1, basis (+, -, 0) and column-stacked density matrices.
The Zenodo tables are used as references only, never as simulated outputs.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "figure-data.zip"
RATIOS = (2, 3, 5)
TP = np.arccos(-4/9) / np.sqrt(1+9/4)
I = np.eye(3)
SZ = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
H = SZ + np.array([[0., 0., 1.5], [0., 0., 0.], [1.5, 0., 0.]])
L0 = -1j * (np.kron(I, H) - np.kron(H.T, I))
D = np.kron(SZ, SZ) - (np.kron(I, SZ@SZ) + np.kron(SZ@SZ, I))/2


def read(z, number, name):
    data = z.read(f"data_set_qutrit/data_set_qutrit_fig_{number}/{name}")
    if name.endswith(".npz"):
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            return dict(arrays)
    return np.genfromtxt(BytesIO(data), delimiter=",", names=True)


def compare(name, actual, expected, tol=1e-9):
    actual, expected = map(np.asarray, (actual, expected))
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected shape or non-finite data in {name}")
    err = np.max(np.abs(actual-expected))
    print(f"{name:<37} max |difference| = {err:.3g}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, equal_nan=False)


def angles(r, t):
    w = np.sqrt(1+r*r/4)
    xi = 2*np.arctan2(w*np.cos(w*t/2), np.sin(w*t/2))
    theta = 2*np.arcsin(r/(2*w)*np.sin(w*t/2))
    return xi, theta


def geometry(z, ax):
    for r in RATIOS:
        w = np.sqrt(1+r*r/4)
        t_prime = np.arccos(-4/r**2)/w
        times = np.linspace(0, t_prime, 800)
        xi, theta = angles(r, times)
        fig3 = read(z, 3, f"ratio_{r}.csv")
        a = read(z, 4, f"panel_a_ratio_{r}.csv")
        b = read(z, 4, f"panel_b_ratio_{r}.csv")
        label = f"r = {r}"
        compare(f"Fig 3, {label}", np.c_[times, xi], np.c_[fig3["muB_t"], fig3["xi_rad"]])
        compare(f"Fig 4a, {label}", np.c_[times, theta, xi],
                np.c_[a["muB_t"], a["theta5_rad"], a["xi_rad"]])
        ax[0].plot(times/t_prime, xi/np.pi, label=label)
        ax[1].plot(times/t_prime, theta/np.pi)
        times = np.linspace(0, np.pi/w, 1200)
        xi, theta = angles(r, times)
        compare(f"Fig 4b, {label}", np.c_[times, theta, xi],
                np.c_[b["muB_t"], b["theta5_rad"], b["xi_rad"]])
        ax[2].plot(theta/np.pi, xi/np.pi)
    ax[0].legend(frameon=False)


def trajectory(ratio):
    """Constant generator. One matrix exponential replaces 1,199 RK4 updates."""
    times = np.linspace(0, 1, 1200)
    step = expm((L0 + D/(TP*ratio)) * TP * times[1])
    rho = np.zeros((len(times), 9), complex)
    rho[0, -1] = 1
    for j in range(1, len(times)):
        rho[j] = step @ rho[j-1]
    rho = rho.reshape(-1, 3, 3).transpose(0, 2, 1)
    pop = (rho[:, 0, 0] + rho[:, 1, 1]).real
    longitudinal = (rho[:, 1, 1] - rho[:, 0, 0]).real
    transverse = 2*rho[:, 0, 1]
    xi = np.arctan2(transverse.imag, longitudinal)
    xi[0] = np.pi  # continuous limit, no DQ population at the origin
    norm = np.ones_like(times)
    norm[1:] = np.hypot(np.abs(transverse[1:]), longitudinal[1:])/pop[1:]
    return times, rho, xi, norm, pop


def dephasing(z, ax):
    for i, t2 in enumerate([np.inf, 4000, 2000, 1000, 500, 200]):
        ratio = t2/TP
        tag = f"dephasing_{i}" if i else "ideal"
        data = read(z, 5, tag+".csv")
        ref = read(z, 5, tag+".npz")
        t, rho, xi, norm, pop = trajectory(ratio)
        if not i:
            ideal = xi
        compare(f"Fig 5, {tag} density matrices", rho, ref["rho"], 2e-10)
        compare(f"Fig 5, {tag} observables", np.c_[t, xi, (xi-ideal)/np.pi, norm, pop],
                np.c_[data["t_over_Tprime"], data["xi_eff_rad"], data["delta_xi_over_pi"],
                      data["bloch_norm"], data["p_DQ"]], 2e-8)
        np.testing.assert_allclose(rho.trace(axis1=1, axis2=2), 1, rtol=0, atol=1e-11)
        if np.linalg.eigvalsh(rho).min() < -1e-10:
            raise ValueError("Density matrix failed positivity check")
        if i:
            ax[3].plot(t, (xi-ideal)/np.pi*1e4, label=f"{ratio:.0f}")
            ax[4].plot(t, (1-norm)*1e3)
    ax[3].legend(title="T₂*/T′", frameon=False, ncol=2, fontsize=8)


def gate_map(z, ax):
    # Ideal pre/post rotations cancel from the channel overlap by cyclicity.
    # Diagonalizing once per row lets us evaluate 200 durations together.
    theta = np.linspace(.02, .5, 200)*np.pi
    ratios = np.geomspace(200, 4000, 200)/TP
    times = np.arccos(np.clip(((1+9/4)*np.cos(theta)-1)/(9/4), -1, 1))/np.sqrt(1+9/4)
    params = read(z, 6, "gate_parameters.csv")
    compare("Fig 6, gate parameters", np.c_[theta, times/TP, angles(3, times)[0]],
            np.c_[params["theta5_rad"], params["t_gate_over_Tprime"], params["xi_gate_rad"]])
    target = np.stack([expm(L0*t) for t in times])
    fidelity = np.empty((len(ratios), len(theta)))
    for j, ratio in enumerate(ratios):
        generator = L0+D/(TP*ratio)
        eig, vec = np.linalg.eig(generator)
        evolution = (vec[None,:,:]*np.exp(times[:,None,None]*eig)) @ np.linalg.inv(vec)
        overlap = np.einsum("tij,tij->t", target.conj(), evolution)
        fidelity[j] = (overlap.real/3 + 1)/4
        if j in (0, 99, 199):
            for k in (0, 99, 199):
                np.testing.assert_allclose(evolution[k], expm(generator*times[k]), rtol=0, atol=1e-10)
    ref = read(z, 6, "gate_infidelity_grid.npz")
    compare("Fig 6, T2*/Tprime", ratios, ref["T2_over_Tprime"])
    compare("Fig 6, 40,000 fidelities", fidelity, ref["fidelity"], 1e-10)
    image = ax.pcolormesh(theta/np.pi, ratios, 1-fidelity, shading="auto",
                          norm=LogNorm(1e-5, 1e-2), cmap="magma")
    ax.set_yscale("log")
    ax.figure.colorbar(image, ax=ax, label="1 − average fidelity")


def main():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    ax = axes.ravel()
    with ZipFile(ARCHIVE) as z:
        geometry(z, ax)
        dephasing(z, ax)
        gate_map(z, ax[-1])
    for panel, title, x, y in zip(ax,
            ["3   Phase", "4a   Rotation", "4b   Angle relation",
             "5a   Phase shift", "5b   Loss of coherence", "6   Gate error"],
            ["t/T′", "t/T′", "θ₅/π", "t/T′", "t/T′", "θ₅/π"],
            ["ξ/π", "θ₅/π", "ξ/π", "10⁴ Δξ/π", "10³ (1 − |r|)", "T₂*/T′"]):
        panel.set(xlabel=x, ylabel=y)
        panel.set_title(title, loc="left", weight="bold", fontsize=12)
        panel.spines[["top", "right"]].set_visible(False)
    output = Path("figures")
    output.mkdir(exist_ok=True)
    fig.savefig(output/"figures_3_to_6.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

