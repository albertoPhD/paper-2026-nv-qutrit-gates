"""Independent geometry and readout checks for Figs. 2, 7 and 8.

All states are expressed in the ordered basis |+>, |->, |0>. Readout is an
ideal |0> projection. We test the information content of the diagrams using
explicit analysis unitaries, without assuming a specific phase calibration.
"""
import numpy as np
from scipy.linalg import expm
from lambda8 import U_exact, T_prime, T_double_prime, equatorial_state
from reconstruct import angles


def dq_frame(v):
    """Orthogonal completion in the double-quantum subspace, with determinant 1."""
    a, b = v[:2]
    return np.array([[a, -b.conjugate(), 0], [b, a.conjugate(), 0], [0, 0, 1]])


def check_arc():
    zero = np.eye(3)[:, 2]
    for r in (2., 3., 5.):
        t = np.linspace(0, T_prime(1., r), 101)[1:]
        xi, _ = angles(r, t)
        for time, phase in zip(t, xi):
            state = U_exact(time, 0., 1., r) @ zero
            state[2] = 0
            state /= np.linalg.norm(state)
            overlap = abs(np.vdot(state, equatorial_state(phase)))
            np.testing.assert_allclose(overlap, 1., atol=1e-12, rtol=0)
    print("Fig 2: 300 normalized DQ projections checked. At t=0 use the limit.")


def readout_settings():
    plus, minus, zero = np.eye(3, dtype=complex)
    pulse = U_exact(T_double_prime(1., 3.), 0., 1., 3.)
    bright = pulse.conj().T @ zero
    np.testing.assert_allclose(abs(bright[2]), 0, atol=1e-12)

    def to_zero(ray):
        return pulse @ dq_frame(bright) @ dq_frame(ray).conj().T

    # Row 2 of the lambda-5 rotation analyzes (|0> - |+>)/sqrt(2).
    l5 = np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]])
    mix = expm(1j*np.pi/4*l5)
    swap = dq_frame(-minus)
    phase = np.diag(np.exp(-1j*np.pi/6*np.array([1, 1, -2])))
    # The same eight settings must work for every input state.
    return np.stack([np.eye(3), to_zero(minus),
                     to_zero((plus+minus)/np.sqrt(2)),
                     to_zero((plus+1j*minus)/np.sqrt(2)),
                     mix, mix @ phase, mix @ swap, mix @ phase @ swap])


def check_tomography():
    transforms = readout_settings()
    for u in transforms:
        np.testing.assert_allclose(u.conj().T @ u, np.eye(3), atol=1e-12)
    rays = transforms[:, 2, :]
    effects = np.einsum("ki,kj->kij", rays.conj(), rays)
    frame = np.concatenate([np.eye(3)[None], effects])
    design = frame.transpose(0, 2, 1).reshape(9, 9)
    if np.linalg.matrix_rank(design) != 9:
        raise ValueError("Readout settings do not determine a trace-one qutrit")
    rng = np.random.default_rng(2026)
    worst = 0.
    for rank in (1, 3):
        for _ in range(100):
            a = rng.normal(size=(3, rank)) + 1j*rng.normal(size=(3, rank))
            rho = a @ a.conj().T
            rho /= np.trace(rho)
            p = (transforms @ rho @ transforms.conj().transpose(0, 2, 1))[:, 2, 2].real
            fitted = np.linalg.solve(design, np.r_[1., p]).reshape(3, 3)
            worst = max(worst, np.linalg.norm(fitted-rho))
    print(f"Figs 7–8: 200 noiseless states. Worst Frobenius error {worst:.3g}")
    if worst > 1e-12:
        raise AssertionError("Tomography round trip failed")


if __name__ == "__main__":
    check_arc()
    check_tomography()

