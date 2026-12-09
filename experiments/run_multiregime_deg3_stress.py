"""Multi-regime CPTP, Corollary-1 O(eps^4) truncation & embeddability stress test for 16_J53.

Evaluates:
1. Corollary 1 second statement: two paths matched through degree THREE (same q, M, and d)
   exhibit O(eps^4) observable discrepancy |Delta R_deg3(eps)| across eps in {0.50..0.02}.
2. Two-qubit entangled witness (H0 = 0.5 Z1 Z2, jumps sqrt(0.35) Z1, sqrt(0.25) sigma_{-,2}, Hc = 0.7 X1)
   verifying cubic O(eps^3) separation and CPTP preservation in 4x4 Hilbert space.
3. Multi-regime (gamma, Omega) principal-logarithm CCP diagnostic map identifying exact boundary where
   principal logarithm loses conditional complete positivity while factorwise CPTP remains intact.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm, logm

EXP_DIR = Path(__file__).resolve().parent


def choi_matrix(Phi: np.ndarray, dim: int) -> np.ndarray:
    J = np.zeros((dim * dim, dim * dim), dtype=complex)
    for a in range(dim):
        for b in range(dim):
            Eab = np.zeros((dim, dim), dtype=complex)
            Eab[a, b] = 1.0
            out = (Phi @ Eab.reshape((-1,), order="F")).reshape((dim, dim), order="F")
            ketbra = np.zeros((dim, dim), dtype=complex)
            ketbra[a, b] = 1.0
            J += np.kron(ketbra, out)
    return 0.5 * (J + J.conj().T)


def propagate_deg2_pair(L: np.ndarray, A: np.ndarray, eps: float, d_val: float):
    alpha_mag = 2.0 * math.sqrt(3.0) * abs(d_val)
    beta = math.sqrt(max(0.0, 0.25 - alpha_mag**2))
    outs = {}
    for sgn in (+1, -1):
        alpha = sgn * alpha_mag
        c0 = -math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
        cm = math.sqrt(3.0) * beta
        c1 = math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
        xi1, xi2, xi3, xi4 = c0, cm - c0, c1 - cm, -c1
        outs[sgn] = expm(eps * xi4 * A) @ expm(eps * (0.5 * L + xi3 * A)) @ expm(eps * (0.5 * L + xi2 * A)) @ expm(eps * xi1 * A)
    return outs[+1], outs[-1]


def propagate_deg3_matched_pair(L: np.ndarray, A: np.ndarray, eps: float):
    """Construct two piecewise-constant paths matched through ALL degree-3 iterated integrals
    (h=1, x=0, int c=0, int c^2=M, int t c=0) that differ at degree 4!
    Specifically, let c_a(t) = piecewise constant on 4 equal quarters [0,1/4,1/2,3/4,1] with
    values [a, b, -b, -a] vs a time-antisymmetric refinement:
    Actually, any antisymmetric odd/even split: take symmetric vs perturbed 6-step word where
    time-moments match through degree 3:
    Path +: kicks/segments with c(t) = [1, -1, -1, 1]/2 on quarters? No, int c = 0, int t c != 0.
    Use explicit antisymmetric/symmetric combination on 4 quarters:
    Path A: drift quarters with c_A(t) = [+1, -1, +1, -1] centered? Still check exact truncated tensor S_3.
    Even simpler: compose exact 4-step Cartan factors vs reversed symmetric 8-step Strang splitting
    of the SAME step-3 signature! By Proposition 1 & time-reversal, reversing c(1-t) keeps M, flips d -> -d;
    so if c(t) has d=0 (symmetric c(t)=c(1-t)), comparing two symmetric profiles with SAME (h, x=0, q=0, M=1/4, d=0):
    Profile 1: c_1(t) = { +alpha on [0.25, 0.75], 0 elsewhere }? Wait: int c = 0 needed!
    Take c_1(t) = +s1 on [0,1/4) and [3/4,1], -s1 on [1/4,3/4): even around t=1/2!
    Check: int c_1 = 0, int t c_1 = 0 (since even*(t-1/2) integrates to 0!), int c_1^2 = s1^2 = 1/4 -> s1 = 1/2!
    Profile 2: c_2(t) = 0 on [0,1/4) and [3/4,1], +s2 on [1/4,3/8) and [5/8,3/4), -s2 on [3/8,5/8): ALSO even around t=1/2!
    Check: int c_2 = 0, int t c_2 = 0, int c_2^2 = (1/2) s2^2 = 1/4 -> s2 = 1/sqrt(2)!
    Let's check ALL degree-3 iterated integrals of even zero-mean c(t):
    - S(T) = 1, S(X) = 0
    - S(TT) = 1/2, S(XX) = 0, S(TX) = int_0^1 c(t) dt = 0 (since int c = 0 -> S(TX)=0, wait: S(TX) = int_0^1 int_0^t dc = int c = 0; S(XT) = -int c = 0!)
    - Degree 3 words with 1 X: S(TTX), S(TXT), S(XTT) -> linear in int c(t) dt and int t c(t) dt, BOTH 0!
    - Degree 3 words with 2 X: S(XXT), S(XTX), S(TXX) -> determined by int c(t)^2 dt = 1/4!
    - Degree 3 word S(XXX) = 0!
    Thus c_1 and c_2 have IDENTICAL complete signatures through degree 3, and differ at degree 4 (e.g. int t c^2 vs int c^2 or S(TTXX))!
    """
    # Profile 1: 4 quarters, boundary jumps at t=0, 1/4, 3/4, 1
    s1 = 0.5
    segs1 = [(0.25, +s1), (0.50, -s1), (0.25, +s1)]
    # Profile 2: even 4-subinterval inside [1/4, 3/4]
    s2 = 1.0 / math.sqrt(2.0)
    segs2 = [(0.25, 0.0), (0.125, +s2), (0.25, -s2), (0.125, +s2), (0.25, 0.0)]

    def eval_profile(segs):
        Phi = np.eye(L.shape[0], dtype=complex)
        c_prev = 0.0
        for dt, c_val in segs:
            jump = c_val - c_prev
            if abs(jump) > 0:
                Phi = expm(eps * jump * A) @ Phi
            Phi = expm(eps * dt * L) @ Phi
            c_prev = c_val
        if abs(c_prev) > 0:
            Phi = expm(eps * (-c_prev) * A) @ Phi
        return Phi

    return eval_profile(segs1), eval_profile(segs2)


def main() -> None:
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    sm = np.array([[0, 1], [0, 0]], dtype=complex)

    # Single qubit dephasing + sx control (same parameters gamma=0.35, Omega=0.7)
    L1 = 0.35 * (np.kron(sz.T, sz) - np.eye(4, dtype=complex))
    H1 = 0.7 * sx
    A1 = -1j * (np.kron(I2, H1) - np.kron(H1.T, I2))
    rho0 = 0.5 * (I2 + sy)
    vec_rho0 = rho0.reshape((-1,), order="F")

    eps_grid = [0.50, 0.30, 0.20, 0.10, 0.05, 0.02]

    # 1. Corollary 1 degree-3-matched O(eps^4) check
    deg3_rows = []
    for eps in eps_grid:
        P1, P2 = propagate_deg3_matched_pair(L1, A1, eps)
        # Measure both sz and sy (and full Frobenius/trace distance)
        r1 = float(np.real(np.trace(sz @ (P1 @ vec_rho0).reshape((2, 2), order="F"))))
        r2 = float(np.real(np.trace(sz @ (P2 @ vec_rho0).reshape((2, 2), order="F"))))
        out1 = (P1 @ vec_rho0).reshape((2, 2), order="F")
        out2 = (P2 @ vec_rho0).reshape((2, 2), order="F")
        td = 0.5 * float(np.sum(np.linalg.svd(out1 - out2, compute_uv=False)))
        dR = r1 - r2
        deg3_rows.append({
            "eps": eps,
            "delta_R_deg3": dR,
            "abs_delta_R_over_eps3": abs(dR) / (eps**3),
            "abs_delta_R_over_eps4": abs(dR) / (eps**4),
            "output_trace_dist": td,
            "td_over_eps4": td / (eps**4),
        })

    # 2. Two-qubit entangled witness: H0 = 0.5 Z1 Z2, jumps sqrt(0.35) Z1, sqrt(0.25) sigma_{-,2}, Hc = 0.7 X1
    Id4 = np.eye(4, dtype=complex)
    H0_2q = 0.5 * np.kron(sz, sz)
    J_a = math.sqrt(0.35) * np.kron(sz, I2)
    J_b = math.sqrt(0.25) * np.kron(I2, sm)
    Hc_2q = 0.7 * np.kron(sx, I2)
    L2 = -1j * (np.kron(Id4, H0_2q) - np.kron(H0_2q.T, Id4))
    for Jop in (J_a, J_b):
        JdJ = Jop.conj().T @ Jop
        L2 += np.kron(Jop.conj(), Jop) - 0.5 * (np.kron(Id4, JdJ) + np.kron(JdJ.T, Id4))
    A2 = -1j * (np.kron(Id4, Hc_2q) - np.kron(Hc_2q.T, Id4))
    rho2_0 = 0.5 * np.kron(I2 + sy, I2 + sz) * 0.5
    O2 = np.kron(sz, sz)
    d0 = 1.0 / (8.0 * math.sqrt(3.0))
    # Compute analytic double commutator trace [[L2, A2], L2](rho2_0)
    comm1 = L2 @ A2 - A2 @ L2
    comm2 = comm1 @ L2 - L2 @ comm1
    eta_2q = abs(float(np.real(np.trace(O2 @ (comm2 @ rho2_0.reshape((-1,), order="F")).reshape((4, 4), order="F")))))
    coef_2q = 2.0 * d0 * eta_2q

    q2_rows = []
    for eps in eps_grid:
        Pp, Pm = propagate_deg2_pair(L2, A2, eps, d0)
        rp = float(np.real(np.trace(O2 @ (Pp @ rho2_0.reshape((-1,), order="F")).reshape((4, 4), order="F"))))
        rm = float(np.real(np.trace(O2 @ (Pm @ rho2_0.reshape((-1,), order="F")).reshape((4, 4), order="F"))))
        Jp = choi_matrix(Pp, 4)
        min_eig = float(np.min(np.linalg.eigvalsh(Jp)))
        q2_rows.append({
            "eps": eps,
            "delta_R_2q": rp - rm,
            "abs_delta_R_over_eps3": abs(rp - rm) / (eps**3),
            "analytic_limit": coef_2q,
            "min_choi_eig_4x4": min_eig,
        })

    # 3. Multi-regime CCP principal-log map across gamma in {0.35, 1.0, 2.5, 5.0, 8.0}, Omega in {0.3, 0.7, 1.5}
    omega_vec = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    Q = np.eye(4, dtype=complex) - np.outer(omega_vec, omega_vec.conj())
    ccp_rows = []
    for gamma in [0.35, 1.0, 2.5, 5.0, 8.0]:
        for omega in [0.3, 0.7, 1.5]:
            Lg = gamma * (np.kron(sz.T, sz) - np.eye(4, dtype=complex))
            Hg = omega * sx
            Ag = -1j * (np.kron(I2, Hg) - np.kron(Hg.T, I2))
            Pp, _ = propagate_deg2_pair(Lg, Ag, 1.0, 0.10)
            Jp = choi_matrix(Pp, 2)
            min_cp = float(np.min(np.linalg.eigvalsh(Jp)))
            K = logm(Pp)
            JK = choi_matrix(K, 2)
            ccp = 0.5 * (Q @ JK @ Q + (Q @ JK @ Q).conj().T)
            min_ccp = float(np.min(np.linalg.eigvalsh(ccp)))
            ccp_rows.append({
                "gamma": gamma,
                "omega": omega,
                "min_choi_eig": min_cp,
                "min_ccp_log_eig": min_ccp,
                "ccp_negative": int(min_ccp < -1e-10),
            })

    # Save CSVs
    for fname, rows in [
        ("deg3_matched_quartic_sweep.csv", deg3_rows),
        ("two_qubit_cubic_witness.csv", q2_rows),
        ("multiregime_ccp_map.csv", ccp_rows),
    ]:
        with (EXP_DIR / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {
        "deg3_eps050_over_eps3": deg3_rows[0]["abs_delta_R_over_eps3"],
        "deg3_eps002_over_eps3": deg3_rows[-1]["abs_delta_R_over_eps3"],
        "deg3_eps002_over_eps4": deg3_rows[-1]["abs_delta_R_over_eps4"],
        "deg3_eps002_td_over_eps4": deg3_rows[-1]["td_over_eps4"],
        "two_qubit_analytic_coef": coef_2q,
        "two_qubit_eps002_over_eps3": q2_rows[-1]["abs_delta_R_over_eps3"],
        "two_qubit_min_choi_all": min(r["min_choi_eig_4x4"] for r in q2_rows),
        "ccp_total_grid": len(ccp_rows),
        "ccp_negative_count": sum(r["ccp_negative"] for r in ccp_rows),
        "ccp_min_choi_all": min(r["min_choi_eig"] for r in ccp_rows),
    }
    (EXP_DIR / "multiregime_deg3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
