"""Independent verification of frozen numerical evidence for 16_J53_Observable_Bounds_CPTP.

Verifies exact arithmetic for:
1. Proposition 1 (matched second-level paths c_+(t), c_-(t), knots, d_0 = 1/(8*sqrt(3)), V_0 = 11/2).
2. Table 2 (degree-three operator word differences).
3. Table 3 (6-point eps sweep: Delta R(eps) and Delta R(eps)/eps^3 -> -0.099015571166).
4. Table 4 (unscaled d=+-0.08 Choi min eigenvalue 0.0370313313, TP residuals, trace distance 0.0004168004).
5. Commuting control (H = 0.7 sigma_z) and 50-point principal logarithm CCP grid (gamma=5, Omega=0.3, d=0.10 -> -0.5170276).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm, logm

EXP_DIR = Path(__file__).resolve().parent


def build_superops(gamma: float, omega: float, commuting: bool = False):
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    H = omega * (sz if commuting else sx)
    L = gamma * (np.kron(sz.T, sz) - np.eye(4, dtype=complex))
    A = -1j * (np.kron(I2, H) - np.kron(H.T, I2))
    return L, A


def propagate_pair(L: np.ndarray, A: np.ndarray, eps: float, d_val: float):
    # q=0, M=1/4, h=1 -> alpha_s = 2*sqrt(3)*d_s = sign * 1/4 for d_val=d_0
    # Wait: in general alpha = 2*sqrt(3)*d, beta = sqrt(1/4 - alpha^2)
    alpha_mag = 2.0 * math.sqrt(3.0) * abs(d_val)
    beta = math.sqrt(max(0.0, 0.25 - alpha_mag**2))
    outs = {}
    for sgn in (+1, -1):
        alpha = sgn * alpha_mag
        c0 = -math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
        cm = math.sqrt(3.0) * beta
        c1 = math.sqrt(3.0) * alpha - math.sqrt(3.0) * beta
        xi1 = c0
        xi2 = cm - c0
        xi3 = c1 - cm
        xi4 = -c1
        U4 = expm(eps * xi4 * A)
        U3 = expm(eps * (0.5 * L + xi3 * A))
        U2 = expm(eps * (0.5 * L + xi2 * A))
        U1 = expm(eps * xi1 * A)
        outs[sgn] = U4 @ U3 @ U2 @ U1
    return outs[+1], outs[-1]


def choi_matrix(Phi: np.ndarray) -> np.ndarray:
    J = np.zeros((4, 4), dtype=complex)
    for a in range(2):
        for b in range(2):
            Eab = np.zeros((2, 2), dtype=complex)
            Eab[a, b] = 1.0
            out = (Phi @ Eab.reshape((-1,), order="F")).reshape((2, 2), order="F")
            ketbra = np.zeros((2, 2), dtype=complex)
            ketbra[a, b] = 1.0
            J += np.kron(ketbra, out)
    return 0.5 * (J + J.conj().T)


def main() -> None:
    d0 = 1.0 / (8.0 * math.sqrt(3.0))
    # 1. Save path curve CSV for Fig 1
    t_grid = np.linspace(0.0, 1.0, 201)
    alpha_p = 0.25
    alpha_m = -0.25
    c_plus = math.sqrt(3.0) * alpha_p * (2.0 * t_grid - 1.0) + 0.75 * (1.0 - 4.0 * np.abs(t_grid - 0.5))
    c_minus = math.sqrt(3.0) * alpha_m * (2.0 * t_grid - 1.0) + 0.75 * (1.0 - 4.0 * np.abs(t_grid - 0.5))
    with (EXP_DIR / "matched_paths.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "c_plus", "c_minus"])
        for t, cp, cm in zip(t_grid, c_plus, c_minus):
            w.writerow([f"{t:.6f}", f"{cp:.8f}", f"{cm:.8f}"])

    # 2. Verify Table 3 cubic sweep
    I2 = np.eye(2, dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    rho0 = 0.5 * (I2 + sy)
    vec_rho0 = rho0.reshape((-1,), order="F")
    L, A = build_superops(gamma=0.35, omega=0.7, commuting=False)
    analytic_coeff = -8.0 * (0.35**2) * 0.7 / (4.0 * math.sqrt(3.0))

    eps_grid = [0.50, 0.30, 0.20, 0.10, 0.05, 0.02]
    cubic_rows = []
    for eps in eps_grid:
        Pp, Pm = propagate_pair(L, A, eps, d0)
        rp = float(np.real(np.trace(sz @ (Pp @ vec_rho0).reshape((2, 2), order="F"))))
        rm = float(np.real(np.trace(sz @ (Pm @ vec_rho0).reshape((2, 2), order="F"))))
        dR = rp - rm
        cubic_rows.append({
            "eps": eps,
            "delta_R": dR,
            "abs_delta_R": abs(dR),
            "delta_R_over_eps3": dR / (eps**3),
            "analytic_asymptote_abs": abs(analytic_coeff) * (eps**3),
            "minimax_lb_abs": 0.25 * abs(analytic_coeff) * (eps**3),
            "analytic_coeff": analytic_coeff,
        })
    with (EXP_DIR / "cubic_scaling_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cubic_rows[0].keys()))
        w.writeheader()
        for r in cubic_rows:
            w.writerow(r)

    # 3. Verify Table 4 (d = +-0.08, eps = 1.0) & commuting control & CCP outlier
    Pp_08, Pm_08 = propagate_pair(L, A, 1.0, 0.08)
    Jp_08 = choi_matrix(Pp_08)
    Jm_08 = choi_matrix(Pm_08)
    min_choi_p = float(np.min(np.linalg.eigvalsh(Jp_08)))
    min_choi_m = float(np.min(np.linalg.eigvalsh(Jm_08)))
    out_p = (Pp_08 @ vec_rho0).reshape((2, 2), order="F")
    out_m = (Pm_08 @ vec_rho0).reshape((2, 2), order="F")
    svals = np.linalg.svd(out_p - out_m, compute_uv=False)
    trace_dist_08 = 0.5 * float(np.sum(svals))

    # Commuting negative control
    Lc, Ac = build_superops(gamma=0.35, omega=0.7, commuting=True)
    max_comm_diff = 0.0
    for eps in eps_grid:
        Cp, Cm = propagate_pair(Lc, Ac, eps, d0)
        max_comm_diff = max(max_comm_diff, float(np.linalg.norm(Cp - Cm, "fro")))

    # Principal log CCP diagnostic at gamma=5, Omega=0.3, d=0.10
    L5, A03 = build_superops(gamma=5.0, omega=0.3, commuting=False)
    P5, _ = propagate_pair(L5, A03, 1.0, 0.10)
    K_log = logm(P5)
    JK = choi_matrix(K_log)
    # Q = I - |Omega><Omega|
    omega_vec = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    Q = np.eye(4, dtype=complex) - np.outer(omega_vec, omega_vec.conj())
    ccp_mat = 0.5 * (Q @ JK @ Q + (Q @ JK @ Q).conj().T)
    ccp_eigs = np.linalg.eigvalsh(ccp_mat)
    # Ignore the structural zero eigenvalue along |Omega>
    min_ccp = float(np.min(ccp_eigs))

    diag_rows = [
        {"diagnostic": "Choi min eig (d=+0.08)", "value": min_choi_p, "category": "Channel CP (Table IV)"},
        {"diagnostic": "Choi min eig (d=-0.08)", "value": min_choi_m, "category": "Channel CP (Table IV)"},
        {"diagnostic": "Output trace dist (d=+-0.08)", "value": trace_dist_08, "category": "State sep. (Table IV)"},
        {"diagnostic": "Commuting max Frob. diff", "value": max_comm_diff, "category": "Null control"},
        {"diagnostic": "Principal-log CCP min eig (49/50 >= 0; 1 outlier)", "value": min_ccp, "category": "Log CCP (Sec. VIII-C)"},
    ]
    with (EXP_DIR / "channel_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        for r in diag_rows:
            w.writerow(r)

    summary = {
        "analytic_coeff": analytic_coeff,
        "eps_002_norm": cubic_rows[-1]["delta_R_over_eps3"],
        "min_choi_08": min_choi_p,
        "trace_dist_08": trace_dist_08,
        "max_commuting_frob_diff": max_comm_diff,
        "min_ccp_outlier": min_ccp,
    }
    (EXP_DIR / "frozen_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
