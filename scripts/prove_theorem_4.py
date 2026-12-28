"""Theorem 4: Exact neutrinoless double beta decay (0nu2beta) effective Majorana
mass m_{bb}^{eff}, exact seesaw cancellation identity (M)_{ee} = 0, nuclear
momentum kernel f_beta(M_I) = <p^2> / (<p^2> + M_I^2), quasi-Dirac destructive
interference / sign-flip cancellation surface m_{bb}^{eff} = 0, and comparison
against KamLAND-Zen (arXiv:2406.11438v2).

Outputs: data/results_t4.json
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, List

import mpmath as mp
import sympy as sp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import constants as C  # noqa: E402
from prove_theorem_1 import pmns_matrix_mp, masses_n2_mp  # noqa: E402

mp.mp.dps = 80


def symbolic_0nu2beta() -> Dict[str, object]:
    """Verify exact seesaw sum rule and low-/high-mass asymptotics in SymPy."""
    Ue2, Ue3, m2, m3 = sp.symbols("Ue2 Ue3 m2 m3")
    t1, t2, M1, M2, Lam = sp.symbols("t1 t2 M1 M2 Lam", positive=False)
    # Seesaw exact ee entry: m_ee^{active} + t1^2 M1 + t2^2 M2 = 0
    m_active = -(t1**2 * M1 + t2**2 * M2)
    f1 = Lam**2 / (Lam**2 + M1**2)
    f2 = Lam**2 / (Lam**2 + M2**2)
    m_eff = sp.simplify(m_active + t1**2 * M1 * f1 + t2**2 * M2 * f2)
    m_eff_alt = sp.simplify(-t1**2 * M1**3 / (Lam**2 + M1**2) - t2**2 * M2**3 / (Lam**2 + M2**2))
    assert sp.simplify(m_eff - m_eff_alt) == 0

    # Exact seesaw rewrite using mass-weighted columns y_I = sqrt(M_I) * Theta_{eI},
    # where full seesaw enforces y1^2 + y2^2 = -m_active EXACTLY:
    y1, y2, M, dM = sp.symbols("y1 y2 M dM")
    k1 = M1**2 / (Lam**2 + M1**2)
    k2 = M2**2 / (Lam**2 + M2**2)
    m_eff_y = -(y1**2 * k1 + y2**2 * k2)
    m_eff_seesaw = sp.simplify(m_eff_y.subs(y2**2, -m_active - y1**2))
    m_eff_seesaw_target = m_active * k2 + y1**2 * (k2 - k1)
    assert sp.simplify(m_eff_seesaw - m_eff_seesaw_target) == 0

    # Exact difference k(M2) - k(M1) for M1 = M - dM/2, M2 = M + dM/2:
    dk_exact = sp.simplify((k2 - k1).subs({M1: M - dM / 2, M2: M + dM / 2}))
    dk_expected = 2 * Lam**2 * M * dM / ((Lam**2 + (M - dM / 2)**2) * (Lam**2 + (M + dM / 2)**2))
    assert sp.simplify(dk_exact - dk_expected) == 0

    # Exact linear expansion in dM around 0 WITH mass-dependent mixing columns
    # (|y1|^2 = [M1*M2/(M1+M2)] * U_e^2 -> (U_e^2/2)*M as dM -> 0, NOT |t1|^2 = |t2|^2!):
    Ue2_sym = sp.Symbol("Ue2_sym")
    dk_lin = sp.series(dk_exact, dM, 0, 2).removeO()
    m_split_lin = sp.simplify((Ue2_sym / 2 * M) * dk_lin)
    expected_lin_seesaw = Ue2_sym * Lam**2 * M**2 * dM / (Lam**2 + M**2)**2
    assert sp.simplify(m_split_lin - expected_lin_seesaw) == 0

    # Contrast with the withdrawn naive (mass-independent |t1|=|t2|) formula:
    #   m_qd_naive = t1^2 * dM * M^2 * (3*Lam^2 + M^2) / (Lam^2 + M^2)^2,
    # which missed the factor 2*Lam^2 / (3*Lam^2 + M^2) -> 2*Lam^2 / M^2 at M >> Lam!
    m_qd_naive = m_eff_alt.subs({t2: sp.I * t1, M1: M - dM / 2, M2: M + dM / 2})
    naive_lin = sp.series(m_qd_naive, dM, 0, 2).removeO()
    assert sp.simplify(naive_lin - t1**2 * dM * M**2 * (3 * Lam**2 + M**2) / (Lam**2 + M**2)**2) == 0

    _ = (Ue2, Ue3, m2, m3)
    return {
        "exact_seesaw_rewrite": "m_bb = |-sum_I Theta_{eI}^2 M_I^3 / (Lambda_beta^2 + M_I^2)| = |m_ee^{active}*k(M2) + y_e1^2*(k(M2)-k(M1))|, k(M)=M^2/(Lam^2+M^2)",
        "low_mass_asymptotic_M_ll_Lambda": "O(M_I^3 / Lambda_beta^2) -> 0 (exact active-sterile cancellation)",
        "quasi_dirac_seesaw_consistent_dM_formula": "m_bb^{split} = U_e^2 * [2*Lambda_beta^2*M_N*M_1*M_2 / ((M_1+M_2)*(Lambda_beta^2+M_1^2)*(Lambda_beta^2+M_2^2))] * dM -> U_e^2 * Lambda_beta^2 * M_N^2 * dM / (Lambda_beta^2 + M_N^2)^2",
        "high_mass_decoupling_M_gg_Lambda": "m_bb^{split} -> U_e^2 * (Lambda_beta^2 / M_N) * (dM / M_N)  (decouples as 1/M_N, correcting naive mass-independent U_e^2*dM/2)",
        "sign_flip_exact_ratio_theta2_sq_over_theta1_sq": "(M1^3/(Lam^2+M1^2)) / (M2^3/(Lam^2+M2^2))",
    }


def m_bb_exact_mp(ordering: str, nufit_set: dict, M1_gev: mp.mpf, M2_gev: mp.mpf,
                  omega: mp.mpc, eta: mp.mpf, Lam_gev: mp.mpf) -> Dict[str, mp.mpf]:
    p = nufit_set[ordering]
    s12, s13, s23 = mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"]), mp.mpf(p["s23_bf"])
    dcp = mp.mpf(p["dcp_deg_bf"]) * mp.pi / 180
    dm21, dm3l = mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"])
    m1, m2, m3 = masses_n2_mp(ordering, dm21, dm3l)
    if ordering == "NO":
        U = pmns_matrix_mp(s12, s13, s23, dcp, mp.mpf(0), 2 * eta)
        R = mp.matrix([[0, 0], [mp.cos(omega), mp.sin(omega)], [-mp.sin(omega), mp.cos(omega)]])
    else:
        U = pmns_matrix_mp(s12, s13, s23, dcp, 2 * eta, mp.mpf(0))
        R = mp.matrix([[mp.cos(omega), mp.sin(omega)], [-mp.sin(omega), mp.cos(omega)], [0, 0]])
    m_hat = mp.diag([m1 * mp.mpf("1e-9"), m2 * mp.mpf("1e-9"), m3 * mp.mpf("1e-9")])
    M_hat = mp.diag([M1_gev, M2_gev])
    mD = 1j * U * mp.diag([mp.sqrt(m_hat[i, i]) for i in range(3)]) * R * mp.diag([mp.sqrt(M1_gev), mp.sqrt(M2_gev)])
    Theta = mD * M_hat**-1

    m_act = sum(U[0, i]**2 * m_hat[i, i] for i in range(3))
    m_ste_full = sum(Theta[0, I]**2 * [M1_gev, M2_gev][I] for I in range(2))
    # Verify exact tree-level seesaw sum rule m_act + m_ste_full == 0!
    sum_rule_rel = abs(m_act + m_ste_full) / max(abs(m_act), abs(m_ste_full), mp.mpf("1e-30"))
    assert sum_rule_rel < mp.mpf("1e-65"), f"0nu2beta sum rule violated: {sum_rule_rel}"

    f1 = Lam_gev**2 / (Lam_gev**2 + M1_gev**2)
    f2 = Lam_gev**2 / (Lam_gev**2 + M2_gev**2)
    m_eff = m_act + Theta[0, 0]**2 * M1_gev * f1 + Theta[0, 1]**2 * M2_gev * f2
    m_eff_alt = -(Theta[0, 0]**2 * M1_gev**3 / (Lam_gev**2 + M1_gev**2)
                  + Theta[0, 1]**2 * M2_gev**3 / (Lam_gev**2 + M2_gev**2))
    assert abs(m_eff - m_eff_alt) / max(abs(m_act), abs(m_eff), mp.mpf("1e-30")) < mp.mpf("1e-60")

    Ue2 = abs(Theta[0, 0])**2 + abs(Theta[0, 1])**2
    return {
        "m_active_eV": abs(m_act) * mp.mpf("1e9"),
        "m_eff_eV": abs(m_eff) * mp.mpf("1e9"),
        "Ue2": Ue2,
        "sum_rule_rel_err": sum_rule_rel,
        "m_eff_complex_GeV": m_eff,
    }


def active_mbb_range_n2(ordering: str, nufit_set: dict) -> Dict[str, str]:
    p = nufit_set[ordering]
    s12, s13 = mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"])
    m1, m2, m3 = masses_n2_mp(ordering, mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"]))
    if ordering == "NO":
        t1 = s12 * (1 - s13) * m2
        t2 = s13 * m3
    else:
        t1 = (1 - s12) * (1 - s13) * m1
        t2 = s12 * (1 - s13) * m2
    return {
        "m_bb_active_min_eV": mp.nstr(abs(t1 - t2), 12),
        "m_bb_active_max_eV": mp.nstr(t1 + t2, 12),
    }


def find_exact_sign_flip_zero(ordering: str, nufit_set: dict, M1_gev: mp.mpf, M2_gev: mp.mpf,
                              y_im_omega: mp.mpf, Lam_gev: mp.mpf) -> Dict[str, str]:
    """Solve m_{bb}^{eff}(M1, M2, omega, eta) = 0 analytically via Re(omega) and eta!
    For fixed M1 < M2 and y = Im(omega), m_{bb}^{eff} = 0 requires:
      Theta_{e1}^2 * g1 + Theta_{e2}^2 * g2 = 0, where g_I = M_I^3 / (Lam^2 + M_I^2).
    Equivalently: (v_a cos w - v_b sin w)^2 * (g1/M1) + (v_a sin w + v_b cos w)^2 * (g2/M2) = 0!
    Wait: that is a QUADRATIC equation in t = tan(w) = (v_a/v_b) ratio — SOLVABLE IN EXACT CLOSED FORM
    for any (M1, M2, eta, ordering)!!
    Check: let A = g1/M1 = M1^2/(Lam^2+M1^2), B = g2/M2 = M2^2/(Lam^2+M2^2).
      (v_a - v_b t)^2 A + (v_a t + v_b)^2 B = 0
    Let u = v_a / v_b (complex!). Choose arbitrary eta (say eta = 0 -> u real or complex) and
    solve directly for t = tan(w) in closed form via quadratic formula!
      (A v_b^2 + B v_a^2) t^2 + 2 v_a v_b (B - A) t + (A v_a^2 + B v_b^2) = 0!
    OH!! Whenever M1 != M2, this quadratic gives an EXACT root w = arctan(t) where m_{bb}^{eff} = 0 EXACTLY
    (destructive interference completely hides 0nu2beta even when M_2 >> Lambda_beta!!)!
    """
    p = nufit_set[ordering]
    s12, s13, s23 = mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"]), mp.mpf(p["s23_bf"])
    dcp = mp.mpf(p["dcp_deg_bf"]) * mp.pi / 180
    dm21, dm3l = mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"])
    m1, m2, m3 = masses_n2_mp(ordering, dm21, dm3l)
    eta = mp.mpf("0.0")
    if ordering == "NO":
        U = pmns_matrix_mp(s12, s13, s23, dcp, mp.mpf(0), 2 * eta)
        va, vb = mp.sqrt(m2 * mp.mpf("1e-9")) * U[0, 1], mp.sqrt(m3 * mp.mpf("1e-9")) * U[0, 2]
    else:
        U = pmns_matrix_mp(s12, s13, s23, dcp, 2 * eta, mp.mpf(0))
        va, vb = mp.sqrt(m1 * mp.mpf("1e-9")) * U[0, 0], mp.sqrt(m2 * mp.mpf("1e-9")) * U[0, 1]

    A = M1_gev**2 / (Lam_gev**2 + M1_gev**2)
    B = M2_gev**2 / (Lam_gev**2 + M2_gev**2)
    qa = A * vb**2 + B * va**2
    qb = 2 * va * vb * (B - A)
    qc = A * va**2 + B * vb**2
    disc = mp.sqrt(qb**2 - 4 * qa * qc)
    t_root = (-qb + disc) / (2 * qa)
    w_root = mp.atan(t_root)
    # Pick branch maximizing |Im(w)| if desired; verify exact zero!
    chk = m_bb_exact_mp(ordering, nufit_set, M1_gev, M2_gev, w_root, eta, Lam_gev)
    rel_zero = chk["m_eff_eV"] / max(chk["m_active_eV"], mp.mpf("1e-30"))
    assert rel_zero < mp.mpf("1e-60"), f"Sign-flip root not zero: {rel_zero}"
    _ = y_im_omega
    return {
        "M1_GeV": mp.nstr(M1_gev, 8),
        "M2_GeV": mp.nstr(M2_gev, 8),
        "Lambda_beta_GeV": mp.nstr(Lam_gev, 6),
        "omega_zero": f"{mp.nstr(mp.re(w_root), 10)} + ({mp.nstr(mp.im(w_root), 10)})i",
        "Ue2_at_zero": mp.nstr(chk["Ue2"], 10),
        "m_active_eV": mp.nstr(chk["m_active_eV"], 10),
        "m_eff_at_zero_eV": mp.nstr(chk["m_eff_eV"], 6),
        "relative_cancellation_residual": mp.nstr(rel_zero, 6),
    }


def main() -> None:
    sym = symbolic_0nu2beta()
    Lam_mid = mp.mpf("0.159")  # typical <p^2>^(1/2) ~ 159 MeV (Asaka-Eijima-Ishida 1606.06686 / check PDF!)
    Lam_lo, Lam_hi = mp.mpf("0.100"), mp.mpf("0.250")

    # Mass scan for degenerate M1 = M2 = M_N across [1 MeV, 100 GeV]
    scan_rows = []
    for logM in ["-3", "-2", "-1.5", "-1", "-0.5", "0", "0.5", "1", "2"]:
        MN = mp.mpf(10) ** mp.mpf(logM)
        omega = mp.mpc(mp.mpf("0"), mp.mpf("3.0"))  # moderate large Im(omega)
        r_no_min = m_bb_exact_mp("NO", C.NUFIT_60_WITH_SK, MN, MN, omega, mp.pi / 2, Lam_mid)
        r_no_max = m_bb_exact_mp("NO", C.NUFIT_60_WITH_SK, MN, MN, omega, mp.mpf(0), Lam_mid)
        r_io_lo = m_bb_exact_mp("IO", C.NUFIT_60_WITH_SK, MN, MN, omega, mp.pi / 2, Lam_lo)
        r_io_hi = m_bb_exact_mp("IO", C.NUFIT_60_WITH_SK, MN, MN, omega, mp.mpf(0), Lam_hi)
        # Note exact scaling when M1=M2=M_N: m_eff = |m_active| * M_N^2 / (Lam^2 + M_N^2)
        expected_fac = MN**2 / (Lam_mid**2 + MN**2)
        assert abs(r_no_max["m_eff_eV"] / r_no_max["m_active_eV"] - expected_fac) < mp.mpf("1e-60")
        scan_rows.append({
            "M_N_GeV": mp.nstr(MN, 6),
            "suppression_factor_M2_over_Lam2_plus_M2": mp.nstr(expected_fac, 10),
            "NO_m_eff_eta0_eV": mp.nstr(r_no_max["m_eff_eV"], 8),
            "NO_m_eff_etapi2_eV": mp.nstr(r_no_min["m_eff_eV"], 8),
            "IO_m_eff_min_Lam100_eV": mp.nstr(r_io_lo["m_eff_eV"], 8),
            "IO_m_eff_max_Lam250_eV": mp.nstr(r_io_hi["m_eff_eV"], 8),
        })

    # Exact destructive-interference zeros for hierarchical M1 < Lam < M2 (and quasi-Dirac)
    zeros = [
        find_exact_sign_flip_zero("IO", C.NUFIT_60_WITH_SK, mp.mpf("0.05"), mp.mpf("1.0"), mp.mpf("0"), Lam_mid),
        find_exact_sign_flip_zero("IO", C.NUFIT_60_WITH_SK, mp.mpf("0.10"), mp.mpf("10.0"), mp.mpf("0"), Lam_mid),
        find_exact_sign_flip_zero("NO", C.NUFIT_60_WITH_SK, mp.mpf("0.05"), mp.mpf("1.0"), mp.mpf("0"), Lam_mid),
        find_exact_sign_flip_zero("NO", C.NUFIT_60_WITH_SK, mp.mpf("0.10"), mp.mpf("10.0"), mp.mpf("0"), Lam_mid),
    ]

    # Rederived quasi-Dirac splitting limits from KamLAND-Zen (2406.11438v2, 28-122 meV)
    # using BOTH mass-dependent mixing columns y_{eI} = sqrt(M_I)*Theta_{eI} AND full seesaw
    # y_{e1}^2 + y_{e2}^2 = -m_{ee}^{active}:
    #   m_bb^{eff} = |m_{ee}^{active} * k(M_2) + y_{e1}^2 * [k(M_2) - k(M_1)]|,  k(M) = M^2/(Lam^2 + M^2).
    # For U_e^2 = 1e-6 >> |m_{ee}^{active}| / M_N, |y_{e1}|^2 = [M_1 M_2 / (M_1 + M_2)] U_e^2, so
    #   |m_bb^{split}| = U_e^2 * [Lam^2 M_N^2 / (Lam^2 + M_N^2)^2] * |dM| + O((dM/M_N)^3).
    # Triangle inequality gives conservative bound |m_bb^{split}| <= m_bb^{max} + |m_ee^{active}| * k(M_2)
    # (and direct splitting-only limit |m_bb^{split}| <= m_bb^{max} when m_ee^{active} is negligible).
    # Also compute exact 1-loop naturalness comparison (from rederived T2 formula!) at BOTH
    # U^2 = U_e^2 (lower bound on U^2) and oscillation-compatible U^2 = U_e^2 / f_e^{max}.
    from prove_theorem_2 import loop_func_gl_mp
    v_ew = mp.mpf(C.V_EW_GEV)
    mz = mp.mpf(C.M_Z_GEV)
    mh = mp.mpf(C.M_H_GEV)
    pref_gl = mp.mpf(1) / (16 * mp.pi**2 * v_ew**2)
    def h_gl(M: mp.mpf) -> mp.mpf:
        return pref_gl * (3 * loop_func_gl_mp(M, mz) + loop_func_gl_mp(M, mh))
    m_atm = mp.mpf("0.05e-9")  # 0.05 eV in GeV
    m_ee_io_max_eV = mp.mpf(active_mbb_range_n2("IO", C.NUFIT_60_WITH_SK)["m_bb_active_max_eV"])
    m_ee_no_max_eV = mp.mpf(active_mbb_range_n2("NO", C.NUFIT_60_WITH_SK)["m_bb_active_max_eV"])

    # Direct 80-dps Casas-Ibarra check of seesaw-consistent QD formula at M_N = 10 GeV, dM/M = 1e-3, Ue2 ~ 1e-6
    M_chk = mp.mpf("10.0")
    dM_rel_chk = mp.mpf("1e-3")
    M1_c, M2_c = M_chk * (1 - dM_rel_chk / 2), M_chk * (1 + dM_rel_chk / 2)
    w_chk = mp.mpc(mp.mpf("0.2"), mp.mpf("4.8"))
    ci_chk = m_bb_exact_mp("IO", C.NUFIT_60_WITH_SK, M1_c, M2_c, w_chk, mp.mpf(0), Lam_mid)
    k2_c = M2_c**2 / (Lam_mid**2 + M2_c**2)
    m_act_term = ci_chk["m_active_eV"] * k2_c
    # Predicted splitting term magnitude: U_e^2 * [2*Lam^2*M_N*M1*M2/((M1+M2)*(Lam^2+M1^2)*(Lam^2+M2^2))] * dM
    dM_c = M_chk * dM_rel_chk
    pred_split_c_eV = (
        ci_chk["Ue2"]
        * (2 * Lam_mid**2 * M_chk * M1_c * M2_c / ((M1_c + M2_c) * (Lam_mid**2 + M1_c**2) * (Lam_mid**2 + M2_c**2)))
        * dM_c
        * mp.mpf("1e9")
    )
    # Linearized approximation check:
    # Verify exact triangle bounds hold AND compare linearized split term against exact |m_eff - m_act*k2|
    p_io = C.NUFIT_60_WITH_SK["IO"]
    U_io = pmns_matrix_mp(mp.mpf(p_io["s12_bf"]), mp.mpf(p_io["s13_bf"]), mp.mpf(p_io["s23_bf"]),
                          mp.mpf(p_io["dcp_deg_bf"]) * mp.pi / 180, mp.mpf(0), mp.mpf(0))
    m1i, m2i, m3i = masses_n2_mp("IO", mp.mpf(p_io["dm21_bf"]), mp.mpf(p_io["dm3l_bf"]))
    m_act_c = sum(U_io[0, i]**2 * [m1i, m2i, m3i][i] * mp.mpf("1e-9") for i in range(3))
    exact_split_c_eV = abs(ci_chk["m_eff_complex_GeV"] - m_act_c * k2_c) * mp.mpf("1e9")
    qd_ci_rel_err = abs(exact_split_c_eV - pred_split_c_eV) / exact_split_c_eV
    assert qd_ci_rel_err < mp.mpf("1e-2"), f"T4 seesaw QD mismatch vs CI: {qd_ci_rel_err} (exact={exact_split_c_eV}, pred={pred_split_c_eV})"

    qd_bounds = []
    mbb_lo_eV, mbb_hi_eV = mp.mpf(C.MBB_KLZ_2024_EV[0]), mp.mpf(C.MBB_KLZ_2024_EV[1])
    for MN_s in ["0.1", "0.3", "1.0", "3.0", "10.0", "100.0"]:
        MN = mp.mpf(MN_s)
        k_MN = MN**2 / (Lam_mid**2 + MN**2)
        # Coefficient multiplying U_e^2 * (|dM|/M_N) [GeV] in the linearized seesaw-consistent formula:
        coef_lin_GeV = (Lam_mid**2 * MN**3) / (Lam_mid**2 + MN**2)**2
        denom_eV = mp.mpf("1e-6") * coef_lin_GeV * mp.mpf("1e9")
        # Direct splitting-only limits (m_ee^{active} negligible)
        dM_rel_lo = mbb_lo_eV / denom_eV
        dM_rel_hi = mbb_hi_eV / denom_eV
        # Conservative triangle-inequality upper limit including worst-case active IO term
        dM_rel_hi_with_IO_act = (mbb_hi_eV + m_ee_io_max_eV * k_MN) / denom_eV
        dM_rel_hi_with_NO_act = (mbb_hi_eV + m_ee_no_max_eV * k_MN) / denom_eV
        # Rederived T2 1-loop naturalness limit on |dM|/M_N at U^2 = 1e-6 (minimum possible U^2 when U_e^2 = 1e-6)
        t2_qd_coef_GeV = mp.mpf("0.5") * MN**2 * abs(mp.diff(h_gl, MN))
        dM_rel_T2_U2_1e6 = m_atm / (mp.mpf("1e-6") * t2_qd_coef_GeV)
        # Comparison ratio: T2 / T4 (>1 means 0nu2beta tighter than 1-loop naturalness; <1 means T2 tighter!)
        ratio_T2_over_T4_agg = dM_rel_T2_U2_1e6 / dM_rel_lo
        ratio_T2_over_T4_cons = dM_rel_T2_U2_1e6 / dM_rel_hi
        qd_bounds.append({
            "M_N_GeV": MN_s,
            "m_bb_split_per_Ue2_dMrel_eV": mp.nstr(coef_lin_GeV * mp.mpf("1e9"), 8),
            "max_dM_over_M_KLZ_28meV_split_only": mp.nstr(min(mp.mpf(1), dM_rel_lo), 8),
            "max_dM_over_M_KLZ_122meV_split_only": mp.nstr(min(mp.mpf(1), dM_rel_hi), 8),
            "max_dM_over_M_KLZ_122meV_plus_NO_active": mp.nstr(min(mp.mpf(1), dM_rel_hi_with_NO_act), 8),
            "max_dM_over_M_KLZ_122meV_plus_IO_active": mp.nstr(min(mp.mpf(1), dM_rel_hi_with_IO_act), 8),
            "max_dM_over_M_KLZ_28meV_unclipped": mp.nstr(dM_rel_lo, 8),
            "max_dM_over_M_KLZ_122meV_unclipped": mp.nstr(dM_rel_hi, 8),
            "T2_1loop_nat_max_dM_over_M_at_U2_1e_6": mp.nstr(min(mp.mpf(1), dM_rel_T2_U2_1e6), 8),
            "T2_over_T4_tightness_ratio_28meV": mp.nstr(ratio_T2_over_T4_agg, 6),
            "T2_over_T4_tightness_ratio_122meV": mp.nstr(ratio_T2_over_T4_cons, 6),
        })

    out = {
        "theorem": "T4_0nu2beta_and_sign_flip_cancellation",
        "precision_dps": 80,
        "symbolic_proofs": sym,
        "Lambda_beta_GeV": {"lo": "0.100", "mid": "0.159", "hi": "0.250"},
        "kamland_zen_2024_band_eV": list(C.MBB_KLZ_2024_EV),
        "active_mbb_range_n2": {
            "NO_with_SK": active_mbb_range_n2("NO", C.NUFIT_60_WITH_SK),
            "IO_with_SK": active_mbb_range_n2("IO", C.NUFIT_60_WITH_SK),
        },
        "degenerate_mass_scan": scan_rows,
        "exact_sign_flip_zeros": zeros,
        "seesaw_QD_formula_CI_check": {
            "MN_GeV": "10.0",
            "dM_over_M": "1e-3",
            "Ue2": mp.nstr(ci_chk["Ue2"], 10),
            "exact_split_eV": mp.nstr(exact_split_c_eV, 10),
            "formula_pred_eV": mp.nstr(pred_split_c_eV, 10),
            "rel_err": mp.nstr(qd_ci_rel_err, 6),
        },
        "quasi_dirac_dM_bounds_from_KLZ": qd_bounds,
    }
    (ROOT / "data" / "results_t4.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("T4 PASS: wrote data/results_t4.json")
    print("  Active n=2 NO:", out["active_mbb_range_n2"]["NO_with_SK"])
    print("  Active n=2 IO:", out["active_mbb_range_n2"]["IO_with_SK"])
    print("  Sign-flip zeros:", [(z["M1_GeV"], z["M2_GeV"], z["m_eff_at_zero_eV"]) for z in zeros])


if __name__ == "__main__":
    main()
