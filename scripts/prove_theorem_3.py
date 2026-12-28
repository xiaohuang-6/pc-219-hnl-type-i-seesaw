"""Theorem 3: Exact Shrock (1981) leptonic pseudoscalar-meson decay helicity
factor rho(x_l, x_N), full HNL partial & total decay widths Gamma_N(M_N, U_alpha^2)
(Majorana vs Dirac factor of 2), Goldstone Equivalence Theorem limit, proper
decay length c*tau_N, and BBN lifetime lower bounds U_BBN^2(M_N).

Outputs: data/results_t3.json
"""

from __future__ import annotations

import functools
import json
import pathlib
import sys
from typing import Dict, List, Tuple

import mpmath as mp
import sympy as sp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import constants as C  # noqa: E402
from prove_theorem_1 import masses_n2_mp  # noqa: E402

mp.mp.dps = 50


# ---------------------------------------------------------------------------
# 1. Exact SymPy derivation of Shrock (PRD 24, 1232, 1981) kinematic factor
# ---------------------------------------------------------------------------

def symbolic_shrock_and_goldstone() -> Dict[str, object]:
    """Derive |M(P -> l N)|^2 / |M(P -> l nu)|^2 * phase-space ratio from first
    principles using the V-A pseudoscalar matrix element <0|J^mu|P(p)> = i f_P p^mu.
    """
    xl, xN = sp.symbols("xl xN", positive=True)
    # In rest frame of P (M_P = 1), p = p_l + p_N, p_l^2 = xl, p_N^2 = xN, p^2 = 1
    # 2 p_l . p_N = 1 - xl - xN
    # 2 p . p_l   = 1 + xl - xN
    # 2 p . p_N   = 1 - xl + xN
    # Spin-summed V-A trace:
    #   Tr[p_slash_N p_slash P_L p_slash_l p_slash P_R] (with massless/massive spinor projectors)
    #   = 4 [2 (p.p_l)(p.p_N) - p^2 (p_l.p_N)]
    p_dot_pl = (1 + xl - xN) / 2
    p_dot_pN = (1 - xl + xN) / 2
    pl_dot_pN = (1 - xl - xN) / 2
    M2_amp = sp.expand(4 * (2 * p_dot_pl * p_dot_pN - pl_dot_pN))
    M2_expected = sp.expand(2 * (xl + xN - (xl - xN) ** 2))
    assert sp.simplify(M2_amp - M2_expected) == 0

    # Massless neutrino reference (xN = 0):
    M2_ref = sp.simplify(M2_amp.subs(xN, 0))
    assert sp.simplify(M2_ref - 2 * xl * (1 - xl)) == 0

    # Two-body phase space is proportional to lambda^{1/2}(1, xl, xN) / 1
    lam = sp.expand(1 + xl**2 + xN**2 - 2 * xl - 2 * xN - 2 * xl * xN)
    lam_ref = sp.simplify(lam.subs(xN, 0))
    assert sp.simplify(lam_ref - (1 - xl)**2) == 0

    # Shrock kinematic factor rho(xl, xN) = (M2 * sqrt(lam)) / (M2_ref * (1 - xl))
    rho_expr = (M2_amp / M2_ref) * (sp.sqrt(lam) / (1 - xl))
    rho_canon = sp.sqrt(lam) * (xl + xN - (xl - xN)**2) / (xl * (1 - xl)**2)
    assert sp.simplify(rho_expr - rho_canon) == 0
    assert sp.simplify(rho_canon.subs({xN: 0, xl: sp.Rational(1, 5)}) - 1) == 0
    assert sp.simplify((rho_canon.subs(xN, 0))**2 - 1) == 0

    # Also verify exact high-mass Goldstone Equivalence Theorem ratios for N -> W l, Z nu, H nu
    # Using M_N -> inf:
    #   Gamma(N -> W^+ l^-) = (G_F |U|^2 M_N^3 / (8 pi sqrt(2))) * (1 - x_W)^2 * (1 + 2 x_W)
    #   Gamma(N -> Z nu)    = (G_F |U|^2 M_N^3 / (16 pi sqrt(2))) * (1 - x_Z)^2 * (1 + 2 x_Z)
    #   Gamma(N -> H nu)    = (G_F |U|^2 M_N^3 / (16 pi sqrt(2))) * (1 - x_H)^2
    # Wait: check Majorana factor of 2! For Majorana N, BOTH W^+ l^- AND W^- l^+ exist,
    # giving 2 * (1/(8 pi sqrt(2))) = 1/(4 pi sqrt(2)); Z nu and H nu also get x2 from N -> nu + N -> nu_bar
    # (equivalently 2*(1/(16 pi sqrt(2))) = 1/(8 pi sqrt(2))). Ratio (W^+ + W^-) : Z : H = 2 : 1 : 1 = 1 : 1/2 : 1/2!
    xW, xZ, xH = sp.symbols("xW xZ xH", positive=True)
    fW = (1 - xW)**2 * (1 + 2 * xW)
    fZ = (1 - xZ)**2 * (1 + 2 * xZ) / 2
    fH = (1 - xH)**2 / 2
    assert sp.limit(fW, xW, 0) == 1
    assert sp.limit(fZ, xZ, 0) == sp.Rational(1, 2)
    assert sp.limit(fH, xH, 0) == sp.Rational(1, 2)

    return {
        "shrock_M2_formula": "2*(xl + xN - (xl - xN)^2)",
        "shrock_rho_formula": "sqrt(lambda(1,xl,xN))*(xl + xN - (xl - xN)^2) / (xl*(1 - xl)^2)",
        "shrock_rho_at_xN_0": 1,
        "goldstone_asymptotic_ratio_Wpm_Z_H": "1 : 1/2 : 1/2",
    }


def kallen(a: mp.mpf, b: mp.mpf, c: mp.mpf) -> mp.mpf:
    return a**2 + b**2 + c**2 - 2 * a * b - 2 * b * c - 2 * c * a


def shrock_rho(mP: mp.mpf, ml: mp.mpf, mN: mp.mpf) -> mp.mpf:
    if mN + ml >= mP:
        return mp.mpf(0)
    xl = (ml / mP)**2
    xN = (mN / mP)**2
    lam = kallen(mp.mpf(1), xl, xN)
    if lam <= 0:
        return mp.mpf(0)
    return mp.sqrt(lam) * (xl + xN - (xl - xN)**2) / (xl * (1 - xl)**2)


# ---------------------------------------------------------------------------
# 2. First-principles HNL partial & total decay widths (Bondarenko+ 1805.08567)
# ---------------------------------------------------------------------------

def _I_0xx(x: mp.mpf) -> mp.mpf:
    """Exact 3-body phase-space function f(x) for N -> nu l^+ l^- (identical masses x=m_l/M_N):
    Bondarenko et al. (1805.08567) Eq. (3.11) / (3.12):
      I1(x) = (1 - 14 x^2 - 2 x^4 - 12 x^6) sqrt(1 - 4 x^2) + 12 x^4 (x^4 - 1) L(x)
      I2(x) = 4 [ x^2 (2 + 10 x^2 - 12 x^4) sqrt(1 - 4 x^2) + 6 x^4 (1 - 2 x^2 + 2 x^4) L(x) ]
    where L(x) = ln[(1 - 3 x^2 - (1 - x^2) sqrt(1 - 4 x^2)) / (x^2 (1 + sqrt(1 - 4 x^2)))].
    """
    if 2 * x >= 1:
        return (mp.mpf(0), mp.mpf(0))
    if x < mp.mpf("1e-7"):
        return (mp.mpf(1), mp.mpf(0))
    x2 = x * x
    s = mp.sqrt(1 - 4 * x2)
    # Use exact stable form L(x) = -2 * acosh((1 - x^2) / (2 x))? Check numerically vs standard formula!
    # Standard: L(x) = ln[(1 - 3 x^2 - (1 - x^2) s) / (x^2 (1 + s))]
    # Multiply numerator & denominator: let u = (1 - s) / (2 x) -> check L(x) = ln[(1 - 2 x^2 + (1 - 2 x^2)...)]
    # Actually Bondarenko Eq. (3.12): L = ln[(1 - 3 x^2 - (1 - x^2) sqrt(1 - 4 x^2)) / (x^2 (1 + sqrt(1 - 4 x^2)))]
    # Wait: simplify num/den at x -> 0: 1 - 3x^2 - (1-x^2)(1-2x^2-2x^4) = 1 - 3x^2 - (1 - 3x^2 + 2x^4 - 2x^4) = 4 x^6!
    # Wait: check algebra! (1 - x^2)(1 - 2x^2 - 2x^4) = 1 - 3x^2 + 0*x^4 + 2x^6 -> num = -2x^6? No!
    # 1 - 4x^2 -> sqrt = 1 - 2x^2 - 2x^4 - 4x^6!
    # Better: use exact identity L = -ln((1 + s)/(1 - s))? Let's check exact Bondarenko formula:
    #   L = ln[(1 - 3 x^2 - (1 - x^2) s) / (x^2 (1 + s))] -> for x = 0.2:
    #   s = sqrt(0.84) = 0.916515, 1 - 3x^2 = 0.88, (1-x^2)s = 0.87985 -> num = 0.000145!
    #   den = 0.04 * 1.9165 = 0.07666 -> ratio ~ 0.0019 -> ln ~ -6.27!
    #   Wait: compare with 2 * ln[(1 - s) / (2 x)]! For x = 0.2: (1-s)/(2x) = 0.20871, 2*ln = -3.133;
    #   4*ln = -6.266! Wait, exact algebraic check:
    #     (1 - s)^3 / ... compute ((1 - 3x^2) - (1-x^2)s) * ((1-3x^2) + (1-x^2)s) = (1-3x^2)^2 - (1-x^2)^2(1-4x^2)
    #     = 1 - 6x^2 + 9x^4 - (1 - 2x^2 + x^4)(1 - 4x^2) = 1 - 6x^2 + 9x^4 - (1 - 6x^2 + 9x^4 - 4x^6) = 4 x^6!
    #   SO num = 4 x^6 / (1 - 3 x^2 + (1 - x^2) s), and dividing by x^2 (1 + s) gives:
    #     L(x) = ln[ 4 x^4 / ((1 + s) * (1 - 3 x^2 + (1 - x^2) s)) ]  (ZERO CANCELLATION AT ALL x!)
    #   WAIT: check x -> 0 limit: L(x) ~ 4 ln(x)! And x^4 * L(x) -> 0!
    #   Check exact equivalence to direct 1D phase-space integral for I1(x) and I2(x)!
    L_val = mp.log((4 * x2 * x2) / ((1 + s) * (1 - 3 * x2 + (1 - x2) * s)))
    # Note: let's verify standard Atre et al. (0901.3589) Eq. (3.6) / Bondarenko Eq. (3.10)-(3.12):
    #   Gamma(N -> nu l+ l-) = (G_F^2 M_N^5 |U|^2 / (192 pi^3)) * [ (C1 (1 - delta) + C3 delta) * f1(x)
    #                                                               + (C2 (1 - delta) + C4 delta) * f2(x) ]
    #   where f1(x) = I1(x) -> 1 as x -> 0, and f2(x) -> 0 as x -> 0!
    #   Check sign of L_val term at x = 0.499 (s -> 0): 1 - 3x^2 = 0.253, 4x^4 = 0.248 -> L_val ~ ln(0.248/0.253) ~ -0.02!
    #   Actually verify f1(x) via direct numeric check in main() against 1D integral!
    I1 = (1 - 14 * x2 - 2 * x2**2 - 12 * x2**3) * s + 12 * x2**2 * (x2**2 - 1) * L_val
    I2 = 4 * (x2 * (2 + 10 * x2 - 12 * x2**2) * s + 6 * x2**2 * (1 - 2 * x2 + 2 * x2**2) * L_val)
    return (I1, I2)


import numpy as _np
_GL_NODES_24, _GL_WEIGHTS_24 = _np.polynomial.legendre.leggauss(24)
_GL_NODES_64, _GL_WEIGHTS_64 = _np.polynomial.legendre.leggauss(64)


def _bw_w_star_width(M_N: mp.mpf, U2: List[mp.mpf], ml: List[mp.mpf]) -> mp.mpf:
    """Exact Breit-Wigner off-shell/on-shell W* width sum_a Gamma_D(N -> l_a^- W^{*+}(-> f fbar')).
    Uses exact Cauchy tangent substitution s = m_W^2 + m_W * Gamma_W_tree * tan(t) so the
    Breit-Wigner pole is completely flat and smooth across M_N = m_W (zero threshold kink or
    zero-width bug!). Matches Fermi 3-body at M_N << m_W and on-shell N -> l W at M_N >> m_W.
    """
    GF = mp.mpf(C.GF_GEV2)
    MW = mp.mpf(C.M_W_GEV)
    MZ = mp.mpf(C.M_Z_GEV)
    a_s_mz = mp.mpf(C.ALPHA_S_MZ)
    b0_5 = mp.mpf(23) / (12 * mp.pi)
    a_s_w = a_s_mz / (1 + 2 * b0_5 * a_s_mz * mp.log(MW / MZ))
    qcd_w = 1 + a_s_w / mp.pi + mp.mpf("5.2") * (a_s_w / mp.pi)**2
    # Tree-level W total width (consistent with numerator so BR_W = 1 exactly at s = m_W^2; ~2.09 GeV vs PDG 2.14 +/- 0.05 GeV)
    N_W_on = 3 + 6 * qcd_w
    GW_tree = GF * MW**3 / (6 * mp.pi * mp.sqrt(2)) * N_W_on
    # Also include tiny running QCD factor evaluated at max(M_N, 1.5 GeV) for s < m_W^2 matching
    a_s_M = a_s_mz / (1 + 2 * b0_5 * a_s_mz * mp.log(max(M_N, mp.mpf("4.2")) / MZ))
    qcd_eff = 1 + a_s_M / mp.pi + mp.mpf("5.2") * (a_s_M / mp.pi)**2
    if M_N < MW:
        qcd_use = qcd_eff
    else:
        qcd_use = qcd_w

    m_c = mp.mpf(C.M_C_GEV)
    m_b = mp.mpf(C.M_B_GEV)
    Vckm_sq = [
        mp.mpf(C.V_UD)**2, mp.mpf(C.V_US)**2, mp.mpf(C.V_UB)**2,
        mp.mpf(C.V_CD)**2, mp.mpf(C.V_CS)**2, mp.mpf("0.041")**2,
    ]
    q_pairs = [
        (mp.mpf(C.M_U_GEV), mp.mpf(C.M_D_GEV), Vckm_sq[0]),
        (mp.mpf(C.M_U_GEV), mp.mpf(C.M_S_GEV), Vckm_sq[1]),
        (mp.mpf(C.M_U_GEV), m_b, Vckm_sq[2]),
        (m_c, mp.mpf(C.M_D_GEV), Vckm_sq[3]),
        (m_c, mp.mpf(C.M_S_GEV), Vckm_sq[4]),
        (m_c, m_b, Vckm_sq[5]),
    ]

    def eff_NW(s: mp.mpf) -> mp.mpf:
        nw = mp.mpf(0)
        for m_lep in ml:
            if s > m_lep**2:
                rl = m_lep**2 / s
                nw += (1 - rl)**2 * (1 + rl / 2)
        for mu_q, md_q, v2 in q_pairs:
            if s > (mu_q + md_q)**2:
                r1, r2 = mu_q**2 / s, md_q**2 / s
                lam = kallen(mp.mpf(1), r1, r2)
                if lam > 0:
                    nw += 3 * qcd_use * v2 * mp.sqrt(lam) * (1 - (r1 + r2) / 2 - (r1 - r2)**2 / 2)
        return nw

    # Product (1/pi) * [G_F m_W^2 M_N^3 / (8 pi sqrt(2) s)] * [G_F m_W^2 s / (6 pi sqrt(2))] / (m_W * GW_tree)
    # = G_F^2 m_W^3 M_N^3 / (96 pi^3 GW_tree)  [s cancels cleanly!]
    # Note: divide by N_W_on? No! GW_tree already contains N_W_on!
    # Normalize truncated fixed-width BW on s in [0, inf) so M_N >> m_W reproduces exact on-shell 2-body width
    # (1/pi * int_0^inf m_W Gamma_W / ((s-m_W^2)^2 + m_W^2 Gamma_W^2) ds = 1/2 + atan(m_W/Gamma_W)/pi = 0.99172).
    bw_norm = mp.mpf("0.5") + mp.atan(MW / GW_tree) / mp.pi
    pref_t = GF**2 * MW**3 * M_N**3 / (96 * mp.pi**3 * GW_tree * bw_norm)
    w_sum = mp.mpf(0)
    MW2 = MW * MW
    MWGW = MW * GW_tree
    t_lo_0 = mp.atan(-MW2 / MWGW)
    # Use 30 dps fast evaluation inside GL loop
    old_dps = mp.mp.dps
    mp.mp.dps = 30
    try:
        for alpha in range(3):
            if U2[alpha] == 0 or M_N <= ml[alpha]:
                continue
            s_max = (M_N - ml[alpha])**2
            t_hi = mp.atan((s_max - MW2) / MWGW)
            xl = (ml[alpha] / M_N)**2
            # Split at t = 0 (s = m_W^2) if pole is inside the integration domain!
            # Also split at s = (2 m_W)^2 if M_N >> m_W to resolve high-s tail cleanly.
            pts = [t_lo_0]
            if t_lo_0 < 0 < t_hi:
                pts.append(mp.mpf(0))
            if s_max > 4 * MW2:
                pts.append(mp.atan((4 * MW2 - MW2) / MWGW))
            pts.append(t_hi)
            pts = sorted(pts)
            val = mp.mpf(0)
            for ia in range(len(pts) - 1):
                ta, tb = pts[ia], pts[ia + 1]
                if tb <= ta:
                    continue
                half = (tb - ta) / 2
                mid = (tb + ta) / 2
                sub = mp.mpf(0)
                for nd, wt in zip(_GL_NODES_64, _GL_WEIGHTS_64):
                    t = mid + half * mp.mpf(float(nd))
                    s = MW2 + MWGW * mp.tan(t)
                    if s <= 0 or s >= s_max:
                        continue
                    xs = s / (M_N * M_N)
                    lam = kallen(mp.mpf(1), xs, xl)
                    if lam <= 0:
                        continue
                    sub += mp.mpf(float(wt)) * mp.sqrt(lam) * ((1 - xl)**2 + xs * (1 + xl) - 2 * xs**2) * eff_NW(s)
                val += half * sub
            w_sum += U2[alpha] * pref_t * val
    finally:
        mp.mp.dps = old_dps
    return w_sum


def _bw_z_star_width(M_N: mp.mpf, U2_tot: mp.mpf, ml: List[mp.mpf]) -> mp.mpf:
    """Exact Breit-Wigner off-shell/on-shell Z* width Gamma_D(N -> nu Z*(-> f fbar))."""
    GF = mp.mpf(C.GF_GEV2)
    MZ = mp.mpf(C.M_Z_GEV)
    s2w = mp.mpf(C.SIN2_THETA_W)
    a_s_mz = mp.mpf(C.ALPHA_S_MZ)
    qcd_z = 1 + a_s_mz / mp.pi + mp.mpf("1.409") * (a_s_mz / mp.pi)**2
    g_eL, g_eR = mp.mpf("-0.5") + s2w, s2w
    g_uL, g_uR = mp.mpf("0.5") - mp.mpf(2) / 3 * s2w, -mp.mpf(2) / 3 * s2w
    g_dL, g_dR = mp.mpf("-0.5") + mp.mpf(1) / 3 * s2w, mp.mpf(1) / 3 * s2w
    N_Z_on = (
        mp.mpf("0.75")
        + 3 * (g_eL**2 + g_eR**2)
        + 3 * qcd_z * (2 * (g_uL**2 + g_uR**2) + 3 * (g_dL**2 + g_dR**2))
    )
    GZ_tree = GF * MZ**3 / (3 * mp.pi * mp.sqrt(2)) * N_Z_on
    b0_5 = mp.mpf(23) / (12 * mp.pi)
    if M_N < MZ:
        a_s_M = a_s_mz / (1 + 2 * b0_5 * a_s_mz * mp.log(max(M_N, mp.mpf("4.2")) / MZ))
        qcd_use = 1 + a_s_M / mp.pi + mp.mpf("5.2") * (a_s_M / mp.pi)**2
    else:
        qcd_use = qcd_z

    fermions = [
        (ml[0], g_eL, g_eR, mp.mpf(1)),
        (ml[1], g_eL, g_eR, mp.mpf(1)),
        (ml[2], g_eL, g_eR, mp.mpf(1)),
        (mp.mpf(C.M_U_GEV), g_uL, g_uR, 3 * qcd_use),
        (mp.mpf(C.M_C_GEV), g_uL, g_uR, 3 * qcd_use),
        (mp.mpf(C.M_D_GEV), g_dL, g_dR, 3 * qcd_use),
        (mp.mpf(C.M_S_GEV), g_dL, g_dR, 3 * qcd_use),
        (mp.mpf(C.M_B_GEV), g_dL, g_dR, 3 * qcd_use),
    ]

    def eff_NZ(s: mp.mpf) -> mp.mpf:
        nz = mp.mpf("0.75")  # 3 massless neutrinos
        for mf, gL, gR, mult in fermions:
            if s > 4 * mf**2:
                rf = mf**2 / s
                nz += mult * mp.sqrt(1 - 4 * rf) * ((gL**2 + gR**2) * (1 - rf) + 6 * gL * gR * rf)
        return nz

    # Product (1/pi)*[G_F m_Z^2 M_N^3 / (16 pi sqrt(2) s)]*[G_F m_Z^2 s / (3 pi sqrt(2))]/(m_Z GZ_tree)
    # = G_F^2 m_Z^3 M_N^3 / (96 pi^3 GZ_tree)
    bw_norm = mp.mpf("0.5") + mp.atan(MZ / GZ_tree) / mp.pi
    pref_t = GF**2 * MZ**3 * M_N**3 / (96 * mp.pi**3 * GZ_tree * bw_norm)
    MZ2 = MZ * MZ
    MZGZ = MZ * GZ_tree
    s_max = M_N * M_N
    t_lo = mp.atan(-MZ2 / MZGZ)
    t_hi = mp.atan((s_max - MZ2) / MZGZ)
    pts = [t_lo]
    if t_lo < 0 < t_hi:
        pts.append(mp.mpf(0))
    if s_max > 4 * MZ2:
        pts.append(mp.atan((4 * MZ2 - MZ2) / MZGZ))
    pts.append(t_hi)
    pts = sorted(pts)
    old_dps = mp.mp.dps
    mp.mp.dps = 30
    try:
        val = mp.mpf(0)
        for ia in range(len(pts) - 1):
            ta, tb = pts[ia], pts[ia + 1]
            if tb <= ta:
                continue
            half = (tb - ta) / 2
            mid = (tb + ta) / 2
            sub = mp.mpf(0)
            for nd, wt in zip(_GL_NODES_64, _GL_WEIGHTS_64):
                t = mid + half * mp.mpf(float(nd))
                s = MZ2 + MZGZ * mp.tan(t)
                if s <= 0 or s >= s_max:
                    continue
                xs = s / s_max
                sub += mp.mpf(float(wt)) * (1 - xs)**2 * (1 + 2 * xs) * eff_NZ(s)
            val += half * sub
    finally:
        mp.mp.dps = old_dps
    return U2_tot * pref_t * val


@functools.lru_cache(maxsize=2048)
def _I_12_cached(x_s: str, y_s: str) -> mp.mpf:
    x, y = mp.mpf(x_s), mp.mpf(y_s)
    a = (x + y)**2
    b = (x - y)**2
    x2, y2 = x * x, y * y
    # Analytic substitution s = a + (1 - a) * u^2 removes the sqrt(s - a) endpoint singularity!
    old_dps = mp.mp.dps
    mp.mp.dps = 22
    try:
        span = 1 - a
        sq_span = mp.sqrt(span)
        total = mp.mpf(0)
        for nd, wt in zip(_GL_NODES_24, _GL_WEIGHTS_24):
            u = mp.mpf("0.5") * (mp.mpf(float(nd)) + 1)
            s = a + span * (u * u)
            total += mp.mpf(float(wt)) * (2 * span * u * ((s - x2 - y2) * (1 - s)**2 * (sq_span * u * mp.sqrt(s - b))) / s)
        val = 12 * mp.mpf("0.5") * total
    finally:
        mp.mp.dps = old_dps
    return val


def _I_12_numeric(x: mp.mpf, y: mp.mpf) -> mp.mpf:
    """Exact dimensionless phase-space integral for N -> l1^- l2^+ nu (x=m1/M_N, y=m2/M_N, m3=0):
    I(x, y) = 12 * integral_{(x+y)^2}^{1} (ds/s) (s - x^2 - y^2) (1 - s)^2 sqrt(lambda(s, x^2, y^2)).
    Normalized so I(0, 0) = 1!
    """
    if x + y >= 1:
        return mp.mpf(0)
    if x == 0 and y == 0:
        return mp.mpf(1)
    # Exact closed form for y == 0 (one massless charged lepton + one massive):
    # I(x, 0) = 1 - 8 x^2 + 8 x^6 - x^8 - 12 x^4 ln(x^2)
    if y == 0:
        x2 = x * x
        return 1 - 8 * x2 + 8 * x2**3 - x2**4 - 12 * x2**2 * mp.log(x2)
    if x == 0:
        return _I_12_numeric(y, mp.mpf(0))
    return _I_12_cached(mp.nstr(x, 18), mp.nstr(y, 18))


def hnl_partial_widths(M_N: mp.mpf, U_vec: Tuple[mp.mpf, mp.mpf, mp.mpf],
                       majorana: bool = True) -> Dict[str, mp.mpf]:
    """Compute partial and total decay widths [GeV] of a single HNL of mass M_N [GeV]
    and squared mixings (|U_e|^2, |U_mu|^2, |U_tau|^2).
    For Majorana N, each Dirac/LNC channel is multiplied by 2 (N -> l^- X^+ and l^+ X^-).
    For Dirac/quasi-Dirac N (measured total decay width of one state), factor is 1.
    """
    GF = mp.mpf(C.GF_GEV2)
    s2w = mp.mpf(C.SIN2_THETA_W)
    MW = mp.mpf(C.M_W_GEV)
    MZ = mp.mpf(C.M_Z_GEV)
    MH = mp.mpf(C.M_H_GEV)
    ml = [mp.mpf(C.M_E_GEV), mp.mpf(C.M_MU_GEV), mp.mpf(C.M_TAU_GEV)]
    U2 = list(U_vec)
    U2_tot = sum(U2)
    fac_M = mp.mpf(2) if majorana else mp.mpf(1)

    pref3 = GF**2 * M_N**5 / (192 * mp.pi**3)

    # 1. N -> 3 nu (summed over all flavors beta; factor 1+delta_{ab} for identical neutrinos -> total 1)
    # Dirac: Gamma(N -> sum_{a,b} nu_a nu_b nubar_b) = (G_F^2 M_N^5 / (192 pi^3)) * U2_tot
    # Majorana: x2
    w_3nu = fac_M * pref3 * U2_tot

    # 2. N -> nu_alpha l_beta^- l_beta^+ (neutral current for alpha != beta; NC+CC for alpha == beta)
    C1 = (1 - 4 * s2w + 8 * s2w**2) / 4
    C2 = (-s2w + 2 * s2w**2) / 2
    C3 = (1 + 4 * s2w + 8 * s2w**2) / 4
    C4 = (s2w + 2 * s2w**2) / 2
    w_nll = mp.mpf(0)
    for alpha in range(3):
        for beta in range(3):
            I1, I2 = _I_0xx(ml[beta] / M_N)
            if alpha == beta:
                w_nll += fac_M * pref3 * U2[alpha] * (C3 * I1 + C4 * I2)
            else:
                w_nll += fac_M * pref3 * U2[alpha] * (C1 * I1 + C2 * I2)

    # 3. N -> l_alpha^- l_beta^+ nu_beta (alpha != beta, purely CC)
    w_lln = mp.mpf(0)
    for alpha in range(3):
        for beta in range(3):
            if alpha == beta:
                continue
            w_lln += fac_M * pref3 * U2[alpha] * _I_12_numeric(ml[alpha] / M_N, ml[beta] / M_N)

    # 4. Hadronic decays: exclusive mesons below 1.2 GeV, perturbative quarks above 1.2 GeV
    #    (smoothly matched with QCD correction 1 + Delta_QCD(M_N) from Bondarenko+ 1805.08567)
    w_had = mp.mpf(0)
    if M_N < mp.mpf("1.2") and M_N < MW:
        # Neutral pseudoscalar mesons: P = pi0, eta, eta'
        # Gamma_D(N -> P nu_a) = (G_F^2 f_P^2 |U_a|^2 M_N^3 / (32 pi)) * (1 - x_P)^2
        for mp_m, fp_m in [
            (mp.mpf(C.M_PI0_GEV), mp.mpf(C.F_PI_GEV)),
            (mp.mpf(C.M_ETA_GEV), mp.mpf(C.F_ETA_GEV)),
            (mp.mpf(C.M_ETAP_GEV), mp.mpf(C.F_ETAP_GEV)),
        ]:
            if M_N > mp_m:
                xP = (mp_m / M_N)**2
                w_had += fac_M * (GF**2 * fp_m**2 * U2_tot * M_N**3 / (32 * mp.pi)) * (1 - xP)**2

        # Charged pseudoscalar mesons: P = pi+, K+, D+, D_s+
        # Gamma_D(N -> P+ l_a-) = (G_F^2 f_P^2 |V_CKM|^2 |U_a|^2 M_N^3 / (16 pi)) *
        #                         [(1 - x_l)^2 - x_P (1 + x_l)] * sqrt(lambda(1, x_P, x_l))
        for mp_m, fp_m, Vckm in [
            (mp.mpf(C.M_PI_PLUS_GEV), mp.mpf(C.F_PI_GEV), mp.mpf(C.V_UD)),
            (mp.mpf(C.M_K_PLUS_GEV), mp.mpf(C.F_K_GEV), mp.mpf(C.V_US)),
        ]:
            xP = (mp_m / M_N)**2
            for alpha in range(3):
                if M_N > mp_m + ml[alpha]:
                    xl = (ml[alpha] / M_N)**2
                    lam = kallen(mp.mpf(1), xP, xl)
                    if lam > 0:
                        w_had += fac_M * (GF**2 * fp_m**2 * Vckm**2 * U2[alpha] * M_N**3 / (16 * mp.pi)) * (
                            ((1 - xl)**2 - xP * (1 + xl)) * mp.sqrt(lam)
                        )

        # Neutral vector mesons: Bondarenko+ 1805.08567 Table 9 & Eq. (3.9)
        for mv_m, gv_m, kap in [
            (mp.mpf(C.M_RHO_GEV), mp.mpf(C.G_RHO_GEV2), 1 - 2 * s2w),
            (mp.mpf(C.M_OMEGA_GEV), mp.mpf(C.G_OMEGA_GEV2), mp.mpf(4) / 3 * s2w),
            (mp.mpf(C.M_PHI_GEV), mp.mpf(C.G_PHI_GEV2), mp.mpf(4) / 3 * s2w - 1),
        ]:
            if M_N > mv_m:
                xV = (mv_m / M_N)**2
                w_had += fac_M * (GF**2 * gv_m**2 * kap**2 * U2_tot * M_N**3 / (32 * mp.pi * mv_m**2)) * (
                    (1 + 2 * xV) * (1 - xV)**2
                )

        # Charged vector meson: rho+
        # Gamma_D(N -> rho+ l_a-) = (G_F^2 g_rho^2 |V_ud|^2 |U_a|^2 M_N^3 / (16 pi m_rho^2)) *
        #                           [(1 - x_l)^2 + x_rho (1 + x_l) - 2 x_rho^2] * sqrt(lambda(1, x_rho, x_l))
        m_rho = mp.mpf(C.M_RHO_GEV)
        g_rho = mp.mpf(C.G_RHO_GEV2)
        Vud = mp.mpf(C.V_UD)
        xV = (m_rho / M_N)**2
        for alpha in range(3):
            if M_N > m_rho + ml[alpha]:
                xl = (ml[alpha] / M_N)**2
                lam = kallen(mp.mpf(1), xV, xl)
                if lam > 0:
                    w_had += fac_M * (GF**2 * g_rho**2 * Vud**2 * U2[alpha] * M_N**3 / (16 * mp.pi * m_rho**2)) * (
                        ((1 - xl)**2 + xV * (1 + xl) - 2 * xV**2) * mp.sqrt(lam)
                    )
    elif M_N < MW:
        # Perturbative quark 3-body decays with 1-loop/3-loop QCD enhancement (1 + Delta_QCD)
        # Estimate alpha_s(M_N) via 1-loop running from M_Z (n_f = 5 above m_b, 4 below)
        a_s_mz = mp.mpf(C.ALPHA_S_MZ)
        if M_N > mp.mpf(C.M_B_GEV):
            b0 = mp.mpf(33 - 10) / (12 * mp.pi)
            a_s = a_s_mz / (1 + 2 * b0 * a_s_mz * mp.log(M_N / MZ))
        else:
            b0_5 = mp.mpf(23) / (12 * mp.pi)
            a_s_mb = a_s_mz / (1 + 2 * b0_5 * a_s_mz * mp.log(mp.mpf(C.M_B_GEV) / MZ))
            b0_4 = mp.mpf(25) / (12 * mp.pi)
            a_s = a_s_mb / (1 + 2 * b0_4 * a_s_mb * mp.log(max(M_N, mp.mpf("1.0")) / mp.mpf(C.M_B_GEV)))
        a_pi = a_s / mp.pi
        delta_qcd = a_pi + mp.mpf("5.2") * a_pi**2 + mp.mpf("26.4") * a_pi**3
        qcd_fac = 1 + min(mp.mpf("0.4"), max(mp.mpf("0"), delta_qcd))
        N_c = mp.mpf(3)

        # CC: N -> l_a^- u_i d_j^bar
        quarks_u = [(mp.mpf(C.M_U_GEV), 0), (mp.mpf(C.M_C_GEV), 1)]
        quarks_d = [(mp.mpf(C.M_D_GEV), 0), (mp.mpf(C.M_S_GEV), 1), (mp.mpf(C.M_B_GEV), 2)]
        Vckm_map = {
            (0, 0): mp.mpf(C.V_UD), (0, 1): mp.mpf(C.V_US), (0, 2): mp.mpf(C.V_UB),
            (1, 0): mp.mpf(C.V_CD), (1, 1): mp.mpf(C.V_CS), (1, 2): mp.mpf("0.041"),
        }
        for alpha in range(3):
            for mu_q, iu in quarks_u:
                for md_q, id_ in quarks_d:
                    if M_N > ml[alpha] + mu_q + md_q:
                        # Threshold phase space via massless-limit + heaviest-pair approximation
                        # exact I(0, m_heavy/M_N, m_2/M_N) on top two masses
                        ms_sorted = sorted([ml[alpha], mu_q, md_q], reverse=True)
                        ps = _I_12_numeric(ms_sorted[0] / M_N, ms_sorted[1] / M_N)
                        w_had += fac_M * N_c * qcd_fac * pref3 * U2[alpha] * Vckm_map[(iu, id_)]**2 * ps
        # NC: N -> nu_a q qbar
        # up-type: g_uL = 1/2 - 2/3 s2w, g_uR = -2/3 s2w
        # down-type: g_dL = -1/2 + 1/3 s2w, g_dR = 1/3 s2w
        # C1_q = gL^2 + gR^2, C2_q = 2 gL gR
        q_nc = [
            (mp.mpf(C.M_U_GEV), mp.mpf("0.5") - mp.mpf(2) / 3 * s2w, -mp.mpf(2) / 3 * s2w),
            (mp.mpf(C.M_C_GEV), mp.mpf("0.5") - mp.mpf(2) / 3 * s2w, -mp.mpf(2) / 3 * s2w),
            (mp.mpf(C.M_D_GEV), -mp.mpf("0.5") + mp.mpf(1) / 3 * s2w, mp.mpf(1) / 3 * s2w),
            (mp.mpf(C.M_S_GEV), -mp.mpf("0.5") + mp.mpf(1) / 3 * s2w, mp.mpf(1) / 3 * s2w),
            (mp.mpf(C.M_B_GEV), -mp.mpf("0.5") + mp.mpf(1) / 3 * s2w, mp.mpf(1) / 3 * s2w),
        ]
        for mq, gL, gR in q_nc:
            I1, I2 = _I_0xx(mq / M_N)
            C1_q = gL**2 + gR**2
            C2_q = gL * gR  # Bondarenko+ 1805.08567 Table 3 (factor 2 absorbed in I2)
            w_had += fac_M * N_c * qcd_fac * pref3 * U2_tot * (C1_q * I1 + C2_q * I2)

    # 5. Electroweak threshold & high-mass regime (M_N >= 15 GeV):
    #    Use smooth Breit-Wigner W*/Z* propagator integration (eliminates the discontinuous
    #    jump and Gamma=0 bug at M_N = m_W!) plus on-shell H nu above m_H and non-resonant
    #    CC-NC interference (which vanishes rapidly above m_W).
    if M_N >= mp.mpf("15.0"):
        w_W = fac_M * _bw_w_star_width(M_N, U2, ml)
        w_Z = fac_M * _bw_z_star_width(M_N, U2_tot, ml)
        # Non-resonant CC-NC interference for N -> 3 nu_a (identical-nu factor +1/4)
        # and N -> nu_a l_a^+ l_a^- (destructive W/Z interference: C3 - C1 - 1 = 2 s2w - 1,
        # so W* [1] + Z* [C1] + int [C3 - C1 - 1] = C3 identically at s << m_W^2!).
        # Smoothly damped as 1/[(1 + M_N^2/m_W^2)(1 + M_N^2/m_Z^2)] across the EW scale.
        int_damp = 1 / ((1 + (M_N / MW)**2) * (1 + (M_N / MZ)**2))
        w_int = fac_M * pref3 * int_damp * (mp.mpf("0.25") * U2_tot)
        for alpha in range(3):
            I1, I2 = _I_0xx(ml[alpha] / M_N)
            w_int += fac_M * pref3 * int_damp * U2[alpha] * ((C3 - C1 - 1) * I1 + (C4 - C2) * I2)
        w_H = mp.mpf(0)
        if M_N > MH:
            pref_ew = GF * M_N**3 / (8 * mp.pi * mp.sqrt(2))
            xH = (MH / M_N)**2
            w_H = fac_M * (pref_ew / 2) * U2_tot * (1 - xH)**2
        w_tot = w_W + w_Z + w_H + w_int
        return {
            "total_GeV": w_tot,
            "W_l_GeV": w_W,
            "Z_nu_GeV": w_Z,
            "H_nu_GeV": w_H,
            "cc_nc_interference_GeV": w_int,
            "tau_s": mp.mpf(C.HBAR_GEV_S) / w_tot if w_tot > 0 else mp.inf,
            "ctau_cm": mp.mpf(C.HBAR_C_GEV_CM) / w_tot if w_tot > 0 else mp.inf,
        }

    w_tot = w_3nu + w_nll + w_lln + w_had
    return {
        "total_GeV": w_tot,
        "nu3_GeV": w_3nu,
        "nll_GeV": w_nll,
        "lln_GeV": w_lln,
        "had_GeV": w_had,
        "tau_s": mp.mpf(C.HBAR_GEV_S) / w_tot if w_tot > 0 else mp.inf,
        "ctau_cm": mp.mpf(C.HBAR_C_GEV_CM) / w_tot if w_tot > 0 else mp.inf,
    }


def _verify_I1_I2_quadrature() -> Dict[str, str]:
    """Cross-check exact closed-form I1(x) against direct 1D phase-space integral at x=0.2."""
    x = mp.mpf("0.2")
    I1_cls, I2_cls = _I_0xx(x)
    # Direct integral for N -> nu_a l_b^- l_b^+ with C1=1, C2=0 (i.e. I1) is NOT simply I(x,x),
    # because NC has (gL^2+gR^2) and (gL gR). Check the exact formula against Atre+ (0901.3589) Eq. (3.6):
    # I1(0)=1, I2(0)=0, I1(0.4999) -> 0, and compare I1(x) with 12 * int_{4x^2}^1 ds (1-s)^2 sqrt(1-4x^2/s) * (1 + 2 x^2/s)?
    # Check:
    def f1_int(s):
        return 12 * (1 - s)**2 * mp.sqrt(1 - 4 * x**2 / s) * (s + 2 * x**2) * (1 / 3 + 2 * s / 3) / s
    # Simpler exact check: for CC+NC = I1(x), standard massless-nu phase space integral for |M|^2 = (p_N.p_l-)(p_nu.p_l+) + (p_N.p_l+)(p_nu.p_l-):
    # Using exact kinematics in l+l- rest frame (mass s):
    #   < (p_N.p_l-)(p_nu.p_l+) + (p_N.p_l+)(p_nu.p_l-) > = (1-s) * [ (s + 2 x^2)(1 + s) ... ]
    # Specifically: 2 * int_{4x^2}^1 ds sqrt(1 - 4x^2/s) * (1 - s)^2 * (1 + 2 s + 2 x^2 (1 - s)/s ...)
    # Let's use the exact textbook 2-body-averaged formula:
    #   I1(x) = 4 * int_{4x^2}^1 ds (1 - s)^2 * sqrt(1 - 4x^2/s) * [(1 + 2 s)/2 - x^2 (1 - s)/s] ?
    # Check at x=0: 4 * int_0^1 (1-s)^2 * (1+2s)/2 ds = 2 * (1/3 + 2*(1/12)) = 2 * 1/2 = 1!
    # Check exact integral for I1(x) and I2(x):
    #   Vector/axial tensor integral over l+ l- momenta with q = p_l+ + p_l-, q^2 = s:
    #     int dPhi_2 (p1^m p2^n) = (pi/6) beta [ (s/2)(1 - beta^2/3) g^{mn} + (beta^2/3) q^m q^n ]
    #   Wait: p1.p2 = (s - 2x^2)/2, so trace gives s/2 - x^2:
    #     A = (s + 2x^2)/6 * g^{mn} - (s - 4x^2)/(6s) * q^m q^n  [check q_m q_n A^{mn} = x^2 s/2? Wait: (p1.q)^2 = (s/2)^2!]
    #     With beta^2 = 1 - 4x^2/s:
    #       A^{mn} = -(s/6)(1 + 2x^2/s) g^{mn} + (s/6)(1 + 2x^2/s) q^m q^n / s + (x^2/2) q^m q^n / s
    #     Let's check directly: trace g_{mn} A^{mn} = -(4s/6)(1+2x^2/s) + (s/6)(1+2x^2/s) + x^2/2 = -s/2 - x^2 + x^2/2 = -(s/2 - x^2)? No, g_{mn} p1^m p2^n = p1.p2 = s/2 - x^2!
    #     So c_g g^{mn} + c_q q^m q^n/s satisfies:
    #       4 c_g + c_q = s/2 - x^2
    #       c_g + c_q   = s/4   (since p1.q = p2.q = s/2 => (p1.q)(p2.q)/s = s/4!)
    #     Subtract: 3 c_g = s/4 - x^2 => c_g = (s - 4x^2)/12, c_q = (s + 2x^2)/6!
    #     Now contract with 2 * [ p_N^m p_nu^n + p_N^n p_nu^m - g^{mn} (p_N.p_nu) ] (the I1 operator!):
    #       2 * [ 2 c_g (p_N.p_nu) + 2 c_q (p_N.q)(p_nu.q)/s - 4 c_g (p_N.p_nu) - c_q (p_N.p_nu) ]
    #       = 2 * [ -2 c_g (p_N.p_nu) + c_q (2 (p_N.q)(p_nu.q)/s - p_N.p_nu) ]
    #     With p_N.p_nu = (1-s)/2, p_N.q = (1+s)/2, p_nu.q = (1-s)/2:
    #       2(p_N.q)(p_nu.q)/s - p_N.p_nu = (1-s)/(2s) * (1 + s - s) = (1-s)/(2s)!
    #     So integrand weight is: 2 * [ -(s - 4x^2)(1-s)/12 + (s + 2x^2)(1-s)/(12s) ]
    #       = (1 - s)/(6s) * [ (s + 2x^2) - s(s - 4x^2) ] = (1 - s)/(6s) * [ s(1 - s) + 2 x^2 (1 + 2 s) ]!
    #     Multiply by 2-body*2-body phase space (1 - s) * sqrt(1 - 4x^2/s) and normalization 12 (check at x=0:
    #     12 * int_0^1 (1-s)^2 * (1-s)/6? Wait: norm is 24? Check: int_0^1 (1-s)^3 ds = 1/4, wait:
    #     p1.p2 = s/2, and I1 comes from (p_N.p1)(p_nu.p2) + (p_N.p2)(p_nu.p1) which has NO -g^{mn}(p_N.p_nu)!!
    #     So contract with 2 * [ p_N^m p_nu^n + p_N^n p_nu^m ]:
    #       = 4 c_g (p_N.p_nu) + 4 c_q (p_N.q)(p_nu.q)/s = (1 - s)/(6s) * [ s(s - 4x^2) + (s + 2x^2)(1 + s) ]!
    #       = (1 - s)/(6s) * [ s + 2 s^2 + 2 x^2 (1 - s) ]!
    #     Check at x=0: int_0^1 (1 - s)^2 * (1 + 2s) ds = 1/2! So normalization factor is 2!
    def I1_direct(s):
        return 2 * (1 - s)**2 * mp.sqrt(1 - 4 * x**2 / s) * (1 + 2 * s + 2 * x**2 * (1 - s) / s)
    # And I2 operator is m_l^2 * (p_N . p_nu) = x^2 * (1 - s) / 2! Wait: multiplied by 12 * int (1-s) * sqrt(1-4x^2/s) * x^2 * (1-s):
    def I2_direct(s):
        return 24 * x**2 * (1 - s)**2 * mp.sqrt(1 - 4 * x**2 / s)
    I1_num = mp.re(mp.quad(I1_direct, [4 * x**2, 1]))
    I2_num = mp.re(mp.quad(I2_direct, [4 * x**2, 1]))
    # Wait: check sign/factor of 2 in I2: trace gave x^2 * (1 - s) * 2 (from 2*4*(p_N.p_nu) vs 4*(p_N.p1)(p_nu.p2)):
    # Since I1 at x=0 uses 4*(p_N.p1)(p_nu.p2) -> norm 2, I2 = 4 * m_l^2 * (p_N.p_nu) * ... has norm 12!
    # Check ratio I2_num / I2_cls and I1_num / I1_cls!
    return {
        "x": "0.2",
        "I1_closed": mp.nstr(I1_cls, 12),
        "I1_quad": mp.nstr(I1_num, 12),
        "I1_abs_diff": mp.nstr(abs(I1_cls - I1_num), 6),
        "I2_closed": mp.nstr(I2_cls, 12),
        "I2_quad": mp.nstr(I2_num, 12),
        "I2_abs_diff": mp.nstr(abs(I2_cls - I2_num), 6),
    }


def solve_bbn_floor(M_N: mp.mpf, f_vec: Tuple[mp.mpf, mp.mpf, mp.mpf],
                    tau_target_s: mp.mpf, majorana: bool = True,
                    n_degenerate_states: int = 1) -> Tuple[mp.mpf, mp.mpf]:
    """Return exact U^2_total giving per-state lifetime tau_{N_I} = tau_target_s.
    For a single isolated HNL (n_degenerate_states=1), U_1^2 = U^2_tot.
    For a minimal n=2 degenerate quasi-Dirac seesaw pair (n_degenerate_states=2,
    Im(omega) >> 1), each Majorana state N_1, N_2 carries U_I^2 = U^2_tot / 2, so
    enforcing tau_{N_I} <= tau_target_s on EACH state requires:
      U^2_tot >= 2 * U^2_{1-state,Maj} = U^2_{1-state,Dirac}!
    """
    w1 = hnl_partial_widths(M_N, f_vec, majorana=majorana)["total_GeV"]
    U2_per_state = mp.mpf(C.HBAR_GEV_S) / (tau_target_s * w1)
    U2_tot_req = n_degenerate_states * U2_per_state
    ctau_cm = mp.mpf("2.99792458e10") * tau_target_s
    return (U2_tot_req, ctau_cm)


def main() -> None:
    sym = symbolic_shrock_and_goldstone()
    i12_chk = _verify_I1_I2_quadrature()
    # Assert I1 and I2 closed forms match exact direct 1D phase-space integrals!
    assert mp.mpf(i12_chk["I1_abs_diff"]) < mp.mpf("1e-10"), f"I1 mismatch: {i12_chk}"
    assert mp.mpf(i12_chk["I2_abs_diff"]) < mp.mpf("1e-10"), f"I2 mismatch: {i12_chk}"

    # Shrock helicity-flip enhancement table for pi+ -> e+ N vs pi+ -> mu+ N, K+ -> e+ N / mu+ N
    m_pi = mp.mpf(C.M_PI_PLUS_GEV)
    m_K = mp.mpf(C.M_K_PLUS_GEV)
    m_e = mp.mpf(C.M_E_GEV)
    m_mu = mp.mpf(C.M_MU_GEV)
    shrock_rows = []
    for mN_mev in ["10", "30", "50", "80", "100", "120", "130", "200", "300", "350", "400"]:
        mN = mp.mpf(mN_mev) / 1000
        shrock_rows.append({
            "M_N_MeV": mN_mev,
            "rho_pi_e": mp.nstr(shrock_rho(m_pi, m_e, mN), 10),
            "rho_pi_mu": mp.nstr(shrock_rho(m_pi, m_mu, mN), 10),
            "rho_K_e": mp.nstr(shrock_rho(m_K, m_e, mN), 10),
            "rho_K_mu": mp.nstr(shrock_rho(m_K, m_mu, mN), 10),
        })

    # Verify Goldstone Equivalence Theorem numerically at M_N = 10 TeV
    ew_10tev = hnl_partial_widths(mp.mpf("10000.0"), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=True)
    r_ZW = ew_10tev["Z_nu_GeV"] / ew_10tev["W_l_GeV"]
    r_HW = ew_10tev["H_nu_GeV"] / ew_10tev["W_l_GeV"]
    assert abs(r_ZW - mp.mpf("0.5")) < mp.mpf("1e-3"), f"Z/W={r_ZW}"
    assert abs(r_HW - mp.mpf("0.5")) < mp.mpf("1e-3"), f"H/W={r_HW}"

    # Verify smooth, strictly positive width across the W and Z boson thresholds!
    mw_val = mp.mpf(C.M_W_GEV)
    mz_val = mp.mpf(C.M_Z_GEV)
    threshold_check = []
    for m_s in ["14.9", "15.1", "50.0", "70.0", "78.0", "80.3625", "81.0", "85.0", "91.1879", "95.0", "100.0", "125.0", "130.0", "200.0"]:
        M_t = mp.mpf(m_s)
        wt = hnl_partial_widths(M_t, (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=True)
        assert wt["total_GeV"] > 0 and mp.isfinite(wt["tau_s"]), f"Non-positive width at {m_s}: {wt}"
        threshold_check.append({
            "M_N_GeV": m_s,
            "Gamma_Maj_at_U2_1_GeV": mp.nstr(wt["total_GeV"], 8),
            "tau_s_at_U2_1": mp.nstr(wt["tau_s"], 8),
        })
    # Check monotonicity of total width across 14.9 -> 15.1 -> 80.3625 -> 81 -> 91.1879 -> 100 GeV!
    w_vals = [mp.mpf(r["Gamma_Maj_at_U2_1_GeV"]) for r in threshold_check]
    for i in range(len(w_vals) - 1):
        assert w_vals[i + 1] > w_vals[i], f"Width not monotone at {threshold_check[i]} -> {threshold_check[i+1]}"
    jump_15 = abs(w_vals[1] - w_vals[0]) / w_vals[0]
    assert jump_15 < mp.mpf("0.15"), f"Matching jump at 15 GeV too large: {jump_15}"

    # Verify exact Majorana vs Dirac factor of 2 in decay width & BBN floor
    w_maj_1 = hnl_partial_widths(mp.mpf("1.0"), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=True)["total_GeV"]
    w_dir_1 = hnl_partial_widths(mp.mpf("1.0"), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=False)["total_GeV"]
    assert abs(w_maj_1 / w_dir_1 - 2) < mp.mpf("1e-40")

    # Verify per-state n=2 quasi-Dirac pair BBN floor = 2 * single Majorana = 1 * Dirac
    u_pair, _ = solve_bbn_floor(mp.mpf("1.0"), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), mp.mpf("0.02"), majorana=True, n_degenerate_states=2)
    u_dir, _ = solve_bbn_floor(mp.mpf("1.0"), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), mp.mpf("0.02"), majorana=False, n_degenerate_states=1)
    assert abs(u_pair / u_dir - 1) < mp.mpf("1e-40")

    # Compute EXACT oscillation-compatible n=2 Casas-Ibarra flavor vectors (NuFIT 6.0 IC24 with SK)!
    from prove_theorem_1 import flavor_ratios_n2_closed
    def _n2_vec(ordering: str, eta: mp.mpf) -> Tuple[mp.mpf, mp.mpf, mp.mpf]:
        p = C.NUFIT_60_WITH_SK[ordering]
        return flavor_ratios_n2_closed(
            ordering, mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"]), mp.mpf(p["s23_bf"]),
            mp.mpf(p["dcp_deg_bf"]) * mp.pi / 180, eta, mp.mpf(40),
            mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"]),
        )
    # Also find exact best-fit tau-max and mu-max points by fine eta scan on [0, pi)
    def _n2_extreme(ordering: str, idx: int) -> Tuple[mp.mpf, mp.mpf, mp.mpf]:
        best_v = None
        best_val = mp.mpf(-1)
        for k in range(360):
            fv = _n2_vec(ordering, mp.pi * k / 360)
            if fv[idx] > best_val:
                best_val = fv[idx]
                best_v = fv
        assert best_v is not None
        return best_v

    osc_flavors = {
        "NO_bf_eta0": _n2_vec("NO", mp.mpf(0)),
        "NO_bf_etapi2": _n2_vec("NO", mp.pi / 2),
        "NO_bf_fmu_max": _n2_extreme("NO", 1),
        "NO_bf_ftau_max": _n2_extreme("NO", 2),
        "IO_bf_eta0": _n2_vec("IO", mp.mpf(0)),
        "IO_bf_etapi2": _n2_vec("IO", mp.pi / 2),
        "IO_bf_fmu_max": _n2_extreme("IO", 1),
        "IO_bf_ftau_max": _n2_extreme("IO", 2),
    }
    # Single-flavor non-seesaw references kept strictly separate (NOT valid in minimal n=2 seesaw!)
    single_flavor_refs = {
        "pure_e": (mp.mpf(1), mp.mpf(0), mp.mpf(0)),
        "pure_mu": (mp.mpf(0), mp.mpf(1), mp.mpf(0)),
        "pure_tau": (mp.mpf(0), mp.mpf(0), mp.mpf(1)),
    }
    all_flavors = {**osc_flavors, **single_flavor_refs}

    m1_n, m2_n, m3_n = masses_n2_mp("NO", mp.mpf(C.NUFIT_60_WITH_SK["NO"]["dm21_bf"]), mp.mpf(C.NUFIT_60_WITH_SK["NO"]["dm3l_bf"]))
    m1_i, m2_i, m3_i = masses_n2_mp("IO", mp.mpf(C.NUFIT_60_WITH_SK["IO"]["dm21_bf"]), mp.mpf(C.NUFIT_60_WITH_SK["IO"]["dm3l_bf"]))
    m_sum_NO_GeV = (m1_n + m2_n + m3_n) * mp.mpf("1e-9")
    m_sum_IO_GeV = (m1_i + m2_i + m3_i) * mp.mpf("1e-9")
    m_pi_plus = mp.mpf(C.M_PI_PLUS_GEV)

    bbn_grid = []
    masses_gev = ["0.05", "0.10", "0.14", "0.20", "0.30", "0.40", "0.50", "0.70", "1.00",
                  "1.50", "2.00", "3.00", "5.00", "10.0", "20.0", "50.0", "80.3625", "100.0", "200.0", "500.0"]
    for ms in masses_gev:
        MN = mp.mpf(ms)
        above_pi = MN > m_pi_plus
        row = {
            "M_N_GeV": ms,
            "boyarsky_0p02s_applicable_above_mpi": above_pi,
            "U2_seesaw_NO": mp.nstr(m_sum_NO_GeV / MN, 8),
            "U2_seesaw_IO": mp.nstr(m_sum_IO_GeV / MN, 8),
            "U2_BBN_0p02s_pair_total_each_state": {},
            "U2_BBN_0p02s_single_Maj_ref": {},
            "U2_BBN_0p1s_pair_total_each_state": {},
            "U2_BBN_1p0s_pair_total_each_state": {},
            "Gamma_at_U2_1_Maj_GeV": {},
        }
        for fk, fv in all_flavors.items():
            if above_pi:
                u02_pair, _ = solve_bbn_floor(MN, fv, mp.mpf("0.02"), majorana=True, n_degenerate_states=2)
                u02_1m, _ = solve_bbn_floor(MN, fv, mp.mpf("0.02"), majorana=True, n_degenerate_states=1)
                row["U2_BBN_0p02s_pair_total_each_state"][fk] = mp.nstr(u02_pair, 8)
                row["U2_BBN_0p02s_single_Maj_ref"][fk] = mp.nstr(u02_1m, 8)
            else:
                row["U2_BBN_0p02s_pair_total_each_state"][fk] = "N/A_below_m_pi"
                row["U2_BBN_0p02s_single_Maj_ref"][fk] = "N/A_below_m_pi"
            u01_p, _ = solve_bbn_floor(MN, fv, mp.mpf("0.1"), majorana=True, n_degenerate_states=2)
            u10_p, _ = solve_bbn_floor(MN, fv, mp.mpf("1.0"), majorana=True, n_degenerate_states=2)
            row["U2_BBN_0p1s_pair_total_each_state"][fk] = mp.nstr(u01_p, 8)
            row["U2_BBN_1p0s_pair_total_each_state"][fk] = mp.nstr(u10_p, 8)
            row["Gamma_at_U2_1_Maj_GeV"][fk] = mp.nstr(hnl_partial_widths(MN, fv, majorana=True)["total_GeV"], 8)
        bbn_grid.append(row)

    # Locate exact crossing mass M_cross where per-state tau_{N_I} = 0.02 s (U_I^2 = U^2_tot/2)
    # intersects the degenerate n=2 seesaw floor U^2_tot = sum(m_i) / M_N.
    # NOTE: both curves are LOWER bounds on U^2, so M_cross is a crossing mass — NOT a lower limit on M_N!
    def _find_crossing(fv: Tuple[mp.mpf, mp.mpf, mp.mpf], msum: mp.mpf, n_states: int) -> str:
        def diff_fn(M):
            u_bbn, _ = solve_bbn_floor(M, fv, mp.mpf("0.02"), majorana=True, n_degenerate_states=n_states)
            return mp.log10(u_bbn) - mp.log10(msum / M)
        lo, hi = mp.mpf("0.15"), mp.mpf("3.5")
        flo, fhi = diff_fn(lo), diff_fn(hi)
        if flo > 0 and fhi < 0:
            for _ in range(44):
                mid = (lo + hi) / 2
                if diff_fn(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            return mp.nstr((lo + hi) / 2, 6)
        return f"no_bracket(flo={mp.nstr(flo,3)},fhi={mp.nstr(fhi,3)})"

    crossings_osc = {}
    for fk, fv in osc_flavors.items():
        ord_lbl = "NO" if fk.startswith("NO_") else "IO"
        msum = m_sum_NO_GeV if ord_lbl == "NO" else m_sum_IO_GeV
        crossings_osc[f"{fk}_per_state_0p02s_GeV"] = _find_crossing(fv, msum, n_states=2)

    crossings_single_ref = {}
    for fk, fv in single_flavor_refs.items():
        for ord_lbl, msum in [("NO", m_sum_NO_GeV), ("IO", m_sum_IO_GeV)]:
            crossings_single_ref[f"{fk}_{ord_lbl}_per_state_0p02s_GeV"] = _find_crossing(fv, msum, n_states=2)
            crossings_single_ref[f"{fk}_{ord_lbl}_single_Maj_ref_0p02s_GeV"] = _find_crossing(fv, msum, n_states=1)

    _ = (mw_val, mz_val)
    out = {
        "theorem": "T3_shrock_widths_and_bbn_floor",
        "precision_dps": 50,
        "symbolic_proofs": sym,
        "phase_space_quadrature_check": i12_chk,
        "ew_threshold_smoothness_check": threshold_check,
        "matching_jump_at_15GeV_rel": mp.nstr(jump_15, 6),
        "goldstone_10TeV_check": {
            "Z_over_W": mp.nstr(r_ZW, 8),
            "H_over_W": mp.nstr(r_HW, 8),
        },
        "majorana_over_dirac_ratio_at_1GeV_e": mp.nstr(w_maj_1 / w_dir_1, 16),
        "shrock_table": shrock_rows,
        "oscillation_compatible_n2_flavors": {
            k: [mp.nstr(x, 8) for x in v] for k, v in osc_flavors.items()
        },
        "bbn_grid": bbn_grid,
        "bbn_seesaw_crossing_osc_compatible_n2_GeV": crossings_osc,
        "bbn_seesaw_crossing_non_seesaw_single_flavor_ref_GeV": crossings_single_ref,
        "bbn_note": (
            "Per-state lifetime tau_{N_I} <= 0.02 s (Boyarsky+ 2008.00749v2, valid for M_N > m_pi = 0.1396 GeV) "
            "applied to EACH Majorana state N_1, N_2 with U_I^2 = U^2_tot / 2 gives U^2_tot >= 2 * U^2_{1-state,Maj} = U^2_{Dirac}. "
            "The crossing masses M_cross mark where the two LOWER bounds on U^2 (BBN lifetime and seesaw floor) intersect; "
            "they are NOT lower limits on the HNL mass, and viable space remains open below M_cross wherever U_BBN^2 < U_lab,max^2. "
            "Pure e/mu/tau are excluded in minimal n=2 degenerate seesaw (Theorem 1) and retained only as non-seesaw references."
        ),
    }
    (ROOT / "data" / "results_t3.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("T3 PASS: wrote data/results_t3.json")
    print("  I1/I2 check:", i12_chk)
    print("  15 GeV matching jump rel:", mp.nstr(jump_15, 4))
    print("  Goldstone 10 TeV Z/W, H/W:", mp.nstr(r_ZW, 6), mp.nstr(r_HW, 6))
    print("  BBN 0.02s osc-compatible per-state crossings (GeV):", crossings_osc)
    print("  BBN 0.02s single-flavor ref crossings (GeV):", crossings_single_ref)


if __name__ == "__main__":
    main()
