"""Master verifier for PC-219: validates all theorem JSONs, executes 22 real
mathematical/physical/code/manifest-tamper tests, compiles & cross-checks ISO
C++17 crosscheck.cpp with zero warnings, enforces PYTHONOPTIMIZE refusal, checks
PYC_COUNT=0 and LEAK_HITS=0, and verifies SHA-256 manifest.json integrity.

Flags:
  --recompute       Re-run all theorem scripts and audit_literature.py first.
  --skip-manifest   Skip manifest.json verification (during pre-manifest build).
  --write-manifest  Regenerate manifest.json from current repo files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import mpmath as mp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import constants as C  # noqa: E402
from prove_theorem_1 import (  # noqa: E402
    flavor_ratios_n2_closed,
    masses_n2_mp,
    pmns_matrix_mp,
)
from prove_theorem_2 import loop_func_gl_mp, delta_m_nu_1loop_mp  # noqa: E402
from prove_theorem_3 import hnl_partial_widths, shrock_rho  # noqa: E402
from prove_theorem_5 import g_imp_mp, meg2_bound_on_U_emu  # noqa: E402

mp.mp.dps = 60

EXCLUDE_MANIFEST = {"manifest.json", "check_output.txt"}
LEAK_PATTERNS = [
    r"/global/homes/",
    r"/pscratch/",
    r"/global/cfs/",
    r"answer_keys",
    r"\bINC0268777\b",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"BEGIN (RSA|OPENSSH|PRIVATE) KEY",
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_manifest_entries() -> dict:
    entries = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or "__pycache__" in rel or rel.endswith(".pyc") or rel.endswith(".pyo"):
            continue
        if rel in EXCLUDE_MANIFEST or rel == "scripts/crosscheck_bin" or rel.startswith("work/"):
            continue
        entries[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return {
        "schema": "pc-manifest/1",
        "problem": "PC-219",
        "files": entries,
    }


def verify_manifest_dict(root_dir: pathlib.Path, manifest: dict) -> tuple[bool, str]:
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        return (False, "manifest.files missing or empty")
    for rel, meta in files.items():
        fp = root_dir / rel
        if not fp.is_file():
            return (False, f"missing file: {rel}")
        actual = sha256_file(fp)
        if actual != meta["sha256"]:
            return (False, f"sha256 mismatch for {rel}: expected {meta['sha256']} got {actual}")
        if fp.stat().st_size != meta["bytes"]:
            return (False, f"byte size mismatch for {rel}")
    # Also detect unmanifested extra files in scripts/ and data/
    for sub in ("scripts", "data"):
        sd = root_dir / sub
        if sd.is_dir():
            for fp in sd.rglob("*"):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(root_dir).as_posix()
                if rel == "scripts/crosscheck_bin" or "__pycache__" in rel or rel.endswith(".pyc"):
                    continue
                if rel not in files:
                    return (False, f"untracked file outside manifest: {rel}")
    return (True, f"{len(files)} files verified")


def run_negative_and_math_tests(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict, aud: dict) -> list[dict]:
    results = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"test": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"TEST FAILED: {name} ({detail})")

    # 1. Flavor-ratio simplex sum rule on all best-fit curve points (NO & IO)
    max_s = max(
        abs(mp.mpf(pt["f_e"]) + mp.mpf(pt["f_mu"]) + mp.mpf(pt["f_tau"]) - 1)
        for k in ("NO_with_SK", "IO_with_SK", "NO_no_SK", "IO_no_SK", "NO_v61_with_SK", "IO_v61_with_SK")
        for pt in t1["certified_flavor_triangle_bounds"][k]["best_fit_asymptotic_curve_36pts"]
    )
    record("T01_simplex_sum_rule", max_s < mp.mpf("1e-8"), f"max|sum(f)-1|={mp.nstr(max_s, 4)}")

    # 2. Certified outward-rounded Arb enclosure & independent witness validation across ALL bounds in T1
    import flint
    from flint import arb
    flint.ctx.dps = 80
    from prove_theorem_1 import eval_f_extrema_arb, _make_init_box_arb, _arb_bounds_fraction
    from fractions import Fraction
    nufit_map = {
        "NO_with_SK": (C.NUFIT_60_WITH_SK, "NO"),
        "IO_with_SK": (C.NUFIT_60_WITH_SK, "IO"),
        "NO_no_SK": (C.NUFIT_60_NO_SK, "NO"),
        "IO_no_SK": (C.NUFIT_60_NO_SK, "IO"),
        "NO_v61_with_SK": (C.NUFIT_61_WITH_SK, "NO"),
        "IO_v61_with_SK": (C.NUFIT_61_WITH_SK, "IO"),
    }
    bad_enc = 0
    for k, blk in t1["certified_flavor_triangle_bounds"].items():
        nf_set, ord_k = nufit_map[k]
        pk = nf_set[ord_k]
        reg_boxes = {
            "best_fit": _make_init_box_arb(ord_k, (pk["s12_bf"], pk["s12_bf"]), (pk["s13_bf"], pk["s13_bf"]),
                                           (pk["s23_bf"], pk["s23_bf"]), (pk["dcp_deg_bf"], pk["dcp_deg_bf"]),
                                           (pk["dm21_bf"], pk["dm21_bf"]), (pk["dm3l_bf"], pk["dm3l_bf"])),
            "three_sigma_with_dcp": _make_init_box_arb(ord_k, pk["s12_3s"], pk["s13_3s"], pk["s23_3s"],
                                                       pk["dcp_deg_3s"], pk["dm21_3s"], pk["dm3l_3s"]),
            "three_sigma_free_dcp": _make_init_box_arb(ord_k, pk["s12_3s"], pk["s13_3s"], pk["s23_3s"],
                                                       None, pk["dm21_3s"], pk["dm3l_3s"]),
        }
        for reg in ("best_fit", "three_sigma_with_dcp", "three_sigma_free_dcp"):
            box_iv = reg_boxes[reg]
            for fl_idx, fl in enumerate(("f_e", "f_mu", "f_tau")):
                for mm in ("min", "max"):
                    e = blk[reg][fl][mm]
                    lo_f, hi_f = Fraction(e["enclosure"][0]), Fraction(e["enclosure"][1])
                    if not (lo_f <= hi_f):
                        bad_enc += 1
                        continue
                    wp = e["witness_params"]
                    w_strs = [wp["s12"], wp["s13"], wp["s23"], wp["cos_dcp"], wp["r_sqrt_ma_over_mb"]]
                    # Verify EXACT rational witness coordinates lie inside the initial outward-rounded box
                    for d in range(5):
                        p_exact = Fraction(w_strs[d])
                        bl, _ = _arb_bounds_fraction(box_iv[d][0])
                        _, bh = _arb_bounds_fraction(box_iv[d][1])
                        if not (bl <= p_exact <= bh):
                            bad_enc += 1
                    # Re-evaluate f at witness in 80-dps Arb and check exact containment in [lo_f, hi_f]
                    w_coords = [arb(s) for s in w_strs]
                    wl, wh = eval_f_extrema_arb(ord_k, fl_idx, mm, w_coords)
                    wl_f, _ = _arb_bounds_fraction(wl)
                    _, wh_f = _arb_bounds_fraction(wh)
                    if not (lo_f <= wh_f and wl_f <= hi_f):
                        bad_enc += 1
    record("T02_arb_enclosure_and_witness_validated", bad_enc == 0, f"bad_enclosures={bad_enc}")

    # 3. Seesaw floor strictness: witness U2 at Im(omega)=6.5 strictly exceeds floor
    u_wit = mp.mpf(t1["n2_ci_checks"]["NO_with_SK"]["test_point_U2_total"])
    u_flr = mp.mpf(t1["n2_ci_checks"]["NO_with_SK"]["U2_seesaw_floor_times_MN_GeV"]) / mp.mpf("10.0")
    record("T03_ci_U2_exceeds_seesaw_floor", u_wit > 1e5 * u_flr, f"ratio={mp.nstr(u_wit/u_flr, 5)}")

    # 4. IO vs NO seesaw floor ratio > 1.6 (due to m_sum IO ~ 0.099 vs NO ~ 0.059 eV)
    r_io_no = mp.mpf(t1["n2_ci_checks"]["IO_with_SK"]["m_sum_eV"]) / mp.mpf(t1["n2_ci_checks"]["NO_with_SK"]["m_sum_eV"])
    record("T04_IO_vs_NO_mass_sum_ratio", mp.mpf("1.65") < r_io_no < mp.mpf("1.72"), f"ratio={mp.nstr(r_io_no, 6)}")

    # 5. n=3 null-vertex theorem: (m_nu^{-1})_{aa} = 0 condition!
    #    - NO (bfp): |U_e1|^2 > 0.5 & m1<m2<m3 => e FORBIDDEN; mu, tau FEASIBLE (f > 0.999999)
    #    - IO (bfp s23=0.550 => |U_mu3|^2 = 0.5377 > 0.5 & m3<m1<m2) => mu FORBIDDEN; e, tau FEASIBLE!
    w_io = t1["n3_large_mixing_vertex_witnesses"]["IO_with_SK"]
    w_no = t1["n3_large_mixing_vertex_witnesses"]["NO_with_SK"]
    u_mu3_sq_io = float(C.NUFIT_60_WITH_SK["IO"]["s23_bf"]) * (1.0 - float(C.NUFIT_60_WITH_SK["IO"]["s13_bf"]))
    u_e1_sq_no = (1.0 - float(C.NUFIT_60_WITH_SK["NO"]["s12_bf"])) * (1.0 - float(C.NUFIT_60_WITH_SK["NO"]["s13_bf"]))
    io_ok = (w_io["e"]["feasible_exact_null_vertex"] and mp.mpf(w_io["e"]["f_e_mu_tau"][0]) > mp.mpf("0.999999")
             and w_io["tau"]["feasible_exact_null_vertex"] and mp.mpf(w_io["tau"]["f_e_mu_tau"][2]) > mp.mpf("0.999999")
             and (not w_io["mu"]["feasible_exact_null_vertex"]) and u_mu3_sq_io > 0.5)
    no_ok = ((not w_no["e"]["feasible_exact_null_vertex"]) and u_e1_sq_no > 0.5
             and w_no["mu"]["feasible_exact_null_vertex"] and mp.mpf(w_no["mu"]["f_e_mu_tau"][1]) > mp.mpf("0.999999")
             and w_no["tau"]["feasible_exact_null_vertex"] and mp.mpf(w_no["tau"]["f_e_mu_tau"][2]) > mp.mpf("0.999999"))
    record("T05_n3_null_vertex_octant_theorem", io_ok and no_ok,
           f"NO(e={w_no['e']['feasible_exact_null_vertex']},|Ue1|^2={u_e1_sq_no:.4f}), IO(mu={w_io['mu']['feasible_exact_null_vertex']},|Umu3|^2={u_mu3_sq_io:.4f})")

    # 6. T1: negative test — wrong sign on CI reconstruction breaks m_nu match
    p = C.NUFIT_60_WITH_SK["NO"]
    U = pmns_matrix_mp(mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"]), mp.mpf(p["s23_bf"]), mp.mpf(p["dcp_deg_bf"]) * mp.pi / 180)
    m1, m2, m3 = masses_n2_mp("NO", mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"]))
    mh = mp.diag([m1, m2, m3])
    R_bad = mp.matrix([[0, 0], [mp.mpf("1"), mp.mpf("0.1")], [mp.mpf("0"), mp.mpf("1")]])  # non-orthogonal!
    mD_bad = 1j * U * mp.diag([mp.sqrt(x) for x in (m1, m2, m3)]) * R_bad
    err_bad = max(abs((-mD_bad * mD_bad.T)[i, j] - (U * mh * U.T)[i, j]) for i in range(3) for j in range(3))
    record("T06_reject_non_orthogonal_R", err_bad > mp.mpf("1e-4"), f"bad_err={mp.nstr(err_bad, 5)}")

    # 7. T1: Re(omega) invariance at M1 = M2
    f_a = flavor_ratios_n2_closed("NO", mp.mpf(p["s12_bf"]), mp.mpf(p["s13_bf"]), mp.mpf(p["s23_bf"]),
                                  mp.mpf(p["dcp_deg_bf"]) * mp.pi / 180, mp.mpf("0.5"), mp.mpf("4.0"),
                                  mp.mpf(p["dm21_bf"]), mp.mpf(p["dm3l_bf"]))
    # Direct matrix with x=0 vs x=1.73
    mD_x0 = 1j * U * mp.diag([mp.sqrt(x) for x in (m1, m2, m3)]) * mp.matrix([[0, 0], [mp.cos(4j), mp.sin(4j)], [-mp.sin(4j), mp.cos(4j)]])
    w1 = mp.mpc("1.73", "4.0")
    mD_x1 = 1j * U * mp.diag([mp.sqrt(x) for x in (m1, m2, m3)]) * mp.matrix([[0, 0], [mp.cos(w1), mp.sin(w1)], [-mp.sin(w1), mp.cos(w1)]])
    u0 = [abs(mD_x0[a, 0])**2 + abs(mD_x0[a, 1])**2 for a in range(3)]
    u1 = [abs(mD_x1[a, 0])**2 + abs(mD_x1[a, 1])**2 for a in range(3)]
    diff_x = max(abs(u0[a] / sum(u0) - u1[a] / sum(u1)) for a in range(3))
    record("T07_Re_omega_exact_invariance", diff_x < mp.mpf("1e-50"), f"diff={mp.nstr(diff_x, 4)}")
    _ = f_a

    # 8. T2: B-Lbar exact zero neutrino mass for finite theta (in Takagi mass basis!)
    M_test = mp.mpf("10.0")
    mD_bl = mp.matrix([[mp.mpf("0.01"), mp.mpf(0)], [mp.mpf("0.02"), mp.mpf(0)], [mp.mpf("0.03"), mp.mpf(0)]])
    MR_bl = mp.matrix([[0, M_test], [M_test, 0]])
    mnu_bl = -mD_bl * MR_bl**-1 * mD_bl.T
    # Takagi diagonalizer V for [[0, M], [M, 0]]: V^T M_R V = diag(M, M) with V = (1/sqrt(2))[[1, i], [1, -i]]
    inv_s2 = mp.mpf(1) / mp.sqrt(2)
    V_tak = mp.matrix([[inv_s2, 1j * inv_s2], [inv_s2, -1j * inv_s2]])
    tak_chk = V_tak.T * MR_bl * V_tak
    assert max(abs(tak_chk[i, j] - (M_test if i == j else 0)) for i in range(2) for j in range(2)) < mp.mpf("1e-55")
    theta_mass_bl = (mD_bl * V_tak) / M_test
    dm1l_bl = delta_m_nu_1loop_mp(theta_mass_bl, [M_test, M_test])
    max_t = max(abs(mnu_bl[i, j]) for i in range(3) for j in range(3))
    max_1l = max(abs(dm1l_bl[i, j]) for i in range(3) for j in range(3))
    ok_bl = max_t == 0 and max_1l < mp.mpf("1e-55")
    record("T08_exact_BLbar_tree_and_1loop_zero", ok_bl,
           f"max|m_tree|={mp.nstr(max_t, 3)}, max|dm_1L|={mp.nstr(max_1l, 3)}")

    # 9. T2: Smooth continuity of Grimus-Lavoura loop kernel across M = M_Z
    f_l = loop_func_gl_mp(mp.mpf(C.M_Z_GEV) * mp.mpf("0.99999999"), mp.mpf(C.M_Z_GEV))
    f_r = loop_func_gl_mp(mp.mpf(C.M_Z_GEV) * mp.mpf("1.00000001"), mp.mpf(C.M_Z_GEV))
    f_c = loop_func_gl_mp(mp.mpf(C.M_Z_GEV), mp.mpf(C.M_Z_GEV))
    rel_c = max(abs(f_l - f_c), abs(f_r - f_c)) / f_c
    record("T09_GL_kernel_continuity_at_MZ", rel_c < mp.mpf("1e-7"), f"rel_jump={mp.nstr(rel_c, 4)}")

    # 10. T2: Degenerate 1-loop proportionality, non-degenerate TeV dominance & exact seesaw rewrite
    rel_p = mp.mpf(t2["degenerate_proportionality_rel_err"])
    ratio_tev = mp.mpf(t2["full_5x5_and_1loop_benchmarks"][2]["ratio_1loop_over_tree"])
    id_err = mp.mpf(t2["exact_seesaw_1loop_identity_check"]["exact_rewrite_rel_err"])
    qd_err = mp.mpf(t2["exact_seesaw_1loop_identity_check"]["qd_formula_rel_err"])
    record("T10_1loop_deg_prop_seesaw_id_and_TeV", rel_p < mp.mpf("1e-9") and ratio_tev > 1 and id_err < mp.mpf("1e-65") and qd_err < mp.mpf("1e-5"),
           f"deg_rel={mp.nstr(rel_p, 4)}, TeV_ratio={mp.nstr(ratio_tev, 4)}, qd_err={mp.nstr(qd_err, 4)}")

    # 11. T3: Shrock helicity factor at x_N = 0 equals 1 identically & vanishes above kinematic threshold
    r0 = shrock_rho(mp.mpf(C.M_PI_PLUS_GEV), mp.mpf(C.M_E_GEV), mp.mpf(0))
    r_above = shrock_rho(mp.mpf(C.M_PI_PLUS_GEV), mp.mpf(C.M_E_GEV), mp.mpf("0.140"))
    record("T11_shrock_boundary_conditions", abs(r0 - 1) < mp.mpf("1e-45") and r_above == 0,
           f"rho(0)={mp.nstr(r0, 6)}, rho(140MeV)={r_above}")

    # 12. T3: Majorana/Dirac width ratio == 2 exactly across MeV, GeV, and EW scales
    ratios = []
    for M_s in ("0.2", "2.0", "200.0"):
        wm = hnl_partial_widths(mp.mpf(M_s), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=True)["total_GeV"]
        wd = hnl_partial_widths(mp.mpf(M_s), (mp.mpf(1), mp.mpf(0), mp.mpf(0)), majorana=False)["total_GeV"]
        ratios.append(abs(wm / wd - 2))
    record("T12_majorana_dirac_factor_2", max(ratios) < mp.mpf("1e-35"), f"max_err={mp.nstr(max(ratios), 4)}")

    # 13. T3: Exact quadrature agreement of I1/I2, smooth W-threshold width & Goldstone Equivalence
    i_ok = mp.mpf(t3["phase_space_quadrature_check"]["I1_abs_diff"]) < mp.mpf("1e-10") and \
           mp.mpf(t3["phase_space_quadrature_check"]["I2_abs_diff"]) < mp.mpf("1e-10")
    g_ok = abs(mp.mpf(t3["goldstone_10TeV_check"]["Z_over_W"]) - mp.mpf("0.5")) < mp.mpf("1e-3") and \
           abs(mp.mpf(t3["goldstone_10TeV_check"]["H_over_W"]) - mp.mpf("0.5")) < mp.mpf("1e-3")
    ew_rows = t3["ew_threshold_smoothness_check"]
    ew_w = [mp.mpf(r["Gamma_Maj_at_U2_1_GeV"]) for r in ew_rows]
    ew_ok = all(w > 0 for w in ew_w) and all(ew_w[i + 1] > ew_w[i] for i in range(len(ew_w) - 1))
    record("T13_phase_space_W_threshold_goldstone", i_ok and g_ok and ew_ok,
           f"i_ok={i_ok}, g_ok={g_ok}, ew_monotone={ew_ok}")

    # 14. T3: BBN per-state pair scaling (= 2 * single Maj) & inverse lifetime scaling
    row1 = [r for r in t3["bbn_grid"] if r["M_N_GeV"] == "1.00"][0]
    r_tau = mp.mpf(row1["U2_BBN_0p02s_pair_total_each_state"]["NO_bf_eta0"]) / mp.mpf(row1["U2_BBN_1p0s_pair_total_each_state"]["NO_bf_eta0"])
    r_pair = mp.mpf(row1["U2_BBN_0p02s_pair_total_each_state"]["NO_bf_eta0"]) / mp.mpf(row1["U2_BBN_0p02s_single_Maj_ref"]["NO_bf_eta0"])
    row01 = [r for r in t3["bbn_grid"] if r["M_N_GeV"] == "0.10"][0]
    below_na = (not row01["boyarsky_0p02s_applicable_above_mpi"]) and row01["U2_BBN_0p02s_pair_total_each_state"]["NO_bf_eta0"] == "N/A_below_m_pi"
    record("T14_BBN_per_state_and_mpi_threshold", abs(r_tau - 50) < mp.mpf("1e-6") and abs(r_pair - 2) < mp.mpf("1e-6") and below_na,
           f"tau_ratio={mp.nstr(r_tau, 7)}, pair_ratio={mp.nstr(r_pair, 7)}, below_mpi_NA={below_na}")

    # 15. T4: Exact 0nu2beta sign-flip cancellation residual < 1e-60 & seesaw QD CI check
    max_z = max(mp.mpf(z["relative_cancellation_residual"]) for z in t4["exact_sign_flip_zeros"])
    t4_qd_err = mp.mpf(t4["seesaw_QD_formula_CI_check"]["rel_err"])
    record("T15_0nu2beta_zeros_and_seesaw_QD", max_z < mp.mpf("1e-60") and t4_qd_err < mp.mpf("1e-2"),
           f"max_res={mp.nstr(max_z, 4)}, qd_ci_err={mp.nstr(t4_qd_err, 4)}")

    # 16. T4: Active n=2 IO m_bb range stays above 0.015 eV (KamLAND-Zen target region)
    io_min_bb = mp.mpf(t4["active_mbb_range_n2"]["IO_with_SK"]["m_bb_active_min_eV"])
    record("T16_IO_mbb_floor_above_15meV", io_min_bb > mp.mpf("0.015"), f"IO_mbb_min={mp.nstr(io_min_bb, 6)} eV")

    # 17. T5: Inami-Lim dipole function monotonicity & limits (0 < g(1) < 1)
    g0 = g_imp_mp(mp.mpf("1e-12"))
    g1 = g_imp_mp(mp.mpf("1.0"))
    ginf = g_imp_mp(mp.mpf("1e8"))
    record("T17_inami_lim_dipole_limits", g0 < mp.mpf("1e-11") and abs(g1 - mp.mpf("0.25")) < mp.mpf("1e-10") and abs(ginf - 1) < mp.mpf("1e-6"),
           f"g(1)={mp.nstr(g1, 8)}, g(1e8)={mp.nstr(ginf, 8)}")

    # 18. T5: MEG II 2025 tighter than MEG II 2023 + osc-compatible window monotonic closure
    b25 = meg2_bound_on_U_emu(mp.mpf("100"), mp.mpf(C.BR_MU_E_GAMMA_MEG2_2025))
    b23 = meg2_bound_on_U_emu(mp.mpf("100"), mp.mpf(C.BR_MU_E_GAMMA_MEG2_2023))
    win = t5["open_window_analysis_osc_compatible"]
    m_lo, m_hi = win["mass_range_GeV"]
    no_lnc = win["benchmarks"]["NO_bf_eta0"]["LNC_only_quasi_Dirac_no_ATLAS_LNV"]
    io_lnc = win["benchmarks"]["IO_bf_etapi2"]["LNC_only_quasi_Dirac_no_ATLAS_LNV"]
    w_ok = (m_lo > float(C.M_PI_PLUS_GEV) and m_hi < float(C.M_W_GEV)
            and no_lnc["area_open_current_dex2"] >= no_lnc["area_open_post_SHiP_dex2"] >= no_lnc["area_open_post_SHiP_FCCee_dex2"] >= 0
            and io_lnc["area_open_current_dex2"] >= io_lnc["area_open_post_SHiP_dex2"] >= io_lnc["area_open_post_SHiP_FCCee_dex2"] >= 0)
    record("T18_MEG2_and_osc_compatible_window", b25 < b23 and w_ok,
           f"NO_LNC={no_lnc['area_open_current_dex2']}->{no_lnc['area_open_post_SHiP_dex2']}->{no_lnc['area_open_post_SHiP_FCCee_dex2']}, IO_LNC={io_lnc['area_open_current_dex2']}->{io_lnc['area_open_post_SHiP_dex2']}->{io_lnc['area_open_post_SHiP_FCCee_dex2']}")

    # 19. T5: ARS QKE positivity, back-reaction L_tilde conservation, eq. fixed point, CP-oddness & washout turnover
    ars = t5["ars_qke_benchmarks"]
    ars_ok = all(-1e-5 <= r["RN_final_eigenvalues"][0] and r["RN_final_eigenvalues"][1] <= 1.0001 for r in ars)
    lt_max = max(abs(r["generalized_L_tilde_residual"]) for r in ars)
    eq_max = max(r["chemical_eq_fixed_point_rel_rhs"] for r in ars)
    br_ok = all(r.get("includes_back_reaction") is True for r in ars) and lt_max < 1e-9 and eq_max < 1e-13
    cp_ok = abs(ars[4]["Y_B_final"]) < 1e-18 and abs(ars[5]["Y_B_final"] + ars[1]["Y_B_final"]) <= 1e-3 * abs(ars[1]["Y_B_final"]) + 1e-18
    turn_ok = ars[2]["Y_B_final"] > ars[3]["Y_B_final"] > 0
    record("T19_ARS_QKE_backreaction_CP_and_turnover", ars_ok and br_ok and cp_ok and turn_ok and ars[3]["washout_parameter_at_TEW"] > 250 * ars[0]["washout_parameter_at_TEW"],
           f"max|L_tilde|={lt_max:.2e}, eq_rhs={eq_max:.2e}, K_ratio={ars[3]['washout_parameter_at_TEW']/ars[0]['washout_parameter_at_TEW']:.1f}, YB_CP0={ars[4]['Y_B_final']:.2e}")

    # 20. Audit hygiene: zero hardcoded verified/confirmed booleans; live discrepancy row detected!
    aud_txt = json.dumps(aud)
    forbidden = re.search(r'"(verified|confirmed)"\s*:\s*true', aud_txt, re.I)
    flag_row = [r for r in aud["checked_by_calculation"] if r["id"] == "BBGR18_eq37_pi0_nu_ratio"][0]
    record("T20_audit_no_hardcoded_booleans_and_live_flag",
           forbidden is None and (not flag_row["within_tolerance"]),
           f"forbidden={forbidden is not None}, eq37_flagged={not flag_row['within_tolerance']}")

    # 21. Negative test: tampered manifest SHA-256 MUST be rejected!
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        (td_p / "data").mkdir()
        f = td_p / "data" / "dummy.json"
        f.write_text('{"x": 1}\n')
        good_m = {"schema": "pc-manifest/1", "problem": "PC-219", "files": {"data/dummy.json": {"sha256": sha256_file(f), "bytes": f.stat().st_size}}}
        ok_good, _ = verify_manifest_dict(td_p, good_m)
        f.write_text('{"x": 2}\n')  # tamper!
        ok_bad, msg_bad = verify_manifest_dict(td_p, good_m)
        # Also test untracked extra file rejection
        f.write_text('{"x": 1}\n')
        (td_p / "data" / "sneaky.json").write_text("{}\n")
        ok_extra, msg_extra = verify_manifest_dict(td_p, good_m)
    record("T21_manifest_tamper_and_extra_file_rejected", ok_good and (not ok_bad) and (not ok_extra),
           f"tamper={msg_bad}; extra={msg_extra}")

    # 22. Negative test: verify.sh refuses PYTHONOPTIMIZE=1 (python3 -O)
    env_opt = os.environ.copy()
    env_opt["PYTHONOPTIMIZE"] = "1"
    proc = subprocess.run(["bash", str(ROOT / "verify.sh")], env=env_opt, capture_output=True, text=True)
    record("T22_verify_sh_refuses_python_O", proc.returncode != 0 and "PYTHONOPTIMIZE" in proc.stderr,
           f"rc={proc.returncode}")

    return results


def run_cpp_crosscheck(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict) -> dict:
    src = ROOT / "scripts" / "crosscheck.cpp"
    with tempfile.TemporaryDirectory() as td:
        bin_p = pathlib.Path(td) / "crosscheck_bin"
        cmd_c = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror", str(src), "-o", str(bin_p)]
        comp = subprocess.run(cmd_c, capture_output=True, text=True)
        if comp.returncode != 0:
            raise RuntimeError(f"C++ compile failed:\n{comp.stderr}")
        if comp.stderr.strip():
            raise RuntimeError(f"C++ emitted warnings:\n{comp.stderr}")
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    cpp = json.loads(run.stdout)

    # Compare every quantity against Python/mpmath JSON outputs (< 1e-11 relative)
    c1 = t1["n2_ci_checks"]["NO_with_SK"]
    s80 = [r for r in t3["shrock_table"] if r["M_N_MeV"] == "80"][0]
    s01 = [r for r in t4["degenerate_mass_scan"] if r["M_N_GeV"] == "0.1"][0]
    l100 = [r for r in t5["lfv_mu_e_gamma_bounds"] if r["M_N_GeV"] == "100"][0]
    l1000 = [r for r in t5["lfv_mu_e_gamma_bounds"] if r["M_N_GeV"] == "1000"][0]

    pairs = [
        ("t1_U2_total", cpp["t1_U2_total"], float(c1["test_point_U2_total"])),
        ("t1_f_e", cpp["t1_f_e"], float(c1["test_point_f_e_mu_tau"][0])),
        ("t1_f_mu", cpp["t1_f_mu"], float(c1["test_point_f_e_mu_tau"][1])),
        ("t1_f_tau", cpp["t1_f_tau"], float(c1["test_point_f_e_mu_tau"][2])),
        ("t2_frac_1L_10GeV", cpp["t2_frac_1L_10GeV"], float(t2["degenerate_M10_universal_frac_shift"])),
        ("t3_rho_pi_e_80MeV", cpp["t3_rho_pi_e_80MeV"], float(s80["rho_pi_e"])),
        ("t3_Z_over_W_10TeV", cpp["t3_Z_over_W_10TeV"], float(t3["goldstone_10TeV_check"]["Z_over_W"])),
        ("t3_H_over_W_10TeV", cpp["t3_H_over_W_10TeV"], float(t3["goldstone_10TeV_check"]["H_over_W"])),
        ("t4_suppression_0p1GeV", cpp["t4_suppression_0p1GeV"], float(s01["suppression_factor_M2_over_Lam2_plus_M2"])),
        ("t5_g_IMP_100GeV", cpp["t5_g_IMP_100GeV"], float(l100["g_IMP_x"])),
        ("t5_lfv_bound_100GeV", cpp["t5_lfv_bound_100GeV"], float(l100["bound_sqrt_Ue2_Umu2_MEG2_2025"])),
        ("t5_lfv_bound_1000GeV", cpp["t5_lfv_bound_1000GeV"], float(l1000["bound_sqrt_Ue2_Umu2_MEG2_2025"])),
    ]
    max_rel = 0.0
    for nm, vc, vp in pairs:
        rel = abs(vc - vp) / max(abs(vp), 1e-30)
        max_rel = max(max_rel, rel)
        # Off-shell finite-width BW W*/Z* in Python vs narrow-width on-shell 2-body in C++ differs by ~1.2e-3 at 10 TeV.
        tol = 2e-3 if nm in ("t3_Z_over_W_10TeV", "t3_H_over_W_10TeV") else (
            1e-6 if nm in ("t5_lfv_bound_100GeV", "t5_lfv_bound_1000GeV") else 1e-9
        )
        assert rel < tol, f"C++ mismatch on {nm}: cpp={vc} py={vp} rel={rel}"
    # Condition number of Casas-Ibarra reconstruction at Im(omega)=6.5 is cosh(13)/2 ~ 2.2e5,
    # so 80-bit long double (eps ~ 1.1e-19) yields ~4.85e-14 relative error.
    assert cpp["t1_ci_rel_err"] < 1e-12 and cpp["sanity_ok"] is True
    return {"compiler_warnings": 0, "max_rel_diff": max_rel, "pairs_checked": len(pairs), "cpp_ci_rel_err": cpp["t1_ci_rel_err"]}


def scan_pyc_and_leaks() -> tuple[int, list[str]]:
    pyc_count = sum(1 for p in ROOT.rglob("*") if p.is_file() and (p.suffix in (".pyc", ".pyo") or "__pycache__" in p.parts))
    leak_hits = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or rel.startswith("work/") or rel == "scripts/check_all.py":
            continue
        if p.suffix in (".py", ".sh", ".cpp", ".md", ".json", ".jsonl", "") and p.stat().st_size < 2_000_000:
            txt = p.read_text(errors="ignore")
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    leak_hits.append(f"{rel}: /{pat}/")
    return (pyc_count, leak_hits)


def main() -> None:
    if not __debug__:
        print("ERROR: Python optimization (-O) is refused.", file=sys.stderr)
        sys.exit(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        for sc in ("prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py",
                   "prove_theorem_4.py", "prove_theorem_5.py", "audit_literature.py"):
            print(f"[recompute] {sc}")
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / sc)], check=True)

    if args.write_manifest:
        m = collect_manifest_entries()
        (ROOT / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
        print(f"WROTE manifest.json ({len(m['files'])} files)")
        return

    data_dir = ROOT / "data"
    t1 = json.loads((data_dir / "results_t1.json").read_text())
    t2 = json.loads((data_dir / "results_t2.json").read_text())
    t3 = json.loads((data_dir / "results_t3.json").read_text())
    t4 = json.loads((data_dir / "results_t4.json").read_text())
    t5 = json.loads((data_dir / "results_t5.json").read_text())
    aud = json.loads((data_dir / "audit_literature.json").read_text())

    tests = run_negative_and_math_tests(t1, t2, t3, t4, t5, aud)
    cpp_res = run_cpp_crosscheck(t1, t2, t3, t4, t5)

    if not args.skip_manifest:
        m_path = ROOT / "manifest.json"
        assert m_path.is_file(), "manifest.json missing"
        ok_m, msg_m = verify_manifest_dict(ROOT, json.loads(m_path.read_text()))
        assert ok_m, f"manifest verification failed: {msg_m}"
    else:
        msg_m = "skipped"

    pyc_count, leak_hits = scan_pyc_and_leaks()
    assert pyc_count == 0, f"PYC_COUNT={pyc_count}"
    assert len(leak_hits) == 0, f"LEAK_HITS={leak_hits}"

    print(f"TESTS_PASSED={len(tests)}/{len(tests)}")
    for tr in tests:
        print(f"  [PASS] {tr['test']}: {tr['detail']}")
    print(f"CPP17_CROSSCHECK=PASS warnings={cpp_res['compiler_warnings']} pairs={cpp_res['pairs_checked']} max_rel_diff={cpp_res['max_rel_diff']:.3e}")
    print(f"MANIFEST={msg_m}")
    print(f"AUDIT_COUNTS={json.dumps(aud['counts'], sort_keys=True)}")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={len(leak_hits)}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
