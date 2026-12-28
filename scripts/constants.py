"""Centralized physical constants and neutrino-oscillation parameters for PC-219.

Every value in this module is pinned to a published primary source recorded in
data/audit_literature.json. Provisional fields are explicitly verified against
extracted primary-source PDF texts before final Slurm production runs.
"""

from mpmath import mp

# Fundamental electroweak / Fermi constants (PDG 2024/2026) — verify vs rpp2026 PDFs
GF_GEV2 = "1.1663787e-5"       # G_F [GeV^-2], PDG exact recommended
V_EW_GEV = "246.2196508"       # v = (sqrt(2) G_F)^(-1/2) [GeV], derived
M_W_GEV = "80.3625"            # M_W [GeV], PDG 2026 (80.3625 +/- 0.0077 GeV)
GAMMA_W_GEV = "2.14"           # Gamma_W [GeV], PDG 2026 (2.14 +/- 0.05 GeV)
M_Z_GEV = "91.1879"            # M_Z [GeV], PDG 2026 (91.1879 +/- 0.0020 GeV)
GAMMA_Z_GEV = "2.4955"         # Gamma_Z [GeV], PDG 2026 (2.4955 +/- 0.0023 GeV)
M_H_GEV = "125.13"             # M_H [GeV], PDG 2026 (125.13 +/- 0.11 GeV)
SIN2_THETA_W = "0.23129"       # sin^2(theta_W) MS-bar at M_Z, PDG 2024/2026
ALPHA_S_MZ = "0.1180"          # alpha_s(M_Z), PDG 2024/2026
ALPHA_EM_0_INV = "137.035999177"  # 1/alpha(0) real-photon fine-structure constant (CODATA 2022/PDG; cf. 137.035999180(10) in 2306.01040v1 Eq. 8)
ALPHA_EM_MZ_INV = "127.930"      # 1/alpha_em(M_Z) MS-bar, PDG 2024/2026 (EW scale only; NOT for real-photon mu->e gamma)
HBAR_C_GEV_CM = "1.973269804e-14"  # hbar*c [GeV cm] (exact SI)
HBAR_GEV_S = "6.582119569e-25"     # hbar [GeV s] (exact SI)

# Charged-lepton masses [GeV] (PDG 2026 / CODATA 2022)
M_E_GEV = "0.00051099895069"
M_MU_GEV = "0.1056583755"
M_TAU_GEV = "1.77693"

# Meson masses [GeV] and decay constants [GeV] (PDG / Bondarenko et al. 1805.08567)
M_PI_PLUS_GEV = "0.13957039"
M_PI0_GEV = "0.1349768"
M_K_PLUS_GEV = "0.493677"
M_ETA_GEV = "0.547862"
M_ETAP_GEV = "0.95778"
M_RHO_GEV = "0.77526"
M_OMEGA_GEV = "0.78266"
M_PHI_GEV = "1.019461"
M_DS_GEV = "1.96835"
M_D_PLUS_GEV = "1.86966"
M_B_PLUS_GEV = "5.27934"

# Decay constants pinned to Bondarenko et al. arXiv:1805.08567 Tables 8 and 9
F_PI_GEV = "0.1302"            # Charged/neutral pion f_pi [GeV] (Table 8)
F_K_GEV = "0.1556"             # Charged kaon f_K+ [GeV] (Table 8)
F_DS_GEV = "0.249"             # D_s decay constant f_Ds [GeV] (Table 8)
F_D_GEV = "0.212"              # D+ decay constant f_D+ [GeV] (Table 8)
F_ETA_GEV = "0.0817"           # Effective eta decay constant [GeV] (Table 8: 81.7 MeV)
F_ETAP_GEV = "-0.0947"         # Effective eta' decay constant [GeV] (Table 8: -94.7 MeV)
G_RHO_GEV2 = "0.162"           # g_rho [GeV^2] (Table 9: 0.162 GeV^2)
G_OMEGA_GEV2 = "0.153"         # g_omega [GeV^2] (Table 9: 0.153 GeV^2)
G_PHI_GEV2 = "0.234"           # g_phi [GeV^2] (Table 9: 0.234 GeV^2)

# CKM magnitudes (PDG)
V_UD = "0.97367"
V_US = "0.22431"
V_CD = "0.221"
V_CS = "0.975"
V_UB = "0.00382"

# Quark pole/MS-bar threshold masses [GeV]
M_U_GEV = "0.00216"
M_D_GEV = "0.00470"
M_S_GEV = "0.0935"
M_C_GEV = "1.273"
M_B_GEV = "4.183"
M_T_GEV = "172.57"

# NuFIT 6.0 (arXiv:2410.05380, JHEP 12 (2024) 216) — IC24 with SK atmospheric data (TByes)
# AND without SK (TBoff). Verified against work/txt/nufit_v60_tbl.txt once extracted!
NUFIT_60_WITH_SK = {
    "label": "NuFIT 6.0 (2024) IC24 with SK",
    "NO": {
        "s12_bf": "0.308", "s12_3s": ("0.275", "0.345"),
        "s13_bf": "0.02215", "s13_3s": ("0.02030", "0.02388"),
        "s23_bf": "0.470", "s23_3s": ("0.435", "0.585"),
        "dcp_deg_bf": "212", "dcp_deg_3s": ("124", "364"),
        "dm21_bf": "7.49e-5", "dm21_3s": ("6.92e-5", "8.05e-5"),
        "dm3l_bf": "2.513e-3", "dm3l_3s": ("2.451e-3", "2.578e-3"),
    },
    "IO": {
        "s12_bf": "0.308", "s12_3s": ("0.275", "0.345"),
        "s13_bf": "0.02231", "s13_3s": ("0.02060", "0.02409"),
        "s23_bf": "0.550", "s23_3s": ("0.440", "0.584"),
        "dcp_deg_bf": "274", "dcp_deg_3s": ("201", "335"),
        "dm21_bf": "7.49e-5", "dm21_3s": ("6.92e-5", "8.05e-5"),
        "dm3l_bf": "-2.484e-3", "dm3l_3s": ("-2.547e-3", "-2.421e-3"),
    },
}

NUFIT_60_NO_SK = {
    "label": "NuFIT 6.0 (2024) IC19 no SK",
    "NO": {
        "s12_bf": "0.307", "s12_3s": ("0.275", "0.345"),
        "s13_bf": "0.02195", "s13_3s": ("0.02023", "0.02376"),
        "s23_bf": "0.561", "s23_3s": ("0.430", "0.596"),
        "dcp_deg_bf": "177", "dcp_deg_3s": ("96", "422"),
        "dm21_bf": "7.49e-5", "dm21_3s": ("6.92e-5", "8.05e-5"),
        "dm3l_bf": "2.534e-3", "dm3l_3s": ("2.463e-3", "2.606e-3"),
    },
    "IO": {
        "s12_bf": "0.308", "s12_3s": ("0.275", "0.345"),
        "s13_bf": "0.02224", "s13_3s": ("0.02053", "0.02397"),
        "s23_bf": "0.562", "s23_3s": ("0.437", "0.597"),
        "dcp_deg_bf": "285", "dcp_deg_3s": ("201", "348"),
        "dm21_bf": "7.49e-5", "dm21_3s": ("6.92e-5", "8.05e-5"),
        "dm3l_bf": "-2.510e-3", "dm3l_3s": ("-2.584e-3", "-2.438e-3"),
    },
}

# NuFIT 6.1 (Nov 2025, v61.tbl-parameters.pdf) — IC24 with SK atmospheric data
NUFIT_61_WITH_SK = {
    "label": "NuFIT 6.1 (2025) IC24 with SK",
    "NO": {
        "s12_bf": "0.3088", "s12_3s": ("0.2893", "0.3295"),
        "s13_bf": "0.02248", "s13_3s": ("0.02064", "0.02418"),
        "s23_bf": "0.470", "s23_3s": ("0.435", "0.584"),
        "dcp_deg_bf": "212", "dcp_deg_3s": ("125", "365"),
        "dm21_bf": "7.537e-5", "dm21_3s": ("7.236e-5", "7.823e-5"),
        "dm3l_bf": "2.511e-3", "dm3l_3s": ("2.451e-3", "2.578e-3"),
    },
    "IO": {
        "s12_bf": "0.3088", "s12_3s": ("0.2893", "0.3295"),
        "s13_bf": "0.02262", "s13_3s": ("0.02093", "0.02441"),
        "s23_bf": "0.550", "s23_3s": ("0.439", "0.584"),
        "dcp_deg_bf": "274", "dcp_deg_3s": ("203", "335"),
        "dm21_bf": "7.537e-5", "dm21_3s": ("7.236e-5", "7.822e-5"),
        "dm3l_bf": "-2.484e-3", "dm3l_3s": ("-2.547e-3", "-2.421e-3"),
    },
}

# Cosmology / EW sphaleron / BBN constants (to cross-check vs PDFs)
M_PL_REDUCED_GEV = "2.435e18"      # M_Pl / sqrt(8 pi)
M_PL_GEV = "1.22089e19"            # Planck mass
G_STAR_SM = "106.75"               # Relativistic dof at T > m_t
T_EW_SPHAL_GEV = "131.7"           # D'Onofrio-Rummukainen-Tranberg (2014) sphaleron freeze-out
Y_B_OBS = "8.7e-11"                # Observed baryon-to-entropy ratio Y_B = n_B / s

# Experimental scalar limits (to cross-check vs PDFs)
BR_MU_E_GAMMA_MEG2_2025 = "1.5e-13"   # arXiv:2504.15711 (90% CL)
BR_MU_E_GAMMA_MEG2_2023 = "3.1e-13"   # arXiv:2310.12614 (90% CL)
MBB_KLZ_2024_EV = ("0.028", "0.122")  # arXiv:2406.11438v2 (placeholder — verify exact printed!)


def mpf_const(s: str):
    return mp.mpf(s)
