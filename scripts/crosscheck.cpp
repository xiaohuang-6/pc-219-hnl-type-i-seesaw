// Independent zero-warning ISO C++17 cross-check for PC-219.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror scripts/crosscheck.cpp -o scripts/crosscheck_bin
// Verifies core analytical formulas from Theorems 1-5 in IEEE-754 double / long double
// precision, outputting JSON to stdout for scripts/check_all.py comparison.

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using cd = std::complex<long double>;

constexpr long double kPi = 3.14159265358979323846264338327950288L;
constexpr long double kGF = 1.1663787e-5L;
constexpr long double kVew = 246.2196508L;
constexpr long double kMW = 80.3625L;
constexpr long double kMZ = 91.1879L;
constexpr long double kMH = 125.13L;
constexpr long double kAlphaEm0 = 1.0L / 137.035999177L;  // real-photon alpha(0), CODATA 2022/PDG
constexpr long double kHbarGeVs = 6.582119569e-25L;
constexpr long double kMpiPlus = 0.13957039L;
constexpr long double kMe = 0.00051099895069L;
constexpr long double kMmu = 0.1056583755L;
constexpr long double kMtau = 1.77693L;

long double kallen(long double a, long double b, long double c) {
    return a * a + b * b + c * c - 2.0L * (a * b + b * c + c * a);
}

long double shrock_rho(long double mP, long double ml, long double mN) {
    if (mN + ml >= mP) return 0.0L;
    long double xl = (ml / mP) * (ml / mP);
    long double xN = (mN / mP) * (mN / mP);
    long double lam = kallen(1.0L, xl, xN);
    if (lam <= 0.0L) return 0.0L;
    return std::sqrt(lam) * (xl + xN - (xl - xN) * (xl - xN)) / (xl * (1.0L - xl) * (1.0L - xl));
}

long double loop_func_gl(long double m, long double mb) {
    if (m == 0.0L) return 0.0L;
    long double x = (m / mb) * (m / mb);
    if (std::abs(x - 1.0L) < 1e-12L) {
        long double e = x - 1.0L;
        return mb * mb * (1.0L + e) * (1.0L - 0.5L * e + e * e / 3.0L - e * e * e / 4.0L);
    }
    return (m * m * std::log(x)) / (x - 1.0L);
}

long double g_imp(long double x) {
    if (x < 1e-12L) return 0.5L * x;
    if (std::abs(x - 1.0L) < 1e-4L) {
        long double eps = x - 1.0L;
        return 0.25L + 0.15L * eps - 0.05L * eps * eps + (3.0L / 140.0L) * eps * eps * eps;
    }
    long double omx = 1.0L - x;
    return x * (1.0L - 6.0L * x + 3.0L * x * x + 2.0L * x * x * x - 6.0L * x * x * std::log(x))
           / (2.0L * omx * omx * omx * omx);
}

}  // namespace

int main() {
    // T1: Casas-Ibarra n=2 NO_with_SK test point (MN=10 GeV, omega=0.41 + 6.5i, eta=0.73)
    const long double s12 = 0.308L, s13 = 0.02215L, s23 = 0.470L;
    const long double dcp = 212.0L * kPi / 180.0L;
    const long double dm21 = 7.49e-5L, dm31 = 2.513e-3L;
    const long double m2 = std::sqrt(dm21) * 1e-9L;
    const long double m3 = std::sqrt(dm31) * 1e-9L;
    const long double eta = 0.73L;
    const cd omega(0.41L, 6.5L);
    const long double MN = 10.0L;

    const long double c12 = std::sqrt(1.0L - s12), st12 = std::sqrt(s12);
    const long double c13 = std::sqrt(1.0L - s13), st13 = std::sqrt(s13);
    const long double c23 = std::sqrt(1.0L - s23), st23 = std::sqrt(s23);
    const cd eid = std::exp(cd(0.0L, dcp));
    const cd emid = std::exp(cd(0.0L, -dcp));
    const cd p3 = std::exp(cd(0.0L, eta));

    cd U[3][2] = {
        {st12 * c13, st13 * emid * p3},
        {c12 * c23 - st12 * st23 * st13 * eid, st23 * c13 * p3},
        {-c12 * st23 - st12 * c23 * st13 * eid, c23 * c13 * p3},
    };
    const cd cw = std::cos(omega), sw = std::sin(omega);
    const long double sm2 = std::sqrt(m2), sm3 = std::sqrt(m3);
    const long double inv_sMN = 1.0L / std::sqrt(MN);

    long double U2a[3] = {0.0L, 0.0L, 0.0L};
    cd rec[3][3] = {};
    cd tgt[3][3] = {};
    for (int a = 0; a < 3; ++a) {
        cd t1 = cd(0.0L, 1.0L) * inv_sMN * (sm2 * U[a][0] * cw - sm3 * U[a][1] * sw);
        cd t2 = cd(0.0L, 1.0L) * inv_sMN * (sm2 * U[a][0] * sw + sm3 * U[a][1] * cw);
        U2a[a] = std::norm(t1) + std::norm(t2);
        for (int b = 0; b < 3; ++b) {
            cd b1 = cd(0.0L, 1.0L) * inv_sMN * (sm2 * U[b][0] * cw - sm3 * U[b][1] * sw);
            cd b2 = cd(0.0L, 1.0L) * inv_sMN * (sm2 * U[b][0] * sw + sm3 * U[b][1] * cw);
            rec[a][b] = -MN * (t1 * b1 + t2 * b2);
            tgt[a][b] = m2 * U[a][0] * U[b][0] + m3 * U[a][1] * U[b][1];
        }
    }
    long double max_rec = 0.0L, max_tgt = 0.0L;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            max_rec = std::max(max_rec, std::abs(rec[a][b] - tgt[a][b]));
            max_tgt = std::max(max_tgt, std::abs(tgt[a][b]));
        }
    }
    const long double U2_tot = U2a[0] + U2a[1] + U2a[2];
    const long double f_e = U2a[0] / U2_tot, f_mu = U2a[1] / U2_tot, f_tau = U2a[2] / U2_tot;

    // T2: Universal 1-loop fractional shift at M_N = 10 GeV
    const long double frac_1L_10 =
        (3.0L * loop_func_gl(10.0L, kMZ) + loop_func_gl(10.0L, kMH)) / (16.0L * kPi * kPi * kVew * kVew);

    // T3: Shrock rho(pi -> e N) at M_N = 80 MeV & high-mass W/Z/H at 10 TeV
    const long double rho_pi_e_80 = shrock_rho(kMpiPlus, kMe, 0.080L);
    const long double M_ew = 10000.0L;
    const long double xW = (kMW / M_ew) * (kMW / M_ew);
    const long double xZ = (kMZ / M_ew) * (kMZ / M_ew);
    const long double xH = (kMH / M_ew) * (kMH / M_ew);
    const long double pref_ew = 2.0L * kGF * M_ew * M_ew * M_ew / (8.0L * kPi * std::sqrt(2.0L));
    const long double wW = pref_ew * (1.0L - xW) * (1.0L - xW) * (1.0L + 2.0L * xW);
    const long double wZ = 0.5L * pref_ew * (1.0L - xZ) * (1.0L - xZ) * (1.0L + 2.0L * xZ);
    const long double wH = 0.5L * pref_ew * (1.0L - xH) * (1.0L - xH);

    // T4: 0nu2beta suppression factor at M_N = 0.1 GeV, Lambda = 0.159 GeV
    const long double M_bb = 0.1L, Lam_bb = 0.159L;
    const long double supp_0p1 = (M_bb * M_bb) / (Lam_bb * Lam_bb + M_bb * M_bb);

    // T5: MEG II 2025 mu -> e gamma bound at M_N = 100 GeV and M_N = 1000 GeV
    const long double br_meg2 = 1.5e-13L;
    const long double g100 = g_imp((100.0L / kMW) * (100.0L / kMW));
    const long double g1000 = g_imp((1000.0L / kMW) * (1000.0L / kMW));
    const long double lfv_100 = std::sqrt(br_meg2 * 8.0L * kPi / (3.0L * kAlphaEm0)) / g100;
    const long double lfv_1000 = std::sqrt(br_meg2 * 8.0L * kPi / (3.0L * kAlphaEm0)) / g1000;

    // Suppress unused constants warning cleanly by referencing tau mass in simple check
    const bool sanity_m = (kMtau > kMmu) && (kHbarGeVs > 0.0L);

    std::cout << std::setprecision(16) << "{\n"
              << "  \"t1_ci_rel_err\": " << static_cast<double>(max_rec / max_tgt) << ",\n"
              << "  \"t1_U2_total\": " << static_cast<double>(U2_tot) << ",\n"
              << "  \"t1_f_e\": " << static_cast<double>(f_e) << ",\n"
              << "  \"t1_f_mu\": " << static_cast<double>(f_mu) << ",\n"
              << "  \"t1_f_tau\": " << static_cast<double>(f_tau) << ",\n"
              << "  \"t2_frac_1L_10GeV\": " << static_cast<double>(frac_1L_10) << ",\n"
              << "  \"t3_rho_pi_e_80MeV\": " << static_cast<double>(rho_pi_e_80) << ",\n"
              << "  \"t3_Z_over_W_10TeV\": " << static_cast<double>(wZ / wW) << ",\n"
              << "  \"t3_H_over_W_10TeV\": " << static_cast<double>(wH / wW) << ",\n"
              << "  \"t4_suppression_0p1GeV\": " << static_cast<double>(supp_0p1) << ",\n"
              << "  \"t5_g_IMP_100GeV\": " << static_cast<double>(g100) << ",\n"
              << "  \"t5_lfv_bound_100GeV\": " << static_cast<double>(lfv_100) << ",\n"
              << "  \"t5_lfv_bound_1000GeV\": " << static_cast<double>(lfv_1000) << ",\n"
              << "  \"sanity_ok\": " << (sanity_m ? "true" : "false") << "\n"
              << "}\n";
    return 0;
}
