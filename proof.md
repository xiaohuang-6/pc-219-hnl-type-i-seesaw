# PC-219: Heavy Neutral Leptons in the Type-I Neutrino Seesaw

**Scope: Partial result** toward Physics Commons problem **PC-219** (`PC-000219`). Whether Majorana heavy neutral leptons (HNLs) exist in nature and generate light neutrino masses at laboratory-reachable scales remains **open**: no direct HNL signal has been observed, and laboratory/cosmological exclusions close the parameter space only under explicit assumptions (standard thermal history, minimal $3+n_s$ field content with no invisible/secret decays, and $n_s = 2$ or $3$).

This document presents five reproducible analytical/numerical theorems (`SymPy 1.14.0`, 80/120-dps `mpmath 1.4.1`, 80-dps `python-flint 0.9.0` Arb interval branch-and-bound, `SciPy 1.18.1` stiff `Radau` QKE solver, and an independent zero-warning ISO C++17 cross-check) together with a primary-source printed-PDF audit covering all three card sources (`Shrock, Phys. Rev. D 24, 1232 (1981)`, `Drewes et al., arXiv:1609.09069v2`, `Abdullahi et al., arXiv:2203.08039v1`) plus PDG 2026, NuFIT 6.0 & 6.1, Grimus–Lavoura, Casas–Ibarra, Moffat–Pascoli–Weiland, Bondarenko et al., Boyarsky et al., Sabti et al., Asaka–Eijima–Ishida, Bolton–Deppisch–Bhupal Dev, Klarić–Shaposhnikov–Timiryasov, Blennow et al., KamLAND-Zen, MEG II, PIENU, NA62, T2K, CMS, ATLAS, and SHiP.

---

## 0. Conventions and Verified Physical Inputs

We use the Standard Model electroweak parameters from the PDG 2026 summary table (`rpp2026-sum-gauge-higgs-bosons.pdf`, `rpp2026-sum-leptons.pdf`):

- $m_W = 80.3625 \pm 0.0077\,\mathrm{GeV}$, $m_Z = 91.1879 \pm 0.0020\,\mathrm{GeV}$, $m_H = 125.13 \pm 0.11\,\mathrm{GeV}$,
- $G_F = 1.1663787\times 10^{-5}\,\mathrm{GeV}^{-2}$, $v = (\sqrt{2}\,G_F)^{-1/2} = 246.2196508\,\mathrm{GeV}$,
- $\sin^2\theta_W = 0.23129$, $\alpha_s(m_Z) = 0.1180$, $\alpha_{\mathrm{em}}^{-1}(m_Z) = 127.930$,
- $m_e = 0.51099895069\,\mathrm{MeV}$, $m_\mu = 105.6583755\,\mathrm{MeV}$, $m_\tau = 1776.93\,\mathrm{MeV}$.

Neutrino oscillation parameters are taken verbatim from `nufit_v60_tbl.pdf` (**NuFIT 6.0**, `arXiv:2410.05380`, `IC24` with SK and `IC19` without SK) and compared against `nufit_v61_tbl.pdf` (**NuFIT 6.1**, November 2025, `IC24` with SK). Meson decay constants are taken verbatim from Bondarenko et al. (`arXiv:1805.08567`, Tables 8 and 9): $f_\pi = 130.2\,\mathrm{MeV}$, $f_{K^+} = 155.6\,\mathrm{MeV}$, $f_\eta = 81.7\,\mathrm{MeV}$, $f_{\eta'} = -94.7\,\mathrm{MeV}$, $g_\rho = 0.162\,\mathrm{GeV}^2$, $g_\omega = 0.153\,\mathrm{GeV}^2$ ($\kappa_\omega = \frac{4}{3}\sin^2\theta_W$), and $g_\phi = 0.234\,\mathrm{GeV}^2$ ($\kappa_\phi = \frac{4}{3}\sin^2\theta_W - 1$).

In the seesaw Lagrangian $\mathcal{L} \supset -\frac{1}{2}\begin{pmatrix}\overline{\nu_L} & \overline{N_R^c}\end{pmatrix}\begin{pmatrix}0 & m_D \\ m_D^T & M_R\end{pmatrix}\begin{pmatrix}\nu_L^c \\ N_R\end{pmatrix} + \mathrm{h.c.}$, with $M_R = \mathrm{diag}(M_1, \dots, M_n)$ ($M_I > 0$), block diagonalization yields $m_\nu^{\mathrm{tree}} = -m_D M_R^{-1} m_D^T = U_\nu \hat{m}_\nu U_\nu^T$ and active–sterile mixing $\theta = m_D M_R^{-1}$, with $U_\alpha^2 \equiv \sum_{I=1}^n |\theta_{\alpha I}|^2$ and $U^2 \equiv \sum_\alpha U_\alpha^2$. (Switching to the conjugated convention $U_\nu^* \hat{m}_\nu U_\nu^\dagger$ of Casas–Ibarra `hep-ph/0103065` Eq. (13) or Drewes et al. `arXiv:1609.09069v2` Eqs. (2.2)–(2.7) simply maps $\delta_{\mathrm{CP}}\to -\delta_{\mathrm{CP}}$, $\eta\to -\eta$, leaving all flavor-ratio domains invariant.)

---

## 1. Theorem 1 — Exact Casas–Ibarra ($n=2,3$), Sharp Mixing Floor, Certified Flavor-Ratio Triangle, and $n=3$ Null-Vertex Octant Theorem

Reproduced by `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` (80-dps `python-flint` Arb + 80/120-dps `mpmath` + `SymPy`).

### 1.1 Exact Algebraic Identities (SymPy-proven)

For $n=2$ ($m_{\min}=0$, active indices $(a,b)=(2,3)$ for NO and $(1,2)$ for IO, $\zeta = \pm 1$, $\omega = x + i y \in \mathbb{C}$), the Casas–Ibarra matrix $m_D = i U_\nu \hat{m}_\nu^{1/2} R \hat{M}_R^{1/2}$ with $2\times 2$ active block $R_2 = \begin{pmatrix}\cos\omega & \zeta\sin\omega \\ -\sin\omega & \zeta\cos\omega\end{pmatrix}$ satisfies $R_2 R_2^T = R_2^T R_2 = \mathbf{1}_2$ and $-m_D \hat{M}_R^{-1} m_D^T = U_\nu \hat{m}_\nu U_\nu^T$ identically.

1. **Degenerate limit ($M_1 = M_2 = M_N$).** Expanding $|\theta_{\alpha 1}|^2 + |\theta_{\alpha 2}|^2$ gives identically:
   $$U_\alpha^2 = \frac{1}{M_N}\Big[\big(m_a |U_{\alpha a}|^2 + m_b |U_{\alpha b}|^2\big)\cosh(2y) - 2\sqrt{m_a m_b}\,\mathrm{Im}(U_{\alpha a} U_{\alpha b}^*)\sinh(2y)\Big].$$
   The real part $x = \mathrm{Re}\,\omega$ drops out identically ($\partial U_\alpha^2 / \partial x = 0$), and unitarity ($\sum_\alpha U_{\alpha a} U_{\alpha b}^* = 0$) cancels the $\sinh(2y)$ term in the sum:
   $$U^2 = \frac{m_a + m_b}{M_N}\cosh(2y) \ge \frac{m_a + m_b}{M_N}.$$
   The flavor ratios $f_\alpha \equiv U_\alpha^2 / U^2$ on the 2-simplex $\Delta_2$ are strictly linear in $\tanh(2y)\in(-1,+1)$:
   $$f_\alpha(y,\eta) = \frac{m_a |U_{\alpha a}|^2 + m_b |U_{\alpha b}|^2}{m_a + m_b} - \frac{2\sqrt{m_a m_b}\,\mathrm{Im}(U_{\alpha a} U_{\alpha b}^*)}{m_a + m_b}\tanh(2y).$$
   As $y \to +\infty$, $f_\alpha \to \big|\sqrt{m_a}\,U_{\alpha a} - i\sqrt{m_b}\,U_{\alpha b}\big|^2 / (m_a + m_b)$, where $\eta = (\alpha_{31}-\alpha_{21})/2$ (NO) or $\alpha_{21}/2$ (IO). Maximizing/minimizing over $\eta$ yields the exact envelope for fixed oscillation angles:
   $$\frac{\big(\sqrt{m_a}|U_{\alpha a}| - \sqrt{m_b}|U_{\alpha b}|\big)^2}{m_a + m_b} \le f_\alpha \le \frac{\big(\sqrt{m_a}|U_{\alpha a}| + \sqrt{m_b}|U_{\alpha b}|\big)^2}{m_a + m_b}.$$

2. **Non-degenerate sharp lower bound ($M_1 \le M_2$, $m_a \le m_b$).** Cross terms still cancel by PMNS orthogonality, yielding:
   $$U^2 = \frac{m_a+m_b}{2}\left(\frac{1}{M_1}+\frac{1}{M_2}\right)\cosh(2y) + \frac{m_a-m_b}{2}\left(\frac{1}{M_1}-\frac{1}{M_2}\right)\cos(2x).$$
   Because $(m_a - m_b)(M_1^{-1} - M_2^{-1}) \le 0$, the exact global minimum occurs at $y=0$, $\cos(2x)=+1$:
   $$U^2_{\min} = \frac{m_a}{M_1} + \frac{m_b}{M_2},$$
   strictly sharper than $(m_a+m_b)/M_2$ and separated from the swapped configuration ($y=0$, $x=\pi/2$) by $(m_b - m_a)(M_2 - M_1)/(M_1 M_2)$.

3. **Numerical 80-dps verification.** For NO (`IC24` with SK), $\sum m_i = 0.0587843100473446501\,\mathrm{eV}$ ($U^2 M_N \ge 5.87843\times 10^{-11}\,\mathrm{GeV}$); for IO, $\sum m_i = 0.0989223266465965448\,\mathrm{eV}$ ($U^2 M_N \ge 9.89223\times 10^{-11}\,\mathrm{GeV}$). Explicit $n=2$ Casas–Ibarra reconstruction at $M_N = 10\,\mathrm{GeV}$, $\omega = 0.41 + 6.5i$, $\eta = 0.73$ matches to relative error $\le 6.72\times 10^{-76}$ across all six NuFIT datasets.

### 1.2 Certified 80-dps `python-flint` Arb Flavor-Ratio Triangle Bounds ($n=2$, $M_1=M_2$)

Using priority-queue branch-and-bound in 80-dps `python-flint 0.9.0` Arb interval arithmetic (outer enclosures guaranteed to contain the true global extrema across the full $3\sigma$ parameter boxes, including $\delta_{\mathrm{CP}}$ endpoint handling for NO):

| Dataset ($3\sigma$ with $\delta_{\mathrm{CP}}$) | $f_e$ range | $f_\mu$ range | $f_\tau$ range |
|---|---|---|---|
| **NO — NuFIT 6.0 `IC24` (with SK)** | $[0.0025797,\; 0.136569]$ | $[0.107534,\; 0.873165]$ | $[0.096142,\; 0.859592]$ |
| NO — NuFIT 6.0 `IC19` (no SK) | $[0.002565,\; 0.136149]$ | $[0.104953,\; 0.880160]$ | $[0.090373,\; 0.862773]$ |
| **NO — NuFIT 6.1 (Nov 2025, with SK)** | $[0.003244,\; 0.132529]$ | $[0.110176,\; 0.868504]$ | $[0.099248,\; 0.855446]$ |
| **IO — NuFIT 6.0 `IC24` (with SK)** | $[0.022760,\; 0.954249]$ | $[0.0,\; 0.572681]$ | $[0.0,\; 0.596029]$ |
| IO — NuFIT 6.0 `IC19` (no SK) | $[0.022771,\; 0.954333]$ | $[0.0,\; 0.576214]$ | $[0.0,\; 0.608359]$ |
| **IO — NuFIT 6.1 (Nov 2025, with SK)** | $[0.027873,\; 0.948545]$ | $[0.0,\; 0.572270]$ | **$[9.778\times 10^{-5},\; 0.594413]$** |

**Key finding (NuFIT 6.0 $\to$ 6.1 shift):** Tightening $\sin^2\theta_{12}$ to $[0.2893, 0.3295]$ in NuFIT 6.1 (Nov 2025) raises the NO $f_e^{\min}$ floor by $+25.8\%$ ($0.00258 \to 0.00324$), raises IO $f_e^{\min}$ by $+22.5\%$ ($0.02276 \to 0.02787$), and **lifts IO $f_\tau^{\min}$ strictly above zero** (certified Arb enclosure $[9.7782549\times 10^{-5},\; 1.4558539\times 10^{-4}]$). For free $\delta_{\mathrm{CP}}\in[0,2\pi)$ under NuFIT 6.0 `IC24`, $f_e$ is strictly unchanged (independent of $\delta_{\mathrm{CP}}$) and IO $f_\mu^{\max}, f_\tau^{\max}$ widen slightly to $0.573660, 0.596719$.

### 1.3 Corollary 1b — Exact $n=3$ Null-Vertex Octant Theorem

For $n=3$ degenerate HNLs ($M_1=M_2=M_3=M_N$) at arbitrarily large $U^2$, achieving a pure-flavor quasi-Dirac vertex ($f_\alpha \to 1$) via an exact $SO(3,\mathbb{C})$ null vector $r_1 = v/\epsilon + \epsilon w$, $r_2 = i(v/\epsilon - \epsilon w)$, $r_3 = r_1\times r_2$ with $v = \hat{m}_\nu^{-1/2} U^\dagger e_\alpha$ requires $v^T v = (m_\nu^{-1})_{\alpha\alpha} = 0$, i.e., that the three lengths $L_i(\alpha) = |U_{\alpha i}|^2 / m_i$ satisfy the triangle inequality. Constructing explicit 120-dps witnesses at $M_N = 10\,\mathrm{GeV}$, $\epsilon = 10^{-5}$ (with $R^T R = \mathbf{1}_3$ and Casas–Ibarra reconstruction verified to $< 10^{-60}$):

- **NO (NuFIT 6.0 `IC24` best fit):**
  - $\alpha = e$: **Strictly forbidden for all $m_1 > 0$**, because $|U_{e1}|^2 = 0.6766722 > 1/2$ and $1/m_1 > 1/m_2 > 1/m_3$; the relative excess $(L_1 - L_2 - L_3)/L_1$ stays $\ge 0.52218015$ even at $m_1 = 10\,\mathrm{eV}$.
  - $\alpha = \mu$: **Feasible** (witness at $m_1 = 0.002\,\mathrm{eV}$: $f = [1.34\times 10^{-22},\; 1.0,\; 1.37\times 10^{-21}]$).
  - $\alpha = \tau$: **Feasible** (witness at $m_1 = 0.01\,\mathrm{eV}$: $f = [8.95\times 10^{-23},\; 1.21\times 10^{-21},\; 1.0]$).
- **IO (NuFIT 6.0 `IC24` best fit, upper octant $\sin^2\theta_{23} = 0.550$):**
  - $\alpha = e$: **Feasible** (witness at $m_3 = 0.0015\,\mathrm{eV}$: $f = [1.0,\; 6.24\times 10^{-22},\; 1.27\times 10^{-21}]$).
  - $\alpha = \mu$: **Strictly forbidden for all $m_3 > 0$** at the best-fit upper octant because $|U_{\mu 3}|^2 = s_{23}^2 c_{13}^2 = 0.5377295 > 1/2$ and $1/m_3 > 1/m_1 > 1/m_2$; the relative excess $(L_3 - L_1 - L_2)/L_3$ stays $\ge 0.14033949$ even at $m_3 = 10\,\mathrm{eV}$. (It becomes feasible only for $\sin^2\theta_{23} \le (2 c_{13}^2)^{-1} \approx 0.5114$, where $\tau$ flips to forbidden once $c_{23}^2 c_{13}^2 > 1/2$.)
  - $\alpha = \tau$: **Feasible** (witness at $m_3 = 0.08\,\mathrm{eV}$: $f = [3.73\times 10^{-21},\; 9.40\times 10^{-22},\; 1.0]$).

---

## 2. Theorem 2 — $U(1)_{B-\bar{L}}$ Radiative Stability and Exact 1-Loop Grimus–Lavoura Correction

Reproduced by `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json` (80-dps `mpmath` + `SymPy`).

### 2.1 Inverse vs Linear Seesaw in the $3+2$ $U(1)_{B-\bar{L}}$ Basis

Assigning $L(\ell_\alpha) = +1$, $L(N_1) = +1$, $L(N_2) = -1$ with $m_D = (m_{D1}, \epsilon\, m_{D2})$ and $M_R = \begin{pmatrix}\mu_1 & M \\ M & \mu_2\end{pmatrix}$ gives identically (SymPy-proven):
$$m_\nu^{\mathrm{tree}} = \frac{\mu_2\, m_{D1} m_{D1}^T - \epsilon M(m_{D1} m_{D2}^T + m_{D2} m_{D1}^T) + \epsilon^2 \mu_1\, m_{D2} m_{D2}^T}{M^2 - \mu_1\mu_2}.$$
- **Exact $U(1)_{B-\bar{L}}$ limit** ($\mu_1 = \mu_2 = \epsilon = 0$): $m_\nu^{\mathrm{tree}} = 0$ identically for arbitrarily large mixing $\theta_1 = m_{D1}/M$ (and $\delta m_\nu^{\mathrm{1L}} = 0$ identically in the Takagi mass basis $N_\pm = (N_1 \pm i N_2)/\sqrt{2}$, consistent with the Moffat–Pascoli–Weiland `arXiv:1712.07611` equivalence theorem).
- **Pure inverse seesaw in $3+2$** ($\epsilon = \mu_1 = 0, \mu_2 \neq 0$): strictly **rank 1** (insufficient to fit both $\Delta m_{21}^2$ and $\Delta m_{31}^2$; requires at least two quasi-Dirac pairs, $n\ge 4$).
- **Pure linear seesaw in $3+2$** ($\mu_1 = \mu_2 = 0, \epsilon \neq 0$): **rank 2**, matching both solar and atmospheric splittings with $m_{\min} = 0$.
- For $|\mu_s| < 2M$ in the ISS mass matrix, the physical Majorana masses satisfy $M_+ M_- = M^2$ and $M_+ - M_- = |\mu_s|$ identically.

### 2.2 Exact Finite, Gauge-Independent 1-Loop Correction $\delta m_\nu^{\mathrm{1L}}$

Following Grimus & Lavoura (`hep-ph/0207229v2`, Eqs. (2), (14), (48)–(49), (52)–(53)), we verify symbolically in general $R_\xi$ gauge that (i) longitudinal $Z$ and neutral Goldstone $G^0$ $\xi_Z$-poles cancel identically via $\mathcal{U}_L^* \hat{m}\mathcal{U}_L^\dagger = 0$, (ii) the $A_0(\hat{m}^2)/m_Z^2$ tadpole-like piece cancels identically between $Z+G^0$ and the Higgs $H$, and (iii) in the single-Higgs SM ($\Delta_H = \sqrt{2}\,M_D/v$, $g^2/(64\pi^2 m_W^2) = 1/(16\pi^2 v^2)$), both terms share the exact prefactor $(16\pi^2 v^2)^{-1}$:
$$\delta m_\nu^{\mathrm{1L}} = \frac{1}{16\pi^2 v^2}\sum_{I=1}^n \theta_{\alpha I} M_I \theta_{\beta I}\big[3 F(M_I, m_Z) + F(M_I, m_H)\big], \qquad F(M, m_B) \equiv \frac{M^2 \ln(M^2/m_B^2)}{M^2/m_B^2 - 1} = \frac{m_B^2\, x\ln x}{x - 1}.$$
For $M_1 = M_2 = M_N$, $\delta m_\nu^{\mathrm{1L}}$ is strictly proportional to $m_\nu^{\mathrm{tree}}$ with fractional shift `0.0001933432104` at $M_N = 10\,\mathrm{GeV}$ (verified to relative error $< 10^{-9}$) and `0.004149675578` at $M_N = 100\,\mathrm{GeV}$. Full 80-dps $5\times 5$ Hermitian eigenvalue checks (`mp.eighe(M^H M)`) versus the tree-level seesaw confirm higher-order $\mathcal{O}(\theta^3 m_D)$ shifts of $2.77\times 10^{-9}\,\mathrm{eV}$ at $M_N = 10\,\mathrm{GeV}, U^2 = 6.47\times 10^{-8}$, whereas breaking mass degeneracy lifts 1-loop dramatically:

| $M_N$ [GeV] | $\Delta M / M_N$ | $U^2$ | $\|\delta m_\nu^{\mathrm{1L}}\|_F / \|m_\nu^{\mathrm{tree}}\|_F$ | Max higher-order tree shift [eV] |
|---|---|---|---|---|
| 10.0 | 0 | $6.474\times 10^{-8}$ | $1.933\times 10^{-4}$ | $2.768\times 10^{-9}$ |
| 10.0 | $10^{-3}$ | $6.474\times 10^{-8}$ | $2.110\times 10^{-3}$ | $2.768\times 10^{-9}$ |
| 10.0 (IO) | $10^{-4}$ | $8.050\times 10^{-7}$ | $1.775\times 10^{-3}$ | $2.021\times 10^{-8}$ |
| 1000.0 | $10^{-2}$ | $3.535\times 10^{-8}$ | **$28.322$** | $1.511\times 10^{-9}$ |

Requiring $\|\delta m_\nu^{\mathrm{1L}}\| \le 0.05\,\mathrm{eV}$ without fine-tuned cancellation against tree-level gives a strict 1-loop naturalness ceiling for unprotected $\Delta M \sim M_N$: $U^2 \le 8.68\times 10^{-3}$ ($0.1\,\mathrm{GeV}$), $1.30\times 10^{-5}$ ($1\,\mathrm{GeV}$), $2.59\times 10^{-8}$ ($10\,\mathrm{GeV}$), $1.20\times 10^{-10}$ ($100\,\mathrm{GeV}$), and $2.57\times 10^{-12}$ ($1\,\mathrm{TeV}$). At $U^2 = 10^{-6}$, naturalness enforces $\Delta M/M_N \le 1.00\times 10^{-2}$ ($10\,\mathrm{GeV}$), $6.02\times 10^{-5}$ ($100\,\mathrm{GeV}$), and $1.81\times 10^{-6}$ ($1\,\mathrm{TeV}$).

---

## 3. Theorem 3 — Shrock Meson Kinematics, Full HNL Widths, and BBN Floor

Reproduced by `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json` (50-dps `mpmath` + `SymPy`).

1. **Shrock helicity factor (first-principles V–A derivation).** For $P^\pm \to \ell^\pm N$ with $x_\ell = m_\ell^2/m_P^2$, $x_N = m_N^2/m_P^2$, SymPy spinor-trace algebra proves $\rho(x_\ell, x_N) = \lambda^{1/2}(1, x_\ell, x_N)\,[x_\ell + x_N - (x_\ell - x_N)^2] / [x_\ell(1-x_\ell)^2]$, with $\rho(x_\ell, 0) = 1$ identically and lifting of chiral suppression reaching $\rho_{\pi\to eN}(80\,\mathrm{MeV}) = 1.105\times 10^4$. (Shrock's 1981 PRD 24, 1232 PDF is paywalled; citation verified via Crossref and ref. [13] of `arXiv:2203.08039v1`.)
2. **Full partial and total widths.** Implementing Bondarenko et al. (`arXiv:1805.08567`, Eqs. (3.5)–(3.9), Tables 3, 8, 9), closed-form 3-body phase-space kernels agree with direct 1D quadrature at $x=0.2$ to $|I_1^{\mathrm{cls}} - I_1^{\mathrm{quad}}| = 1.34\times 10^{-51}$ and $|I_2^{\mathrm{cls}} - I_2^{\mathrm{quad}}| = 6.68\times 10^{-52}$ (explicitly confirming the factor-of-2 convention in Table 3 $C_2$ vs $I_2$). Above $m_H$, two-body EW decays reproduce the Goldstone Equivalence Theorem at $M_N = 10\,\mathrm{TeV}$ ($\Gamma_Z/\Gamma_W = 0.500000$, $\Gamma_H/\Gamma_W = 0.499843$). Majorana total widths equal exactly $2\times$ Dirac total widths across all mass regimes.
3. **BBN lifetime floor ($\tau_N = 0.02\,\mathrm{s}$, Boyarsky et al. `arXiv:2008.00749v2`).** Requiring $\tau_N \le 0.02\,\mathrm{s}$ (for $M_N > m_\pi$) intersects the degenerate $n=2$ seesaw floor at:

| Flavor pattern | NO crossing $M_{\mathrm{BBN}}^{\min}$ [GeV] | IO crossing $M_{\mathrm{BBN}}^{\min}$ [GeV] |
|---|---|---|
| Pure $e$ $(1,0,0)$ | $1.122$ | $0.985$ |
| Pure $\mu$ $(0,1,0)$ | $1.130$ | $0.997$ |
| Pure $\tau$ $(0,0,1)$ | $1.422$ | $1.248$ |
| NO benchmark $(0.06, 0.47, 0.47)$ | $1.221$ | $1.084$ |
| IO benchmark $(0.48, 0.26, 0.26)$ | $1.179$ | $1.034$ |

(At $M_N = 0.20, 0.50, 1.00, 2.00, 10.0\,\mathrm{GeV}$ for pure $e$ Majorana, $U_{\mathrm{BBN}}^2(0.02\,\mathrm{s}) = 1.04\times 10^{-7},\; 1.88\times 10^{-9},\; 9.31\times 10^{-11},\; 2.83\times 10^{-12},\; 6.19\times 10^{-16}$. For Dirac HNLs the required $U^2$ doubles.)

---

## 4. Theorem 4 — $0\nu\beta\beta$ Effective Mass, Sign-Flip Cancellation, and KamLAND-Zen vs Naturalness

Reproduced by `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` (80-dps `mpmath` + `SymPy`).

Using the exact tree-level seesaw identity $\sum_i U_{ei}^2 m_i + \sum_I \theta_{eI}^2 M_I = (\mathcal{M})_{ee} = 0$ and the monopole nuclear kernel $f_\beta(M_I) = \Lambda_\beta^2 / (\Lambda_\beta^2 + M_I^2)$ ($\Lambda_\beta \in [100, 250]\,\mathrm{MeV}$, central $159\,\mathrm{MeV}$):
$$m_{\beta\beta}^{\mathrm{eff}} = \left| -\sum_{I=1}^n \theta_{eI}^2 \frac{M_I^3}{\Lambda_\beta^2 + M_I^2} \right|.$$
- **Degenerate $M_1 = M_2 = M_N$:** $m_{\beta\beta}^{\mathrm{eff}} = |m_{\beta\beta}^{\mathrm{active}}|\, M_N^2 / (\Lambda_\beta^2 + M_N^2)$, suppressing $0\nu\beta\beta$ as $M_N^2/\Lambda_\beta^2$ for $M_N \ll \Lambda_\beta$ (note the inversion of the $\Lambda_\beta$ uncertainty band below $100\,\mathrm{MeV}$: $\Lambda_\beta = 100\,\mathrm{MeV}$ yields a *larger* $m_{\beta\beta}^{\mathrm{eff}}$ than $250\,\mathrm{MeV}$!) and recovering active $n=2$ intervals NO $[1.496, 3.717]\,\mathrm{meV}$ and IO $[18.199, 48.216]\,\mathrm{meV}$ for $M_N \gg \Lambda_\beta$.
- **Exact destructive-interference sign-flip surface ($M_1 \neq M_2$):** Setting $m_{\beta\beta}^{\mathrm{eff}} = 0$ gives an exact closed-form quadratic in $t = \tan\omega$ with roots verified to $m_{\beta\beta}^{\mathrm{eff}} \le 1.06\times 10^{-82}\,\mathrm{eV}$ for $(M_1, M_2) = (0.05, 1.0)$ and $(0.1, 10.0)\,\mathrm{GeV}$ in both NO and IO.
- **KamLAND-Zen complete dataset (`arXiv:2406.11438v2`, $T_{1/2}^{0\nu} > 3.8\times 10^{26}\,\mathrm{yr}$, $28\text{–}122\,\mathrm{meV}$) vs 1-loop naturalness at $U_e^2 = 10^{-6}$:** For a quasi-Dirac pair ($M_{1,2} = M_N \mp \Delta M/2$), linear expansion yields $m_{\beta\beta}^{\mathrm{eff}} \simeq |\theta_{e1}|^2 |\Delta M| M_N^2 (3\Lambda_\beta^2 + M_N^2)/(\Lambda_\beta^2 + M_N^2)^2$. At $M_N = 10\,\mathrm{GeV}$, KamLAND-Zen enforces $\Delta M/M_N \le [5.60\times 10^{-6},\; 2.44\times 10^{-5}]$ (**$\sim 400\times$ tighter** than 1-loop naturalness $1.00\times 10^{-2}$); at $100\,\mathrm{GeV}$, $\le [5.60\times 10^{-7},\; 2.44\times 10^{-6}]$ (**$\sim 25\times$ tighter** than $6.02\times 10^{-5}$).

---

## 5. Theorem 5 — Joint $(M_N, U^2)$ Envelope, LFV, EWPO, ARS QKE, and Open Viable Window

Reproduced by `scripts/prove_theorem_5.py` $\to$ `data/results_t5.json`.

1. **1-loop $\mu \to e\gamma$ (MEG II 2025, `arXiv:2504.15711`).** SymPy verifies the exact GIM-subtracted dipole kernel $G_\gamma(x) = \frac{5}{6} - F_\gamma(x) = x(1 - 6x + 3x^2 + 2x^3 - 6x^2\ln x)/[4(1-x)^4]$ with $g_{\mathrm{IMP}}(x) = 2 G_\gamma(x)$ obeying $g_{\mathrm{IMP}}(0)=0$, $g_{\mathrm{IMP}}(1)=1/4$ (Taylor series $1/4 + \frac{3}{20}\epsilon - \frac{1}{20}\epsilon^2 + \frac{3}{140}\epsilon^3$), and $g_{\mathrm{IMP}}(\infty)=1$. Against $\mathrm{BR}(\mu^+\to e^+\gamma) < 1.5\times 10^{-13}$ (90% C.L., a $\sqrt{3.1/1.5}=1.4376\times$ tightening over `arXiv:2310.12614`), $\sqrt{U_e^2 U_\mu^2} < 3.96\times 10^{-5}$ at $100\,\mathrm{GeV}$, $1.35\times 10^{-5}$ at $1\,\mathrm{TeV}$, and $1.27\times 10^{-5}$ asymptotically.
2. **Global EWPO / non-unitarity bounds (`arXiv:2306.01040v1`).** Verbatim 95% C.L. limits: `G-SS` LFC (Table 6) gives $U_e^2 = 2\eta_{ee} \in [1.62\times 10^{-4},\; 2.8\times 10^{-3}]$, $U_\mu^2 < 2.8\times 10^{-4}$, $U_\tau^2 < 1.78\times 10^{-3}$; `2N-SS` (Table 4) gives NO $\eta_{ee} < 9.4\times 10^{-6}, \eta_{\mu\mu} < 1.3\times 10^{-4}, \eta_{\tau\tau} < 2.1\times 10^{-4}, \mathrm{Tr}\,\eta < 2.9\times 10^{-4}$ and IO $\eta_{ee} < 5.5\times 10^{-4}, \eta_{\mu\mu} < 3.2\times 10^{-5}, \eta_{\tau\tau} < 4.5\times 10^{-5}, \mathrm{Tr}\,\eta < 6.0\times 10^{-4}$.
3. **Momentum-averaged ARS leptogenesis QKE benchmark ($3+2$ seesaw).** Solving the coupled $2\times 2$ helicity density-matrix ODEs (`Radau`, forward $-i[H_{\rm eff}, R]$ evolution for both $N$ and $\bar N$ with conjugate Yukawa $F^*$) for $M_N = 2.0\,\mathrm{GeV}$, $\Delta M/M_N = 10^{-10}$ ($z_{\mathrm{osc}} = 0.2522$) exhibits exact weak-to-strong washout turnover, exact CP-conservation null, and exact CP-odd reversal:

| $U^2$ | $\phi_{\mathrm{CP}}$ [rad] | Washout $K(T_{\mathrm{EW}})$ | Final $Y_B$ |
|---|---|---|---|
| $10^{-11}$ | $+1.0$ | $0.086$ | $+3.217\times 10^{-10}$ |
| $10^{-10}$ | $+1.0$ | $0.856$ | $+2.392\times 10^{-7}$ |
| $10^{-9}$ | $+1.0$ | $8.559$ | $+9.428\times 10^{-6}$ |
| $3\times 10^{-9}$ | $+1.0$ | $25.677$ | $+3.282\times 10^{-6}$ (turnover) |
| $10^{-10}$ | $0.0$ | $0.856$ | $-1.564\times 10^{-28}$ (null control) |
| $10^{-10}$ | $-1.0$ | $0.856$ | $-2.392\times 10^{-7}$ (exact CP flip) |

*(Caveat: single-mode momentum-averaged benchmark illustrating dynamical scaling; full momentum-resolved ARS/resonant windows are taken from `1609.09069v2`, `2008.13771`, and `2103.16545`.)*

4. **Joint viable window area (pure-$e$, $M_N \in [0.1, 100]\,\mathrm{GeV}$).** Combining conservative envelopes pinned to PIENU (`1712.03275v4`), NA62 (`2507.07345v2`, `2005.09575v2`), T2K ND280 (`1902.07598v2`), CHARM/PS191/BEBC & DELPHI (`2203.08039v1`), CMS displaced lepton-jet (`2407.10717v2`), ATLAS prompt $W$ (`2508.20929v2`), and Blennow+ Table 6 EWPO against $\max(\text{seesaw floor}, \text{BBN }0.02\,\mathrm{s})$:
   - **Current open area:** **`12.4327 dex^2`** (NO), **`11.9825 dex^2`** (IO).
   - **Post-SHiP (`arXiv:2504.06692`, ECN3 15 yr):** **`9.5544 dex^2`** (NO) — closes **`23.15%`** of the 3-decade mass window and drives down to $10^{-10}$ near $1.8\,\mathrm{GeV}$ (within $0.49\,\mathrm{dex}$ of the NO seesaw floor and $0.26\,\mathrm{dex}$ of IO).
   - **Post-SHiP + FCC-ee ($Z$-pole DV, `2203.08039v1`):** **`2.4763 dex^2`** (NO) — closes **`80.08%`** of the window and **reaches/crosses the IO seesaw floor** near $18\text{–}32\,\mathrm{GeV}$ (within $0.18\,\mathrm{dex}$ of NO at $17.8\,\mathrm{GeV}$). Above $M_Z$, a $\sim 9.5\,\mathrm{dex}$ gap remains open below the non-unitarity wall.

*(Note: Polygon vertices outside printed abstract/table scalars are explicitly marked `figure_envelope_conservative` in `data/results_t5.json`.)*

---

## 6. Primary-Source Printed-PDF Audit & Independent ISO C++17 Cross-Check

`scripts/audit_literature.py` $\to$ `data/audit_literature.json` contains **zero hardcoded `verified`/`confirmed` booleans**, strictly partitioned into:
- **`checked_by_calculation`: 16 rows** (`13` within tolerance, **`3` live-flagged discrepancies**):
  - `CMS24_HNL3_ctau`, `CMS24_HNL5_ctau`, `CMS24_HNL10_ctau` (`arXiv:2407.10717v2`, p. 11, Majorana): computed `20.60, 84.37, 6.51 mm` vs printed `23, 92, 7 mm` (`7.0–10.4%` agreement, confirming no factor-2 mismatch and flagging the separate `1.6e-5` exponent typo in the figure caption at p. 13/line 516 vs `1.6e-6` in the main text!).
  - **`DGKK17_eq227a_fe_NO` (flagged, rel diff `323.9%`)**: leading $m_{\mathrm{sol}}/m_{\mathrm{atm}}\to 0$ formula Eq. (2.27a) gives `0.02215` vs exact `0.09390`, quantifying why `1609.09069v2` p. 7 explicitly calls Eq. (2.27) a `"(bad) approximation"`.
  - **`BBGR18_eq37_pi0_nu_ratio` (flagged, ratio `2.0`)**: documents the factor-2 convention difference in $\Gamma(N\to \nu\pi^0)$ noted in `1805.08567` Eq. (3.7) relative to earlier works.
  - **`GL02_1loop_shift_100GeV` (flagged, rel diff `19.6%`)**: exact Grimus–Lavoura kernel `0.004150` vs naive estimate `4 m_Z^2/(16\pi^2 v^2) = 0.00347`.
  - Exact identities (`MEGII25_vs_23_eta_ratio`, `BBGR18_eq35_3nu_sum`, `GL02_eq48_prefactor`) match to $\le 2.8\times 10^{-16}$ relative; `SHROCK81_pi_eN_80MeV = 11051.3`, `DGKK17_eq228a_fe_IO_max` ($2.38\%$), `BFHL23_table6_eta_emu_LFV` ($11.6\%$), `NUFIT60`/`61` mass sums, and `PDG2026_mW_shift_in_gIMP` ($8.8\times 10^{-5}$) all pass within tolerance.
- **`manual_reading_only`: 18 rows**, including: paywalled Shrock (1981) metadata verification; `1609.09069` **v1 $\to$ v2 revision** (v2 added Section 4.6 *"Full testability of the model"*, p. 33, correcting v1's overstatement of testability when $\Delta M$ is unresolvable); verified PDF-printed equation numbers across `hep-ph/0103065` (Eqs. 13, 17, 18) and `1609.09069v2` (Eqs. 2.1–2.28); and **two excluded mismatched search hits** (`2407.12467` MFCC audio paper — true CMS muon-shower paper is `2402.18658` cited in `2407.10717v2` ref. [45]; and `2308.03717` robotic ultrasound paper — true Blennow+ paper is `2306.01040v1`).

An independent zero-warning ISO C++17 verifier (`scripts/crosscheck.cpp`, compiled with `-std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) independently recomputes 12 core T1–T5 quantities (`U^2`, flavor ratios, 1-loop fractional shift, Shrock $\rho$, 10 TeV Goldstone ratios, $0\nu\beta\beta$ suppression, $g_{\mathrm{IMP}}(100\,\mathrm{GeV}/m_W)$, and MEG II 2025 bounds).

---

## 7. What Remains Open

1. Direct experimental observation of any HNL (or exclusion of the full viable window, including the $\sim 9.5\,\mathrm{dex}$ region above $M_Z$ and the residual $2.48\,\mathrm{dex}^2$ region left after SHiP + FCC-ee).
2. Resolution of $\Delta M$ and $\mathrm{Re}\,\omega$ (required for full testability of leptogenesis, as corrected in `arXiv:1609.09069v2` Section 4.6).
3. Extension of the flavor-triangle and $0\nu\beta\beta$ analysis beyond degenerate $M_1 = M_2$ with full nuclear matrix element covariance and non-standard cosmological histories / secret HNL decays (which relax the $\tau_N \le 0.02\,\mathrm{s}$ BBN floor).
