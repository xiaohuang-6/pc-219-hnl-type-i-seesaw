# PC-219: Heavy Neutral Leptons in the Type-I Neutrino Seesaw

**Partial result** for Physics Commons problem **PC-219** (`PC-000219`): *"Heavy neutral leptons in the type-I neutrino seesaw — Do heavy neutral leptons that are their own antiparticles help generate light neutrino masses at scales reachable in laboratory experiments?"*

## Scope

This submission is strictly a **partial result**. Whether Majorana heavy neutral leptons (HNLs) exist in nature and generate light neutrino masses at laboratory-accessible scales remains **open**: no HNL signal has been observed, and cosmological/laboratory bounds close the minimal type-I seesaw window only under stated assumptions (standard thermal history, minimal $3+n_s$ field content without hidden decays, and $n_s = 2$ or $3$).

## Key Contents

| Theorem / Module | Script | Output | Summary |
|---|---|---|---|
| **T1** — Casas–Ibarra ($n=2,3$) & flavor triangle | `scripts/prove_theorem_1.py` | `data/results_t1.json` | Exact SymPy identities, sharp non-degenerate lower bound $U^2 \ge m_a/M_1 + m_b/M_2$, fully outward-rounded 80-dps `python-flint` Arb certified flavor-ratio bounds $(f_e, f_\mu, f_\tau)$ (validated witnesses + exact `arb` extreme over all remaining boxes) over NuFIT 6.0 and NuFIT 6.1 $3\sigma$ boxes, and exact $n=3$ null-vertex theorem. |
| **T2** — $U(1)_{B-\bar{L}}$ stability & 1-loop $\delta m_\nu^{\rm 1L}$ | `scripts/prove_theorem_2.py` | `data/results_t2.json` | Exact SymPy inverse/linear seesaw rank classification, verified `hep-ph/0207229v2` Eqs. (48)–(49) $+1/(16\pi^2 v^2)$ prefactor, exact full-seesaw 2-column identity $\delta m_\nu^{\mathrm{1L}}=-h(M_2)m_\nu^{\mathrm{tree}}+[h(M_1)-h(M_2)]y_1 y_1^T$, full 80-dps $5\times 5$ Hermitian diagonalization, and no-fine-tuning naturalness benchmarks across $M_N \in [0.1, 10^4]\,\mathrm{GeV}$. |
| **T3** — Shrock kinematics, HNL widths & BBN–seesaw crossings | `scripts/prove_theorem_3.py` | `data/results_t3.json` | First-principles SymPy derivation of Shrock (PRD 24, 1232, 1981) $\rho(x_\ell, x_N)$, full partial/total decay widths (Bondarenko et al. `1805.08567` Tables 3, 8, 9) with smooth Breit–Wigner $W^*/Z^*$ propagators across $m_W, m_Z$ and exact `C3-C1-1` interference, Goldstone Equivalence limit, and per-state BBN–seesaw crossing masses $M_{\mathrm{cross}}$ (not lower mass limits!) for $\tau_{N_I}\le 0.02\,\mathrm{s}$ ($M_N > m_\pi$) on oscillation-compatible $n=2$ flavors. |
| **T4** — $0\nu\beta\beta$ interference & cancellation | `scripts/prove_theorem_4.py` | `data/results_t4.json` | Exact seesaw rewrite $m_{\beta\beta} = |m_{ee}^{\mathrm{active}} k(M_2) + y_{e1}^2[k(M_2)-k(M_1)]|$, closed-form quadratic sign-flip cancellation surface $m_{\beta\beta}=0$ for $M_1 \neq M_2$, and rederived seesaw-consistent quasi-Dirac $\Delta M/M_N$ limits from KamLAND-Zen (`2406.11438v2`, 28–122 meV) compared against rederived T2. |
| **T5** — Joint $(M_N, U^2)$ polygons, LFV, EWPO & ARS QKE | `scripts/prove_theorem_5.py` | `data/results_t5.json` | Exact Inami–Lim $\mu\to e\gamma$ bound using real-photon $\alpha(0)$ (MEG II 2025 `2504.15711`, $\mathrm{BR}<1.5\times 10^{-13}$), Blennow et al. `2306.01040v1` non-unitarity bounds (Tables 4 & 6, valid above $M_Z$), stiff `Radau` momentum-averaged ARS QKE benchmark with lepton back-reaction and `1609.09069v2` Eq. (3.3) spectator matrix ($\tilde L$-conserving), and illustrative oscillation-compatible $e$-projected viable window envelopes on $[0.15, 80.0]\,\mathrm{GeV}$ (LNC and +ATLAS LNV). |
| **Audit** — Primary-source PDF audit | `scripts/audit_literature.py` | `data/audit_literature.json` | Strictly split into `checked_by_calculation` (zero hardcoded booleans; live discrepancy check for `1805.08567` Eq. 3.7) and `manual_reading_only` (incl. `1609.09069` v1→v2 revision and excluded mismatched arXiv hits). |
| **C++17** — Independent cross-check | `scripts/crosscheck.cpp` | stdout | Zero-warning ISO C++17 (`-Wall -Wextra -Wpedantic -Werror`) recomputation of core T1–T5 quantities. |

## Verification

```bash
bash verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE` (`python3 -O`), sets `PYTHONDONTWRITEBYTECODE=1` and single-threaded BLAS, and runs `scripts/check_all.py` (22 real math/code/manifest-tamper tests, zero-warning C++17 cross-check, SHA-256 `manifest.json` verification, `PYC_COUNT=0`, and `LEAK_HITS=0`). To regenerate all theorem outputs from scratch before running checks:

```bash
python3 -B scripts/check_all.py --recompute --skip-manifest
```

## License

Text and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code (`scripts/`, `verify.sh`): [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). See [LICENSE](LICENSE).

## Contributors

- **xiaohuang-6** (Duke University, ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029)) — role: solver
