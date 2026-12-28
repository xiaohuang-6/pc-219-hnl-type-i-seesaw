# PC-219: Heavy Neutral Leptons in the Type-I Neutrino Seesaw

**Partial result** for Physics Commons problem **PC-219** (`PC-000219`): *"Heavy neutral leptons in the type-I neutrino seesaw — Do heavy neutral leptons that are their own antiparticles help generate light neutrino masses at scales reachable in laboratory experiments?"*

## Scope

This submission is strictly a **partial result**. Whether Majorana heavy neutral leptons (HNLs) exist in nature and generate light neutrino masses at laboratory-accessible scales remains **open**: no HNL signal has been observed, and cosmological/laboratory bounds close the minimal type-I seesaw window only under stated assumptions (standard thermal history, minimal $3+n_s$ field content without hidden decays, and $n_s = 2$ or $3$).

## Key Contents

| Theorem / Module | Script | Output | Summary |
|---|---|---|---|
| **T1** — Casas–Ibarra ($n=2,3$) & flavor triangle | `scripts/prove_theorem_1.py` | `data/results_t1.json` | Exact SymPy identities, sharp non-degenerate lower bound $U^2 \ge m_a/M_1 + m_b/M_2$, 80-dps `python-flint` Arb certified flavor-ratio bounds $(f_e, f_\mu, f_\tau)$ over NuFIT 6.0 (with/without SK) and NuFIT 6.1 (Nov 2025) $3\sigma$ boxes, and exact $n=3$ null-vertex theorem ($(m_\nu^{-1})_{\alpha\alpha}=0$ required; impossible for $\alpha=e$ in NO for all $m_1>0$). |
| **T2** — $U(1)_{B-\bar{L}}$ stability & 1-loop $\delta m_\nu^{\rm 1L}$ | `scripts/prove_theorem_2.py` | `data/results_t2.json` | Exact SymPy inverse/linear seesaw rank classification, $R_\xi$ gauge independence and UV finiteness of Grimus–Lavoura (`hep-ph/0207229v2` Eqs. 48–49, 52–53), full 80-dps $5\times 5$ Hermitian diagonalization vs seesaw expansion, and 1-loop naturalness ceiling across $M_N \in [0.1, 10^4]\,\mathrm{GeV}$. |
| **T3** — Shrock kinematics, HNL widths & BBN floor | `scripts/prove_theorem_3.py` | `data/results_t3.json` | First-principles SymPy derivation of Shrock (PRD 24, 1232, 1981) $\rho(x_\ell, x_N)$, full partial/total decay widths (Bondarenko et al. `1805.08567` Tables 3, 8, 9), Majorana vs Dirac factor of 2, Goldstone Equivalence Theorem limit, and BBN lifetime floor ($\tau_N = 0.02, 0.1, 1.0\,\mathrm{s}$). |
| **T4** — $0\nu\beta\beta$ interference & cancellation | `scripts/prove_theorem_4.py` | `data/results_t4.json` | Exact seesaw rewrite $m_{\beta\beta} = |-\sum_I \Theta_{eI}^2 M_I^3/(\Lambda_\beta^2 + M_I^2)|$, closed-form quadratic sign-flip cancellation surface $m_{\beta\beta}=0$ for $M_1 \neq M_2$, and quasi-Dirac $\Delta M/M_N$ bounds from KamLAND-Zen (`2406.11438v2`, 28–122 meV). |
| **T5** — Joint $(M_N, U^2)$ polygons, LFV, EWPO & ARS QKE | `scripts/prove_theorem_5.py` | `data/results_t5.json` | Exact Inami–Lim $\mu\to e\gamma$ bound (MEG II 2025 `2504.15711`, $\mathrm{BR}<1.5\times 10^{-13}$), Blennow et al. `2306.01040v1` non-unitarity bounds (Tables 4 & 6), stiff `Radau` momentum-averaged ARS leptogenesis QKE benchmarks, primary-source-pinned exclusion/reach envelopes (incl. NA62 `2507.07345v2`, CMS `2407.10717v2`, ATLAS `2508.20929v2`, SHiP `2504.06692`), and open viable window area in $\mathrm{dex}^2$. |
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
