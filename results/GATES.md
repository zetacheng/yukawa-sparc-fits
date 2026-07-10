# Statistical gates G1 & G2 (Paper 1)

Two pre-registered data gates on the single-`a0` RAR fit. Both scripts first
reproduce the full-sample RAR best fit (**a0 = 0.958e-10, f_int = 0.050**,
grid) before producing new numbers.

Machinery is shared via `scripts/fitlib.py`. The main pipeline
(`intrinsic_scatter_comparison.py`, `nuisance_comparison.py`) is unchanged and
reproduces its published numbers bit-for-bit (`--regression` → AIC 26688 /
36347 / 24596).

---

## The discretization-noise finding (motivates G1's method)

Per-galaxy nuisances (mu on 41 log points, distance `D` on 9, inclination `i`
on 9) are optimized by **MAP on discrete grids**. As `a0` moves, each galaxy's
best cell flips, so the total −2lnL is a **noisy staircase** in `a0`:

- point-to-point swings of **~±10 units** between adjacent 1.16%-spaced `a0`
  points (residual RMS ≈ 10.4 units about a smooth quadratic);
- this **dwarfs the Δ(−2lnL)=1 level** we need for a 1σ interval;
- dominant cause: the **9×9 `D`/`i` grids** (coarse cell-flips), with a
  smaller contribution from the 41-point mu grid.

**Implication for the withdrawn interval.** The coarse 21-point (≈7% step)
conditional slice reported previously, `[0.945, 1.077]e-10`, is **not** a clean
1σ: it is inflated by this noise interacting with the coarse grid quantization
(the first grid node past Δ=1 lands far from the true crossing, asymmetrically).
Paper 1 v14 was right to withdraw it — but the honest replacement is **not**
simply "narrower"; see G1.

---

## G1 — fully profiled `a0` interval (`a0_profile_likelihood.py`)

**Method.** For the profile ONLY, each galaxy's nuisances are **polished
continuously**: grid MAP → L-BFGS-B on the same objective (data −2lnL +
Gaussian priors) over the full nuisance range, **warm-started along the `a0`
sequence** so each galaxy stays in one likelihood basin. (An adjacent ±1-cell
bound was tried first and verified *insufficient* — the MAP cell hops between
separated basins — so full-range warm-started bounds are used.) `f_int` is
re-optimized at every `a0`. This removes the quantization noise:

- profile smoothness: **max |2nd difference| = 0.933** (was ~25 on the grid).

**Result (68%, Δ(−2lnL)=1):**

| estimate | interval (×10⁻¹⁰) | width | note |
|---|---|---|---|
| (a) profiled [main] | **[0.920, 0.979]** | 0.059 | interpolated Δ=1 crossings on smooth profile |
| (b) curvature cross-check | [0.921, 0.978] | 0.057 | quadratic in ln a0 |
| (c) G2 fold spread | 0.945 ± 0.103 | 0.206 | empirical (5-fold), incl. sampling variance |
| withdrawn coarse slice | [0.945, 1.077] | 0.132 | noise/quantization-inflated — do not use |

Point estimate **a0 = 0.95 ⁺⁰·⁰³₋₀.₀₃ × 10⁻¹⁰ m s⁻²** (polished min 0.948e-10,
grid fit 0.958e-10, agree within one grid step).

**Consistency:** the three estimates agree on the **centre** (~0.945–0.949e-10)
and are the same order of magnitude in width. Note the hierarchy: the internal
profile interval (±0.03) is **tighter** than the empirical fold-to-fold spread
(±0.10); the empirical spread is the more conservative total uncertainty since
it also captures sampling variance. Quote the profiled interval as the
statistical 1σ and the fold spread as the systematic/empirical check.

**Gates:** regression PASS · smoothness PASS (0.93 < 1) · polished-vs-grid
within one grid step PASS · centres consistent PASS.

---

## G2 — held-out (out-of-sample) validation (`heldout_validation.py`)

**Design (pre-registered, seed 42).** Folds stratified by `V_max` quartile ×
quality flag `Q`. Two schemes: split-half (2 folds) and 5-fold. On each
**training** fold: fit global `(a0, f_int)` for RAR, global `f_int` for Yukawa
and NFW. On the **held-out** fold, identical error model, transferable globals
frozen:

- **RAR**: `a0` and `f_int` frozen; only per-galaxy nuisances (mu, D, i)
  optimized on each held-out galaxy.
- **Yukawa / NFW**: `f_int` frozen; per-galaxy `(m,B)`/`(rs,B)` **and**
  nuisances re-fit fresh on the held-out galaxy. They carry no global shape to
  transfer, so they get **fresh per-galaxy freedom on test data** — an
  asymmetry that **favours the kernels** and is reported as such.

**Result:**

| scheme | a0 folds (×10⁻¹⁰) | a0 std | held-out −2lnL/pt RAR / Yuk / NFW | pooled ΔRAR−Yuk / ΔRAR−NFW |
|---|---|---|---|---|
| split-half | [0.79, 1.42] | 0.316 | 7.67 / 8.77 / 6.86 | −3723 / +2752 |
| **5-fold** | [0.80, 1.08, 1.00, 0.99, 0.86] | **0.103** | **7.56 / 8.80 / 6.86** | **−4207 / +2377** |

Per-galaxy wins (5-fold): RAR beats Yukawa **147 / 28**; NFW beats RAR
**161 / 14**. RAR held-out per-point −2lnL 7.56 ≈ held-in 7.50 (no collapse).

**Pre-registered interpretation → VERDICT: SUPPORT.**
- a0 5-fold spread **0.103e-10 ≪ 0.320e-10** systematic band (0.96–1.28)e-10;
- RAR held-out per-point −2lnL is **1.24 better** than Yukawa's *despite* the
  kernels' fresh per-galaxy test freedom;
- RAR held-out ≈ held-in → no collapse.

(Split-half is noisier — only ~86 training galaxies — and its a0 spread is
comparable to the band; the 5-fold scheme is the pre-registered headline and is
stable. NFW still wins out-of-sample, as expected: it re-fits per-galaxy shape
on the test data.)

**Gates:** regression PASS · verdict SUPPORT.

---

### Reproduce

```bash
cd scripts
python heldout_validation.py      # G2 (~40 min): writes g2_heldout.csv, g2_a0_folds.csv
python a0_profile_likelihood.py   # G1 (~5 min):  reads g2_a0_folds.csv, writes g1_profile.csv
```
