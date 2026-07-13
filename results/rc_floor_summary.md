# r_c lower-boundary censoring check (m_max variant)

Branch `rc-floor`. Tests whether the most-populated finite-`r_c` bin `[2,5)` kpc
(26 galaxies), whose 10th percentile sits exactly at the 2 kpc grid edge, is
partly **censored** at the lower wall rather than measured.

## Method
Fit machinery identical to `fiducial_rerun.py` (9-config AIC selection, same
Yukawa/NFW kernels). The extended grid appends higher-`m` points **above**
`m=0.5` with the identical log step, so the fiducial 140-point grid is an **exact
subset** — any galaxy whose fiducial optimum is interior reproduces bit-for-bit,
and only wall-pinned galaxies can migrate to `r_c < 2` kpc.

- Fiducial: `m ∈ [0.00125, 0.5]`  → `r_c ∈ [2, 800]` kpc
- Extended: `m ∈ [0.00125, 7.89]` → `r_c ∈ [0.127, 800]` kpc (204 points)

## Regression gate — PASS
`finite r_c = 101` (exp 101); `boundary = 74` (exp 74); `[2,5) bin = 26`
(exp 26); finite-`r_c` 10th pct `= 2.00` kpc (exactly the wall).

## Result — SUBSTANTIAL CENSORED FRACTION
- **16 of the 26** `[2,5)` galaxies (**62%**) migrate below `r_c = 2` kpc when
  the wall is removed → CENSORED. The other **10** are STABLE (optimum
  unchanged, < 1 grid step).
- **8 of the 16** do not settle — they pin at the **new** `m` edge
  (`r_c ≈ 0.127` kpc), i.e. the Yukawa kernel wants an ever-smaller cutoff
  (→ point-mass / Keplerian limit): no preferred scale at all.
- Median `ΔAIC_Yukawa` for censored galaxies `= −1.44` (extended grid improves
  the fit; individual improvements range from ~−0.03 to −28.5 for UGC04278).
- 15 of the 16 censored were pinned **exactly** at `r_c = 2.00` kpc in the
  fiducial run; the 16th (UGC04305) moves 4.16 → 1.30 kpc.
- Finite-`r_c` 10th pct: **2.00 → 0.16 kpc**; span **[2, 734] → [0.127, 734]** kpc.

## Pre-registered readings (verbatim)
- Mostly STABLE => existing histogram robust; one-sentence robustness note
  suffices.
- **Substantial CENSORED fraction => update histogram/percentiles; note the r_c
  span WIDENS, strengthening the non-universality failure mode.** Either outcome
  leaves the paper's verdict intact; this gate fixes an asymmetry, not a
  conclusion.

**→ Reading realized: SUBSTANTIAL CENSORED FRACTION (62% of the [2,5) bin).**
The lower boundary was censoring like the upper one: the `[2,5)` pile-up is
partly an artifact of the 2 kpc wall. The `r_c` distribution widens downward
(10th pct 2.00 → 0.16 kpc), and 8 galaxies run away toward zero cutoff — both
strengthen the non-universality reading. Per-galaxy table: `results/rc_floor.csv`.
