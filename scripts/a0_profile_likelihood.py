"""Gate G1: fully profiled a0 confidence interval for the single-a0 RAR fit.

The interval printed by intrinsic_scatter_comparison.py is a conditional SLICE
at the global best-fit f_int on a coarse 21-point log a0 grid (~7% steps);
Paper 1 v14 withdrew it as biased-narrow. The naive fine-grid replacement fails
for a subtler reason: the grid MAP over the per-galaxy nuisances (mu 41 / D 9 /
i 9) makes the total -2lnL a NOISY STAIRCASE in a0 -- adjacent 1%-spaced points
swing by ~+-10 units (cell flips), dwarfing the Delta=1 level (see GATES.md).

Fix (G1 only; the main pipeline is untouched and reproduces bit-for-bit): polish
each galaxy's nuisances CONTINUOUSLY. Grid MAP -> L-BFGS-B on the same objective
(data -2lnL + Gaussian priors) over the full nuisance range, warm-started along
the a0 sequence so each galaxy stays in one likelihood basin. This removes the
quantization noise; the profile becomes smooth and the Delta=1 crossings are
well defined. (An adjacent +-1 cell bound was tried first and verified NOT to
remove the noise -- the MAP cell hops between separated basins -- so full-range
warm-started bounds are used instead.)

Reports three mutually-consistent uncertainty estimates:
  (a) profiled interval from Delta(-2lnL)=1 on the smooth polished profile  [main]
  (b) smooth-curvature (quadratic-in-ln a0) cross-check
  (c) G2 fold-to-fold a0 spread (empirical), read from results/g2_a0_folds.csv

Run:    python a0_profile_likelihood.py
Output: results/g1_profile.csv
"""
import numpy as np, pandas as pd, os
from scipy.optimize import minimize_scalar
from _paths import RESULTS_DIR
import fitlib as fl
from fitlib import FINT_COARSE, sigma1_a0

FMAX = 0.30
A0_LO, A0_HI, N_BASE = 0.7e-10, 1.4e-10, 61
E = 1e-10

gals = fl.load_gals()


# ---------- regression gate: reproduce the full-sample grid RAR fit ----------
print("G1 regression gate: reproducing full-sample RAR fit ...", flush=True)
A0c = np.logspace(np.log10(0.6e-10), np.log10(2.2e-10), 21)
TR = np.array([[fl.rar_total(gals, a0, f) for f in FINT_COARSE] for a0 in A0c])
ia, jf = np.unravel_index(int(np.argmin(TR)), TR.shape)
ia_lo, ia_hi = max(ia-1, 0), min(ia+1, len(A0c)-1)
jf_lo, jf_hi = max(jf-1, 0), min(jf+1, len(FINT_COARSE)-1)
A0r = np.logspace(np.log10(A0c[ia_lo]), np.log10(A0c[ia_hi]), 11)
Fr = np.linspace(FINT_COARSE[jf_lo], FINT_COARSE[jf_hi], 11)
TRr = np.array([[fl.rar_total(gals, a0, f) for f in Fr] for a0 in A0r])
iar, jfr = np.unravel_index(int(np.argmin(TRr)), TRr.shape)
a0_grid, f_grid = A0r[iar], Fr[jfr]
grid_res = A0c[1]/A0c[0] - 1.0                      # coarse-grid a0 resolution (~7%)
reg_ok = abs(a0_grid - 0.958e-10) < 0.05e-10 and abs(f_grid - 0.050) < 0.02
print(f"  a0={a0_grid:.3e} (exp 0.958e-10), f_int={f_grid:.3f} (exp 0.050)  "
      f"-> {'PASS' if reg_ok else 'FAIL'}", flush=True)
if not reg_ok:
    raise SystemExit("G1 regression gate FAILED - aborting before profiling.")

# withdrawn coarse-grid slice (for context)
slice_coarse = np.array([fl.rar_total(gals, a0, f_grid) for a0 in A0c])
_, sl_lo, sl_hi = sigma1_a0(A0c, slice_coarse)


# ---------- warm-started polished profile ----------
A = np.logspace(np.log10(A0_LO), np.log10(A0_HI), N_BASE)   # increasing
step_pct = (A[1]/A[0] - 1)*100
print(f"Polished profile: {N_BASE} log a0 pts over [{A0_LO:.1e},{A0_HI:.1e}] "
      f"(step {step_pct:.2f}%), f_int re-optimized, nuisances warm-started ...", flush=True)
warm = {}
fopt = np.empty(N_BASE); prof = np.empty(N_BASE)
for i, a0 in enumerate(A):
    snap = dict(warm)                                # read-only seeds for the f search
    fb = minimize_scalar(lambda f: fl.rar_total_polish(gals, a0, f, warm=dict(snap)),
                         bounds=(0.0, FMAX), method='bounded',
                         options={'xatol': 2e-3}).x
    fopt[i] = fb
    prof[i] = fl.rar_total_polish(gals, a0, fb, warm=warm)   # advance warm state
    if i % 10 == 0:
        print(f"  a0={a0:.3e}  f*={fb:.3f}  -2lnL={prof[i]:.2f}", flush=True)

jitter = float(np.max(np.abs(np.diff(prof, 2))))
print(f"smoothness: max |2nd difference| = {jitter:.3f} "
      f"(grid staircase was ~25; target ~<1)", flush=True)


# ---------- (a) profiled interval from interpolated Delta=1 crossings ----------
delta = prof - prof.min()
imin = int(np.argmin(prof))

def cross(idx_iter):
    prev = imin
    for i in idx_iter:
        if delta[i] >= 1.0:
            # linear interpolation between bracketing points (smooth profile)
            return np.interp(1.0, [delta[prev], delta[i]], [A[prev], A[i]]) \
                if delta[i] != delta[prev] else A[i]
        prev = i
    return A[idx_iter[-1]] if hasattr(idx_iter, '__getitem__') else A[0]

lo_a = cross(list(range(imin, -1, -1)))
hi_a = cross(list(range(imin, N_BASE)))
# parabolic point estimate in ln a0
a0_best = A[imin]
if 0 < imin < N_BASE-1:
    x = np.log(A[imin-1:imin+2]); yv = prof[imin-1:imin+2]
    d = (x[0]-x[1])*(x[0]-x[2])*(x[1]-x[2])
    if d != 0:
        aa = (x[2]*(yv[1]-yv[0]) + x[1]*(yv[0]-yv[2]) + x[0]*(yv[2]-yv[1]))/d
        bb = (x[2]**2*(yv[0]-yv[1]) + x[1]**2*(yv[2]-yv[0]) + x[0]**2*(yv[1]-yv[2]))/d
        if aa > 0:
            a0_best = float(np.exp(np.clip(-bb/(2*aa), x[0], x[2])))
w_prof = hi_a - lo_a

# ---------- (b) smooth-curvature cross-check (quadratic in ln a0, delta<4) ----------
m = delta < 4.0
c2, c1, c0 = np.polyfit(np.log(A[m]), prof[m], 2)
x0 = -c1/(2*c2); a0_curv = np.exp(x0)
sig_dx = np.sqrt(1.0/c2) if c2 > 0 else np.nan
lo_curv, hi_curv = np.exp(x0-sig_dx), np.exp(x0+sig_dx)

# ---------- (c) G2 fold-to-fold a0 spread ----------
g2f = os.path.join(str(RESULTS_DIR), 'g2_a0_folds.csv')
if os.path.exists(g2f):
    gg = pd.read_csv(g2f)
    a5 = gg[gg['scheme'] == '5-fold']['a0'].values
    g2_mean, g2_spread = float(np.mean(a5)), float(np.std(a5))
    g2_txt = f"[{g2_mean/E:.3f} +- {g2_spread/E:.3f}]e-10 (5-fold std, n={len(a5)})"
else:
    g2_mean = g2_spread = float('nan')
    g2_txt = "results/g2_a0_folds.csv not found - run heldout_validation.py first"

pd.DataFrame({'a0': A, 'fint_opt': fopt, 'total_polished': prof,
              'delta': delta}).to_csv(str(RESULTS_DIR)+'/g1_profile.csv', index=False)


# ---------- consistency checks & report ----------
consist_grid = abs(a0_best - a0_grid)/a0_grid < grid_res       # step 6
# three estimates same order-of-magnitude in width & center within ~15%
centers = np.array([a0_best, a0_curv, g2_mean])
cok = np.nanmax(centers)/np.nanmin(centers) - 1 < 0.15

print("\n" + "="*66)
print("G1 RESULTS: profiled a0 interval (68%, Delta(-2lnL)=1)")
print("="*66)
print(f"  polished profile min a0        = {a0_best/E:.3f}e-10   (grid fit {a0_grid/E:.3f}e-10)")
print(f"  (a) PROFILED interval [main]   = [{lo_a/E:.3f}, {hi_a/E:.3f}]e-10  "
      f"(width {w_prof/E:.3f})")
print(f"  (b) curvature cross-check      = [{lo_curv/E:.3f}, {hi_curv/E:.3f}]e-10  "
      f"(center {a0_curv/E:.3f})")
print(f"  (c) G2 fold spread             = {g2_txt}")
print(f"  withdrawn coarse-grid slice    = [{sl_lo/E:.3f}, {sl_hi/E:.3f}]e-10  "
      f"(noise/quantization-inflated)")
print("-"*66)
print(f"  smoothness max|2nd diff|       = {jitter:.3f}")
print(f"  polished a0 vs grid within one grid step ({100*grid_res:.0f}%): "
      f"{'PASS' if consist_grid else 'FAIL -> STOP'}")
print(f"  (a)/(b)/(c) centers within 15%: {'consistent' if cok else 'INCONSISTENT (flag red)'}")
if not consist_grid:
    raise SystemExit("STOP: polished a0_best disagrees with grid a0_best by > one grid step.")

lo_err = (a0_best - lo_a)/E; hi_err = (hi_a - a0_best)/E
print("\nLaTeX-ready:")
print(f"  a_0 = {a0_best/E:.2f}^{{+{hi_err:.2f}}}_{{-{lo_err:.2f}}}"
      f"\\times10^{{-10}}\\,\\mathrm{{m\\,s^{{-2}}}}"
      f"\\ \\ (68\\%\\ \\mathrm{{profiled}};\\ [{lo_a/E:.2f},{hi_a/E:.2f}])")
print(f"\nsaved -> {RESULTS_DIR}/g1_profile.csv")
