"""Three-model comparison (RAR single-a0, Yukawa, NFW) with a global intrinsic
-scatter parameter in the likelihood, dropping the arbitrary velocity error
floor.

Shared data loading, error model, per-galaxy fits and grids live in fitlib.py;
this script drives the global fits, per-galaxy table, validation gates and
report. The only physics change vs nuisance_comparison.py is the noise model:
instead of a floor sigma = max(eV*s, EF), each model carries a single GLOBAL
fractional intrinsic scatter f_int >= 0,

    sigma_tot_i^2 = (eV_i * s)^2 + (f_int * Vobs_i * s)^2,   EF = 0,

with s = sin(i0)/sin(i) and Vobs_i the OBSERVED velocity.

Fitting:
  RAR    : 2D global grid over (a0, f_int), then one 11x11 refinement.
  Yukawa : own global f_int (1D grid + 1D refinement); extended 0..0.50 grid
           because it rails at the 0.15 ceiling of the base grid.
  NFW    : own global f_int (1D grid + 1D refinement); base 0..0.15 grid.

AIC totals: common per-galaxy nuisances (mu, d, i) = 3n for all models; kernel
models add scale + B-if-positive per galaxy; PLUS global parameters
RAR +2 (a0, f_int), Yukawa +1, NFW +1.

Run:
  python intrinsic_scatter_comparison.py               # intrinsic-scatter run
  python intrinsic_scatter_comparison.py --regression  # old floor model check
Output: results/intrinsic_scatter_comparison.csv
"""
import sys
import numpy as np, pandas as pd
from _paths import RESULTS_DIR
import fitlib as fl
from fitlib import (yuk, nfw, m_grid, rs_grid,
                    FINT_COARSE, FINT_COARSE_YUK, sigma1_a0)

REG = "--regression" in sys.argv[1:]

gals = fl.load_gals()
print("  [REGRESSION: EF=6 floor, f_int=0]" if REG else "  [intrinsic scatter, EF=0]")


# ================= global fits =================
if REG:
    # Old floor error model (EF=6, f_int=0): reproduce nuisance_comparison.py 6.
    a0_grid = np.logspace(np.log10(0.5e-10), np.log10(2.5e-10), 25)
    profR = np.array([fl.rar_total(gals, a0, 0.0, True) for a0 in a0_grid])
    a0_best, a0_lo, a0_hi = sigma1_a0(a0_grid, profR)
    fR = fY = fN = 0.0
    fR0_tot = profR.min(); fRfit_tot = profR.min()   # no f_int freedom
    fY0_tot = fYfit_tot = fN0_tot = fNfit_tot = None  # G3 not applicable
    print(f"[regression] a0 = {a0_best:.3e}  (1sig [{a0_lo:.2e},{a0_hi:.2e}])")
else:
    # ---- RAR: 2D coarse grid over (a0, f_int) ----
    A0c = np.logspace(np.log10(0.6e-10), np.log10(2.2e-10), 21)
    print("RAR coarse grid (21 x 16) ...", flush=True)
    TR = np.array([[fl.rar_total(gals, a0, f) for f in FINT_COARSE] for a0 in A0c])
    ia, jf = np.unravel_index(int(np.argmin(TR)), TR.shape)
    ia_lo, ia_hi = max(ia-1, 0), min(ia+1, len(A0c)-1)
    jf_lo, jf_hi = max(jf-1, 0), min(jf+1, len(FINT_COARSE)-1)
    A0r = np.logspace(np.log10(A0c[ia_lo]), np.log10(A0c[ia_hi]), 11)
    Fr  = np.linspace(FINT_COARSE[jf_lo], FINT_COARSE[jf_hi], 11)
    print("RAR refine grid (11 x 11) ...", flush=True)
    TRr = np.array([[fl.rar_total(gals, a0, f) for f in Fr] for a0 in A0r])
    iar, jfr = np.unravel_index(int(np.argmin(TRr)), TRr.shape)
    a0_best, fR = A0r[iar], Fr[jfr]
    profR = np.array([fl.rar_total(gals, a0, fR) for a0 in A0c])
    _, a0_lo, a0_hi = sigma1_a0(A0c, profR)
    fR0_tot = min(fl.rar_total(gals, a0, 0.0) for a0 in A0c)
    fRfit_tot = float(TRr[iar, jfr])
    print(f"RAR: a0={a0_best:.3e} (1sig [{a0_lo:.2e},{a0_hi:.2e}]), f_int={fR:.3f}", flush=True)

    def scan_kernel(grid, kfun, name, fcoarse):
        tc = np.array([fl.kern_total(gals, grid, kfun, f) for f in fcoarse])
        jb = int(np.argmin(tc))
        print(f"  {name} coarse argmin at f={fcoarse[jb]:.2f} "
              f"(min index {jb}/{len(fcoarse)-1})", flush=True)
        jlo, jhi = max(jb-1, 0), min(jb+1, len(fcoarse)-1)
        fr = np.linspace(fcoarse[jlo], fcoarse[jhi], 11)
        tr = np.array([fl.kern_total(gals, grid, kfun, f) for f in fr])
        jr = int(np.argmin(tr))
        f_best = float(fr[jr])
        t_f0 = float(tc[0]); t_fit = float(tr[jr])
        print(f"{name}: f_int={f_best:.3f} (total {t_fit:.0f} vs f0 {t_f0:.0f})", flush=True)
        return f_best, t_f0, t_fit

    print("Yukawa f_int scan (grid 0..0.50) ...", flush=True)
    fY, fY0_tot, fYfit_tot = scan_kernel(m_grid, yuk, "Yukawa", FINT_COARSE_YUK)
    print("NFW f_int scan (grid 0..0.15) ...", flush=True)
    fN, fN0_tot, fNfit_tot = scan_kernel(rs_grid, nfw, "NFW", FINT_COARSE)


# ================= per-galaxy at each model's global best f_int =================
recs = []
for G in gals:
    nR, cR = fl.rar_gal(G, a0_best, fR, REG)
    nY, cY, bY = fl.kern_gal(G, m_grid, yuk, fY, REG)
    nN, cN, bN = fl.kern_gal(G, rs_grid, nfw, fN, REG)
    recs.append(dict(Galaxy=G['gal'], Q=G['Q'], inc0=G['inc0'], N=len(G['r']),
                     nll_R=nR, chi_R=cR, nll_Y=nY, chi_Y=cY, bY=bY,
                     nll_N=nN, chi_N=cN, bN=bN))
res = pd.DataFrame(recs)
res.to_csv(str(RESULTS_DIR)+'/intrinsic_scatter_comparison.csv', index=False)


# ================= validation gates =================
def total_aic(d):
    n = len(d)
    gR = 1 if REG else 2                             # RAR global params
    gK = 0 if REG else 1                             # kernel global f_int
    aR = d['nll_R'].sum() + 2*(3*n + gR)
    aY = d['nll_Y'].sum() + 2*(3*n + n + d['bY'].sum() + gK)
    aN = d['nll_N'].sum() + 2*(3*n + n + d['bN'].sum() + gK)
    return aR, aY, aN

gate_msgs = []
if REG:
    aR, aY, aN = total_aic(res)
    exp = (26688, 36347, 24596)
    ok = (abs(a0_best-1.046e-10) < 0.02e-10 and abs(aR-exp[0]) <= 1
          and abs(aY-exp[1]) <= 1 and abs(aN-exp[2]) <= 1)
    print("\n===== G1 REGRESSION vs `nuisance_comparison.py 6` =====")
    print(f"  a0  : got {a0_best:.3e}   expected 1.046e-10")
    print(f"  AIC : got RAR {aR:.0f} / Yuk {aY:.0f} / NFW {aN:.0f}"
          f"   expected 26688 / 36347 / 24596 (+-1)")
    print(f"  G1: {'PASS' if ok else 'FAIL'}")
else:
    g2 = (0.0 < fR < FINT_COARSE[-1] and 0.0 < fN < FINT_COARSE[-1]
          and 0.0 < fY < FINT_COARSE_YUK[-1])
    g3 = (fRfit_tot < fR0_tot) and (fYfit_tot < fY0_tot) and (fNfit_tot < fN0_tot)
    g4 = (0.8e-10 <= a0_best <= 1.6e-10)
    gate_msgs = [
        f"  G2 (f_int strictly interior): RAR {fR:.3f} in (0,{FINT_COARSE[-1]}), "
        f"Yuk {fY:.3f} in (0,{FINT_COARSE_YUK[-1]}), "
        f"NFW {fN:.3f} in (0,{FINT_COARSE[-1]})  -> {'PASS' if g2 else 'FAIL'}",
        f"  G3 (fit total < f_int=0 total): "
        f"RAR {fRfit_tot:.0f}<{fR0_tot:.0f}, Yuk {fYfit_tot:.0f}<{fY0_tot:.0f}, "
        f"NFW {fNfit_tot:.0f}<{fN0_tot:.0f}  -> {'PASS' if g3 else 'FAIL'}",
        f"  G4 (a0 in [0.8e-10,1.6e-10]): {a0_best:.3e}  -> {'PASS' if g4 else 'FAIL'}",
    ]


# ================= report =================
def report(d, label):
    n = len(d)
    aR, aY, aN = total_aic(d)
    dprg = d['nll_N'] - d['nll_R'] + 2*(1 + d['bN'].astype(int))
    rar_pref = int((dprg > 2).sum())
    comp = int((dprg.abs() <= 2).sum())
    nfw_pref = int((dprg < -2).sum())
    contrib = dprg.values
    total_gap = float(contrib.sum())
    order = np.argsort(-np.abs(contrib))
    top10 = contrib[order[:10]]
    tot_abs = float(np.sum(np.abs(contrib)))
    frac_signed = float(top10.sum()/total_gap) if total_gap != 0 else float('nan')
    frac_abs = float(np.sum(np.abs(top10))/tot_abs) if tot_abs > 0 else float('nan')
    print(f"\n[{label}]  n={n}")
    print(f"  a0 = {a0_best:.3e} m/s^2  (1sig ~ [{a0_lo:.2e}, {a0_hi:.2e}])")
    print(f"  best f_int:  RAR {fR:.3f} | Yukawa {fY:.3f} | NFW {fN:.3f}")
    print(f"  {'model':<16}{'AIC':>10}{'dAIC_vs_RAR':>13}{'med chi2/pt':>13}")
    for nm, a, c in [('RAR single-a0', aR, d['chi_R'].median()),
                     ('Yukawa', aY, d['chi_Y'].median()),
                     ('NFW', aN, d['chi_N'].median())]:
        print(f"  {nm:<16}{a:10.0f}{a-aR:+13.0f}{c:13.2f}")
    print(f"  per-galaxy NFW vs RAR (|dAIC|=2):  RAR-pref {rar_pref} | "
          f"comparable {comp} | NFW-pref {nfw_pref}")
    print(f"  tail: total NFW-vs-RAR gap = {total_gap:+.0f}; "
          f"10 largest |contribs| carry {100*frac_signed:.0f}% of the gap "
          f"({100*frac_abs:.0f}% of total |gap|)")

print("\n" + "="*64)
report(res, "all galaxies")
report(res[(res['Q'] < 3) & (res['inc0'] >= 30)], "standard cut (Q<3, i>=30)")

if not REG:
    print("\n===== VALIDATION GATES =====")
    for msg in gate_msgs:
        print(msg)

print(f"\nsaved -> {RESULTS_DIR}/intrinsic_scatter_comparison.csv")
