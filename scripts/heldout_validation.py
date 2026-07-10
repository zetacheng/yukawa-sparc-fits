"""Gate G2: out-of-sample (held-out) validation of the single-a0 RAR model.

Pre-registered cross-validation. Folds are stratified by V_max quartile x
quality flag Q (mass-balanced), rng seed 42, in two schemes: split-half (2
folds) and 5-fold. On each TRAINING fold we fit the global parameters
(RAR: a0 and f_int; Yukawa/NFW: global f_int); on the HELD-OUT fold every model
is scored with the SAME error model, freezing the transferable globals:

  - RAR   : a0 and f_int FROZEN from training; only per-galaxy nuisances
            (mu, D, i) optimized on each held-out galaxy under their priors.
  - Yukawa/NFW : f_int FROZEN; per-galaxy (m,B)/(rs,B) AND nuisances optimized
            on each held-out galaxy. They have no global shape to transfer, so
            they receive FRESH per-galaxy freedom on the test data -- an
            asymmetry that FAVOURS them and is reported explicitly.

Metric: total held-out -2lnL and per-point -2lnL/N; per-galaxy win/loss counts
RAR vs each kernel; pooled held-out Delta(-2lnL) = RAR-Yukawa and RAR-NFW.

Run:    python heldout_validation.py
Output: results/g2_heldout.csv
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from _paths import RESULTS_DIR
import fitlib as fl
from fitlib import yuk, nfw, m_grid, rs_grid, FINT_COARSE

SEED = 42
SYS_BAND = (0.96e-10, 1.28e-10)           # error-model systematic band (Paper 1)

gals = fl.load_gals()
NPTS = sum(len(G['r']) for G in gals)


# ---------------- regression gate (same as G1) ----------------
print("G2 regression gate: reproducing full-sample RAR fit ...", flush=True)
A0c = np.logspace(np.log10(0.6e-10), np.log10(2.2e-10), 21)
TR = np.array([[fl.rar_total(gals, a0, f) for f in FINT_COARSE] for a0 in A0c])
ia, jf = np.unravel_index(int(np.argmin(TR)), TR.shape)
ia_lo, ia_hi = max(ia-1, 0), min(ia+1, len(A0c)-1)
jf_lo, jf_hi = max(jf-1, 0), min(jf+1, len(FINT_COARSE)-1)
A0r = np.logspace(np.log10(A0c[ia_lo]), np.log10(A0c[ia_hi]), 11)
Fr = np.linspace(FINT_COARSE[jf_lo], FINT_COARSE[jf_hi], 11)
TRr = np.array([[fl.rar_total(gals, a0, f) for f in Fr] for a0 in A0r])
iar, jfr = np.unravel_index(int(np.argmin(TRr)), TRr.shape)
a0_full, f_full = A0r[iar], Fr[jfr]
reg_ok = abs(a0_full - 0.958e-10) < 0.05e-10 and abs(f_full - 0.050) < 0.02
print(f"  a0={a0_full:.3e} (exp 0.958e-10), f_int={f_full:.3f} (exp 0.050)  "
      f"-> {'PASS' if reg_ok else 'FAIL'}", flush=True)
if not reg_ok:
    raise SystemExit("G2 regression gate FAILED - aborting before folds.")
# full-sample RAR per-point -2lnL (baseline for the 'collapse' check)
pp_full_R = sum(fl.rar_gal(G, a0_full, f_full)[0] for G in gals) / NPTS
print(f"  full-sample RAR held-in per-point -2lnL = {pp_full_R:.3f}", flush=True)


# ---------------- stratified folds ----------------
def stratified_folds(k, seed):
    vmax = np.array([G['Vmax'] for G in gals])
    edges = np.quantile(vmax, [0.25, 0.5, 0.75])
    vq = np.digitize(vmax, edges)                       # 0..3 quartile
    Q = np.array([G['Q'] for G in gals])
    strata = {}
    for i, key in enumerate(zip(vq.tolist(), Q.tolist())):
        strata.setdefault(key, []).append(i)
    rng = np.random.default_rng(seed)
    fold = np.full(len(gals), -1, int)
    for key in sorted(strata):
        idxs = strata[key][:]
        rng.shuffle(idxs)
        for j, ix in enumerate(idxs):
            fold[ix] = j % k
    return fold


# ---------------- training fits ----------------
def fit_rar(train):
    a0g = np.logspace(np.log10(0.6e-10), np.log10(1.8e-10), 13)
    ts = np.empty(len(a0g))
    for i, a0 in enumerate(a0g):
        ts[i] = minimize_scalar(lambda f: fl.rar_total(train, a0, f),
                                bounds=(0.0, 0.30), method='bounded',
                                options={'xatol': 5e-3}).fun
    ib = int(np.argmin(ts))
    a0b = a0g[ib]
    if 0 < ib < len(a0g)-1:                             # parabolic refine in log a0
        x = np.log(a0g[ib-1:ib+2]); yv = ts[ib-1:ib+2]
        d = (x[0]-x[1])*(x[0]-x[2])*(x[1]-x[2])
        if d != 0:
            A = (x[2]*(yv[1]-yv[0]) + x[1]*(yv[0]-yv[2]) + x[0]*(yv[2]-yv[1]))/d
            B = (x[2]**2*(yv[0]-yv[1]) + x[1]**2*(yv[2]-yv[0]) + x[0]**2*(yv[1]-yv[2]))/d
            if A > 0:
                a0b = float(np.exp(np.clip(-B/(2*A), np.log(a0g[0]), np.log(a0g[-1]))))
    fb = minimize_scalar(lambda f: fl.rar_total(train, a0b, f),
                         bounds=(0.0, 0.30), method='bounded',
                         options={'xatol': 5e-3}).x
    return a0b, float(fb)


def fit_kernel_fint(train, grid, kfun):
    return float(minimize_scalar(lambda f: fl.kern_total(train, grid, kfun, f),
                                 bounds=(0.0, 0.50), method='bounded',
                                 options={'xatol': 1e-2}).x)


def run_scheme(k, name):
    fold = stratified_folds(k, SEED)
    a0_folds, rows = [], []
    for fi in range(k):
        test = [G for i, G in enumerate(gals) if fold[i] == fi]
        train = [G for i, G in enumerate(gals) if fold[i] != fi]
        print(f"[{name}] fold {fi+1}/{k}: train {len(train)}, test {len(test)} -- fitting ...",
              flush=True)
        a0R, fR = fit_rar(train)
        fY = fit_kernel_fint(train, m_grid, yuk)
        fN = fit_kernel_fint(train, rs_grid, nfw)
        a0_folds.append(a0R)
        print(f"   trained: a0={a0R:.3e}, f_int RAR {fR:.3f} / Yuk {fY:.3f} / NFW {fN:.3f}",
              flush=True)
        for G in test:
            nR = fl.rar_gal(G, a0R, fR)[0]
            nY = fl.kern_gal(G, m_grid, yuk, fY)[0]
            nN = fl.kern_gal(G, rs_grid, nfw, fN)[0]
            rows.append(dict(scheme=name, fold=fi, Galaxy=G['gal'],
                             nll_R=nR, nll_Y=nY, nll_N=nN, N=len(G['r'])))
    return np.array(a0_folds), pd.DataFrame(rows)


def summarize(a0_folds, d, name):
    tot_pts = int(d['N'].sum())
    ppR, ppY, ppN = (d['nll_R'].sum()/tot_pts, d['nll_Y'].sum()/tot_pts,
                     d['nll_N'].sum()/tot_pts)
    dRY = d['nll_R'].sum() - d['nll_Y'].sum()
    dRN = d['nll_R'].sum() - d['nll_N'].sum()
    winRY = int((d['nll_R'] < d['nll_Y']).sum()); lossRY = int((d['nll_R'] > d['nll_Y']).sum())
    winRN = int((d['nll_R'] < d['nll_N']).sum()); lossRN = int((d['nll_R'] > d['nll_N']).sum())
    spread = float(np.std(a0_folds)); ptp = float(np.ptp(a0_folds))
    E = 1e-10
    print(f"\n[{name}]  folds={len(a0_folds)}, n={len(d)}, points={tot_pts}")
    print(f"  a0(fold) = [{', '.join(f'{a/E:.3f}' for a in a0_folds)}]e-10  "
          f"mean {np.mean(a0_folds)/E:.3f}, std {spread/E:.3f}, range {ptp/E:.3f}")
    print(f"  held-out per-point -2lnL:  RAR {ppR:.3f} | Yukawa {ppY:.3f} | NFW {ppN:.3f}")
    print(f"  pooled held-out Delta(-2lnL):  RAR-Yukawa {dRY:+.0f} | RAR-NFW {dRN:+.0f}")
    print(f"  per-galaxy wins  RAR vs Yukawa: {winRY} win / {lossRY} loss ; "
          f"RAR vs NFW: {winRN} win / {lossRN} loss")
    return dict(name=name, ppR=ppR, ppY=ppY, ppN=ppN, spread=spread, ptp=ptp,
                a0_mean=float(np.mean(a0_folds)))


print("\n" + "="*64)
print("NOTE ON ASYMMETRY: on held-out galaxies RAR transfers a0 AND f_int frozen")
print("from training (only mu/D/i re-optimized), whereas Yukawa and NFW re-fit")
print("their per-galaxy shape (m/rs) and amplitude B fresh on the test data.")
print("The held-out comparison therefore FAVOURS the kernels.")

a0_h, d_h = run_scheme(2, "split-half")
a0_5, d_5 = run_scheme(5, "5-fold")

df_all = pd.concat([d_h, d_5], ignore_index=True)
df_all.to_csv(str(RESULTS_DIR)+'/g2_heldout.csv', index=False)

# per-fold trained a0 (used by G1's three-way consistency check)
pd.DataFrame([{'scheme': 'split-half', 'fold': i, 'a0': a} for i, a in enumerate(a0_h)] +
             [{'scheme': '5-fold', 'fold': i, 'a0': a} for i, a in enumerate(a0_5)]).to_csv(
    str(RESULTS_DIR)+'/g2_a0_folds.csv', index=False)

print("\n" + "="*64 + "\nRESULTS")
s_h = summarize(a0_h, d_h, "split-half")
s_5 = summarize(a0_5, d_5, "5-fold")

# ---------------- pre-registered interpretation ----------------
E = 1e-10
bandw = SYS_BAND[1] - SYS_BAND[0]
spread = s_5['spread']                                  # 5-fold spread is the headline
rar_vs_yuk = s_5['ppR'] - s_5['ppY']                    # <=0.1 (or negative) supports
collapse = (s_5['ppR'] - pp_full_R) > 0.5               # held-out RAR blows up vs held-in
supportA = spread < 0.5*bandw
supportB = rar_vs_yuk <= 0.10
verdict = "SUPPORT" if (supportA and supportB and not collapse) else "KILL / INCONCLUSIVE"

print("\n" + "="*64)
print("PRE-REGISTERED INTERPRETATION (fixed before seeing results):")
print("  SUPPORT if: a0 fold spread << error-model systematic band (0.96-1.28)e-10")
print("              AND RAR held-out per-point -2lnL within ~0.1 of (or better")
print("              than) Yukawa's despite the kernels' per-galaxy test freedom.")
print("  KILL if:    a0 fold spread comparable to the systematic band, OR RAR")
print("              held-out performance collapses vs the full-sample fit.")
print("-"*64)
print(f"  systematic band width          = {bandw/E:.3f}e-10")
print(f"  a0 5-fold spread (std)         = {spread/E:.3f}e-10   "
      f"[{'<< band' if supportA else 'comparable to band'}]")
print(f"  RAR - Yukawa held-out per-pt   = {rar_vs_yuk:+.3f}   "
      f"[{'within 0.1 / better' if supportB else 'worse by >0.1'}]")
print(f"  RAR held-out per-pt vs held-in = {s_5['ppR']:.3f} vs {pp_full_R:.3f}   "
      f"[{'collapse' if collapse else 'stable'}]")
print(f"  ==> VERDICT: {verdict}")
print(f"\nsaved -> {RESULTS_DIR}/g2_heldout.csv")
