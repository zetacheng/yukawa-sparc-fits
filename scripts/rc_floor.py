"""r_c lower-boundary censoring check (m_max variant).

The fiducial Yukawa scan uses r_c in [2, 800] kpc (m in [0.00125, 0.5]). The
UPPER r_c boundary (m at the lower edge, r_c >~ 800) is treated as censored; the
LOWER r_c boundary (m at the UPPER edge, r_c = 2 kpc) is not -- yet the [2,5) kpc
bin is the most populated (26) and the finite-r_c 10th percentile sits exactly at
the 2.0 kpc grid edge. Hypothesis: part of that bin is censored at the wall.

Test: extend the grid to m up to ~8 kpc^-1 (r_c down to ~0.125 kpc), keeping the
fiducial 140-point m-grid as an EXACT subset (new points appended above m=0.5), so
any galaxy whose fiducial optimum is interior reproduces bit-for-bit and only
wall-pinned galaxies can migrate below r_c = 2. Classify each finite galaxy
STABLE (optimum unchanged, moves < 1 grid step) vs CENSORED (migrates below 2 kpc).

Machinery (wls_v1, run_gal, 9-config AIC selection, yuk/nfw) is identical to
fiducial_rerun.py. Output: results/rc_floor.csv + summary.
"""
import numpy as np, pandas as pd
from _paths import MRT, RESULTS_DIR, require

M_MIN, M_MAX_FID, M_STEPS = 0.00125, 0.5, 140
M_MAX_EXT = 8.0                                  # extended upper m (r_c down to ~0.125 kpc)
RS_MIN, RS_MAX, RS_STEPS = 0.5, 200.0, 80
RMIN_LIST = [0.0, 2.0, 3.0]
EF_LIST   = [6.0, 4.0, 3.0]

require(MRT, "Place MassModels_Lelli2016c.mrt (SPARC) in data/.")

rows = []
for line in open(MRT, encoding='latin-1', errors='replace'):
    p = line.strip().split()
    if len(p) < 8:
        continue
    try:
        float(p[1]); rows.append((p[0], float(p[2]), float(p[3]), float(p[4]),
                                  float(p[5]), float(p[6]), float(p[7])))
    except (ValueError, IndexError):
        continue
df = pd.DataFrame(rows, columns=['ID', 'R', 'Vobs', 'eV', 'Vgas', 'Vdisk', 'Vbul'])


def wls_v1(y, S, X, sig):
    w = 1.0/sig**2
    A = np.array([[np.sum(w*S*S), np.sum(w*S*X)], [np.sum(w*S*X), np.sum(w*X*X)]])
    b = np.array([np.sum(w*S*y), np.sum(w*X*y)])
    try:
        th = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        th = np.array([1.0, 1e4])
    return max(th[0], 0.0), min(max(th[1], 0.0), 1e30)


def run_gal(g, rmin, ef, kernel_grid, kfun):
    g = g[(g['R'] > 0) & (g['R'] >= rmin)].sort_values('R')
    if len(g) < 3:
        return None
    r = g['R'].values; Vo = g['Vobs'].values; eV = g['eV'].values
    Vg2 = g['Vgas'].values**2; S = g['Vdisk'].values**2 + g['Vbul'].values**2
    N = len(r); sig = np.maximum(eV, ef); y = Vo**2 - Vg2
    best = None
    for km in kernel_grid:
        X = kfun(r, km)
        xm = np.max(np.abs(X))
        Xn = X/xm if xm > 0 else X
        mu, B = wls_v1(y, S, Xn, sig)
        Vm = np.sqrt(np.maximum(Vg2 + mu*S + B*Xn, 0.0))
        s2 = sig**2
        nll = float(np.sum((Vo-Vm)**2/s2 + np.log(2*np.pi*s2)))
        c2 = float(np.sum(((Vo-Vm)/sig)**2))
        k = 1 + (mu > 0) + (B > 0)
        aic = nll + 2*k
        if best is None or aic < best['AIC']:
            best = dict(m=km, mu=mu, B=B, chi2_pt=c2/N, nll=nll, AIC=aic, N=N)
    return best


yuk = lambda r, m: (1 - np.exp(-2*m*r))/np.maximum(r, 1e-12)
def nfw(r, rs):
    x = r/rs; return (np.log(1+x) - x/(1+x))/np.maximum(r, 1e-12)

rs_grid = np.logspace(np.log10(RS_MIN), np.log10(RS_MAX), RS_STEPS)
m_grid_fid = np.logspace(np.log10(M_MIN), np.log10(M_MAX_FID), M_STEPS)
# extended grid: append points ABOVE M_MAX_FID with the IDENTICAL log step, so the
# fiducial grid is an exact subset (interior optima reproduce bit-for-bit).
dstep = (np.log10(M_MAX_FID) - np.log10(M_MIN))/(M_STEPS - 1)
n_extra = int(np.floor((np.log10(M_MAX_EXT) - np.log10(M_MAX_FID))/dstep))
m_extra = M_MAX_FID * 10.0**(np.arange(1, n_extra+1)*dstep)
m_grid_ext = np.concatenate([m_grid_fid, m_extra])
assert np.allclose(m_grid_ext[:M_STEPS], m_grid_fid)      # fiducial is an exact prefix


def fit_all(m_grid, m_top):
    """Fit every galaxy: best Yukawa over 9 configs + same-config NFW; return dict."""
    out = {}
    for gal, g in df.groupby('ID', sort=False):
        besty = None; bestn = None; nfw_by_cfg = {}
        for rm in RMIN_LIST:
            for ef in EF_LIST:
                by = run_gal(g, rm, ef, m_grid, yuk)
                if by is not None and (besty is None or by['AIC'] < besty['AIC']):
                    besty = by; besty['rmin'] = rm; besty['ef'] = ef
                bn = run_gal(g, rm, ef, rs_grid, nfw)
                if bn is not None:
                    nfw_by_cfg[(rm, ef)] = bn
                    if bestn is None or bn['AIC'] < bestn['AIC']:
                        bestn = bn
        if besty is None:
            continue
        is_bnd_lo = abs(besty['m'] - M_MIN)/M_MIN < 0.01           # r_c ~ 800 (upper wall)
        is_bnd_hi = abs(besty['m'] - m_top)/m_top < 0.01           # r_c ~ 1/m_top (new lower wall)
        bn_same = nfw_by_cfg.get((besty['rmin'], besty['ef']))
        dAIC = besty['AIC'] - bn_same['AIC'] if bn_same is not None else np.nan
        out[gal] = dict(m=besty['m'], rc=(np.nan if is_bnd_lo else 1.0/besty['m']),
                        AIC=besty['AIC'], chi2_pt=besty['chi2_pt'], dAIC=dAIC,
                        is_bnd_lo=is_bnd_lo, is_bnd_hi=is_bnd_hi,
                        rmin=besty['rmin'], ef=besty['ef'])
    return out


# ---------- (1) regression gate: fiducial grid unchanged ----------
print("Regression gate: fiducial grid (m in [0.00125, 0.5], r_c in [2, 800]) ...", flush=True)
fid = fit_all(m_grid_fid, M_MAX_FID)
n_fin = sum(not v['is_bnd_lo'] for v in fid.values())
n_bnd = sum(v['is_bnd_lo'] for v in fid.values())
rc_fin = np.array([v['rc'] for v in fid.values() if not v['is_bnd_lo']])
bin25 = int(np.sum((rc_fin >= 2.0) & (rc_fin < 5.0)))
p10 = np.percentile(rc_fin, 10)
reg_ok = (n_fin == 101 and n_bnd == 74 and bin25 == 26)
print(f"  finite r_c = {n_fin} [exp 101] ; boundary = {n_bnd} [exp 74]")
print(f"  [2,5) kpc bin = {bin25} [exp 26] ; finite r_c 10th pct = {p10:.2f} kpc")
print(f"  REGRESSION GATE: {'PASS' if reg_ok else 'FAIL'}")
if not reg_ok:
    raise SystemExit("Regression gate FAILED - not proceeding to the variant.")


# ---------- (2) variant: extended grid ----------
print(f"\nVariant: extended grid (m up to {m_grid_ext[-1]:.2f} kpc^-1, "
      f"r_c down to {1.0/m_grid_ext[-1]:.3f} kpc; {len(m_grid_ext)} points, "
      f"fiducial 140 are an exact subset) ...", flush=True)
ext = fit_all(m_grid_ext, m_grid_ext[-1])

# ---------- (3) per-galaxy comparison + classification ----------
STEP = 10.0**dstep - 1.0                                   # one grid step in m (~4.4%)
recs = []
for gal in fid:
    fv, ev = fid[gal], ext[gal]
    rc_f = fv['rc']; rc_e = ev['rc']
    # only classify FINITE galaxies (upper-wall boundary galaxies are the opposite edge)
    if fv['is_bnd_lo']:
        cls = 'BOUNDARY_UPPER'                              # r_c ~ 800, unrelated to the floor
    elif ev['is_bnd_hi']:
        cls = 'CENSORED_NEWWALL'                            # escaped and pinned at the new m edge
    elif (not np.isnan(rc_e)) and rc_e < 2.0:
        cls = 'CENSORED'                                    # migrated below the old 2 kpc wall
    elif (not np.isnan(rc_e)) and abs(np.log10(ev['m']) - np.log10(fv['m'])) < dstep/2:
        cls = 'STABLE'                                      # optimum unchanged (< 1 grid step)
    else:
        cls = 'MOVED'                                       # moved but stayed >= 2 kpc (should be rare)
    recs.append(dict(Galaxy=gal, m_fid=fv['m'], m_ext=ev['m'],
                     rc_fid=rc_f, rc_ext=rc_e,
                     AIC_yuk_fid=fv['AIC'], AIC_yuk_ext=ev['AIC'],
                     dAIC_yuk=ev['AIC'] - fv['AIC'],        # <0 = extended grid improved the fit
                     dAIC_nfw_fid=fv['dAIC'], dAIC_nfw_ext=ev['dAIC'],
                     in_25bin_fid=(not fv['is_bnd_lo']) and (2.0 <= rc_f < 5.0),
                     leaves_25bin=(not fv['is_bnd_lo']) and (2.0 <= rc_f < 5.0)
                                  and (np.isnan(rc_e) or not (2.0 <= rc_e < 5.0)),
                     is_bnd_lo=fv['is_bnd_lo'], is_bnd_hi_ext=ev['is_bnd_hi'],
                     classification=cls))
res = pd.DataFrame(recs).sort_values('rc_fid', na_position='last')
res.to_csv(str(RESULTS_DIR)+'/rc_floor.csv', index=False)

# ---------- summary ----------
fin = res[~res['is_bnd_lo']]
bin_fid = fin[(fin['rc_fid'] >= 2.0) & (fin['rc_fid'] < 5.0)]
censored = fin[fin['classification'].isin(['CENSORED', 'CENSORED_NEWWALL'])]
cens_in_bin = bin_fid[bin_fid['classification'].isin(['CENSORED', 'CENSORED_NEWWALL'])]
rc_fin_ext = fin['rc_ext'].values
rc_fin_ext = rc_fin_ext[~np.isnan(rc_fin_ext)]

print("\n" + "="*68)
print("SUMMARY: r_c lower-boundary censoring (m_max variant)")
print("="*68)
print(f"  finite-r_c galaxies                : {len(fin)}")
print(f"  [2,5) bin (fiducial)               : {len(bin_fid)}")
print(f"  CENSORED overall (r_c_ext < 2 kpc) : {len(censored)}  "
      f"({100*len(censored)/len(fin):.0f}% of finite)")
print(f"  CENSORED within the [2,5) bin      : {len(cens_in_bin)} of {len(bin_fid)}")
print(f"    -> of these, pinned at NEW wall  : {int((cens_in_bin['classification']=='CENSORED_NEWWALL').sum())}")
print(f"  STABLE within the [2,5) bin        : {int((bin_fid['classification']=='STABLE').sum())}")
if len(censored):
    print(f"  median dAIC_yuk for CENSORED        : {censored['dAIC_yuk'].median():+.2f} "
          f"(negative = extended grid improved Yukawa fit)")
print(f"  finite-r_c 10th pct: fiducial {np.percentile(fin['rc_fid'].dropna(),10):.2f} kpc"
      f"  -> extended {np.percentile(rc_fin_ext,10):.2f} kpc")
print(f"  finite-r_c span:  fiducial [{np.nanmin(fin['rc_fid']):.2f}, {np.nanmax(fin['rc_fid']):.1f}]"
      f"  -> extended [{np.nanmin(rc_fin_ext):.3f}, {np.nanmax(rc_fin_ext):.1f}] kpc")

frac = len(cens_in_bin)/len(bin_fid) if len(bin_fid) else 0.0
print("\nPRE-REGISTERED READINGS (verbatim):")
print("  - Mostly STABLE => existing histogram robust; one-sentence robustness")
print("    note suffices.")
print("  - Substantial CENSORED fraction => update histogram/percentiles; note the")
print("    r_c span WIDENS, strengthening the non-universality failure mode. Either")
print("    outcome leaves the paper's verdict intact; this gate fixes an asymmetry,")
print("    not a conclusion.")
verdict = ("MOSTLY STABLE" if frac < 0.25 else "SUBSTANTIAL CENSORED FRACTION")
print(f"\n  OBSERVED: {len(cens_in_bin)}/{len(bin_fid)} of the [2,5) bin censored "
      f"({100*frac:.0f}%) -> {verdict}")
print(f"\nsaved -> {RESULTS_DIR}/rc_floor.csv")
