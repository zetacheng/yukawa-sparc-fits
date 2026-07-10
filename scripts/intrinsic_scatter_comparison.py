"""Three-model comparison (RAR single-a0, Yukawa, NFW) with a global intrinsic
-scatter parameter in the likelihood, dropping the arbitrary velocity error
floor.

Extends nuisance_comparison.py (Table-1/MassModels parsing, nuisance grids and
model definitions are copied from it). The only physics change is the noise
model: instead of a floor sigma = max(eV*s, EF), each model carries a single
GLOBAL fractional intrinsic scatter f_int >= 0,

    sigma_tot_i^2 = (eV_i * s)^2 + (f_int * Vobs_i * s)^2,   EF = 0,

with s = sin(i0)/sin(i) the inclination rescale factor (same as in
nuisance_comparison.py) and Vobs_i the OBSERVED velocity (data, identical noise
model across models for AIC comparability). The Gaussian -2lnL uses sigma_tot
everywhere, including the sum of log(2*pi*sigma^2) terms that penalize
inflating f_int; the V^2-space WLS weights for the kernel B-solve use
w = 1/sigma_tot^2.

Fitting:
  RAR    : 2D global grid over (a0, f_int), then one 11x11 refinement.
  Yukawa : own global f_int (1D grid + 1D refinement); per-galaxy (m, mu, d, i).
           Uses an extended f_int grid (0..0.50): on the base 0..0.15 grid the
           Yukawa f_int rails at the ceiling, so it is scanned wider until it
           converges interior. RAR and NFW keep the base grid (both interior).
  NFW    : own global f_int (1D grid + 1D refinement); per-galaxy (rs, mu, d, i).

AIC totals: common per-galaxy nuisances (mu, d, i) = 3n for all models; kernel
models add scale + B-if-positive per galaxy; PLUS global parameters
RAR +2 (a0, f_int), Yukawa +1, NFW +1.

Run:
  python intrinsic_scatter_comparison.py               # intrinsic-scatter run
  python intrinsic_scatter_comparison.py --regression  # old floor model (EF=6,
                                                        # f_int=0) regression check
Output: results/intrinsic_scatter_comparison.csv
"""
import sys
import numpy as np, pandas as pd
from _paths import MRT, T1, RESULTS_DIR, require

require(T1, "Download SPARC_Lelli2016c.mrt (Table 1) from "
           "https://astroweb.case.edu/SPARC/ and place it in data/.")
require(MRT, "Place MassModels_Lelli2016c.mrt (SPARC) in data/.")

REGRESSION = "--regression" in sys.argv[1:]
KPC_M = 3.0857e19
KM = 1e6/KPC_M

LOGMU = np.linspace(-0.4, 0.4, 41); MUG = 10.0**LOGMU
PMU = (LOGMU/0.1)**2
ND, NI = 9, 9   # grid points for d and i (+-3 sigma)

# intrinsic-scatter grid (fraction of Vobs); coarse then one 1-step refinement.
# RAR and NFW use the base grid (both converge well inside it). Yukawa needs a
# wider grid: on the base grid its f_int rails at the 0.15 ceiling (the fixed
# Yukawa halo kernel fits the curves poorly with no error floor and wants a
# large intrinsic scatter), so it is scanned on an extended grid to 0.50.
FINT_COARSE = np.round(np.arange(16)*0.01, 4)        # 0.00 .. 0.15 step 0.01
FINT_COARSE_YUK = np.round(np.arange(51)*0.01, 4)    # 0.00 .. 0.50 step 0.01

# ---- parse Table 1 (whitespace-delimited data rows) ----
t1 = {}
for line in open(T1, encoding='latin-1', errors='replace'):
    p = line.split()
    if len(p) < 18:
        continue
    try:
        D = float(p[2]); eD = float(p[3])
        inc = float(p[5]); einc = float(p[6])
        Q = int(p[17])
        t1[p[0]] = dict(D=D, eD=eD, inc=inc, einc=einc, Q=Q)
    except (ValueError, IndexError):
        continue
print(f"Table 1 parsed: {len(t1)} galaxies")

# ---- parse MassModels ----
rows = []
for line in open(MRT, encoding='latin-1', errors='replace'):
    p = line.strip().split()
    if len(p) < 8:
        continue
    try:
        float(p[1])
        rows.append((p[0], float(p[2]), float(p[3]), float(p[4]),
                     float(p[5]), float(p[6]), float(p[7])))
    except (ValueError, IndexError):
        continue
df = pd.DataFrame(rows, columns=['ID','R','Vobs','eV','Vgas','Vdisk','Vbul'])

gals = []
for gal, g in df.groupby('ID', sort=False):
    if gal not in t1:
        continue
    g = g[g['R'] > 0].sort_values('R')
    if len(g) < 3:
        continue
    m = t1[gal]
    sd = max(m['eD']/m['D'], 0.01)
    dgrid = np.linspace(max(0.2, 1-3*sd), 1+3*sd, ND)
    si = max(m['einc'], 0.5)
    igrid = np.clip(np.linspace(m['inc']-3*si, m['inc']+3*si, NI), 10.0, 90.0)
    sfac = np.sin(np.radians(m['inc']))/np.sin(np.radians(igrid))   # (NI,)
    gals.append(dict(gal=gal, r=g['R'].values, Vo=g['Vobs'].values,
                     eV=g['eV'].values, Vg2=g['Vgas'].values**2,
                     S=g['Vdisk'].values**2 + g['Vbul'].values**2,
                     dgrid=dgrid, pd_=((dgrid-1)/sd)**2,
                     igrid=igrid, pi_=((igrid-m['inc'])/si)**2,
                     sfac=sfac, Q=m['Q'], inc0=m['inc']))
print(f"galaxies matched: {len(gals)}"
      f"{'  [REGRESSION: EF=6 floor, f_int=0]' if REGRESSION else '  [intrinsic scatter, EF=0]'}")

def nu(y): return 1.0/(1.0 - np.exp(-np.sqrt(np.maximum(y, 1e-30))))
yuk = lambda r, m: (1 - np.exp(-2*m*r))/np.maximum(r, 1e-12)
def nfw(r, rs):
    x = r/rs
    return (np.log(1 + x) - x/(1 + x))/np.maximum(r, 1e-12)
m_grid  = np.logspace(np.log10(0.00125), np.log10(0.5), 140)
rs_grid = np.logspace(np.log10(0.5), np.log10(200.0), 80)


def sig_of(G, f_int):
    """Per-(inclination, radius) total sigma, shape (NI, N)."""
    s = G['sfac'][:, None]                       # (I,1)
    eVs = G['eV'][None, :] * s                    # (I,N)
    if REGRESSION:
        return np.maximum(eVs, 6.0)               # old floor model
    Vos = G['Vo'][None, :] * s                    # (I,N) observed velocity, rescaled
    return np.sqrt(eVs**2 + (f_int * Vos)**2)


def rar_gal(G, a0, f_int):
    """min over (mu,d,i) of data nll + priors; returns (nll_data, chi2pt)."""
    r, Vo = G['r'], G['Vo']
    Vo_i = Vo[None, :] * G['sfac'][:, None]                      # (I,N)
    sig_i = sig_of(G, f_int)                                     # (I,N)
    gbar = (G['Vg2'][None, :] + MUG[:, None]*G['S'][None, :])/r[None, :]*KM  # (M,N)
    gbar = np.maximum(gbar, 1e-15)
    gpred = gbar*nu(gbar/a0)                                     # (M,N)
    Vp = np.sqrt(gpred[:, None, :]*G['dgrid'][None, :, None]*r[None, None, :]/KM)  # (M,D,N)
    res = (Vo_i[None, None, :, :] - Vp[:, :, None, :])/sig_i[None, None, :, :]     # (M,D,I,N)
    nll = np.sum(res**2, axis=3) + np.sum(np.log(2*np.pi*sig_i**2), axis=1)[None, None, :]
    obj = nll + PMU[:, None, None] + G['pd_'][None, :, None] + G['pi_'][None, None, :]
    k = np.unravel_index(np.argmin(obj), obj.shape)
    chi2 = np.sum(((Vo_i[k[2]] - Vp[k[0], k[1]])/sig_i[k[2]])**2)
    return nll[k], chi2/len(r)


def kern_gal(G, grid, kfun, f_int):
    """Best over (kernel scale, mu, d, i); returns (nll_data, chi2pt, B>0)."""
    r, Vo = G['r'], G['Vo']
    Vo_i = Vo[None, :] * G['sfac'][:, None]                      # (I,N)
    sig_i = sig_of(G, f_int)                                     # (I,N)
    w_i = 1.0/sig_i**2
    X = np.array([kfun(r, km) for km in grid])
    xm = np.max(np.abs(X), axis=1, keepdims=True)
    Xn = np.where(xm > 0, X/np.maximum(xm, 1e-300), X)          # (K,N)
    y = Vo_i[None, :, :]**2 - G['dgrid'][:, None, None]*G['Vg2'][None, None, :]  # (D,I,N)
    S_d = G['dgrid'][:, None]*G['S'][None, :]                    # (D,N)
    c_xy = np.einsum('kn,din->kdi', Xn, w_i[None, :, :]*y)
    c_xs = np.einsum('kn,in,dn->kdi', Xn, w_i, S_d)
    c_xx = np.einsum('kn,in,kn->ki', Xn, w_i, Xn)
    best = None
    for mi, mu in enumerate(MUG):
        B = np.clip((c_xy - mu*c_xs)/np.maximum(c_xx, 1e-300)[:, None, :], 0, 1e30)  # (K,D,I)
        Vm2 = (G['dgrid'][None, :, None, None]*(G['Vg2'][None, None, None, :] +
               mu*G['S'][None, None, None, :]) + B[:, :, :, None]*Xn[:, None, None, :])
        Vm = np.sqrt(np.maximum(Vm2, 0))                        # (K,D,I,N)
        res = (Vo_i[None, None, :, :] - Vm)/sig_i[None, None, :, :]
        nll = np.sum(res**2, axis=3) + np.sum(np.log(2*np.pi*sig_i**2), axis=1)[None, None, :]
        obj = nll + PMU[mi] + G['pd_'][None, :, None] + G['pi_'][None, None, :]
        k = np.unravel_index(np.argmin(obj), obj.shape)
        if best is None or obj[k] < best[0]:
            chi2 = np.sum(((Vo_i[k[2]] - Vm[k])/sig_i[k[2]])**2)
            best = (obj[k], nll[k], chi2/len(G['r']), bool(B[k] > 0))
    return best[1], best[2], best[3]


def rar_total(a0, f):
    return sum(rar_gal(G, a0, f)[0] for G in gals)

def kern_total(grid, kfun, f):
    return sum(kern_gal(G, grid, kfun, f)[0] for G in gals)


def sigma1_a0(a0_grid, prof):
    """~1-sigma a0 range from Delta(total -2lnL)=1 along the a0 axis."""
    ib = int(np.argmin(prof))
    lo = hi = a0_grid[ib]
    for k in range(ib, -1, -1):
        if prof[k] - prof[ib] > 1:
            lo = a0_grid[k]; break
    for k in range(ib, len(a0_grid)):
        if prof[k] - prof[ib] > 1:
            hi = a0_grid[k]; break
    return a0_grid[ib], lo, hi


# ================= global fits =================
if REGRESSION:
    # Old floor error model (EF=6, f_int=0): reproduce nuisance_comparison.py 6.
    a0_grid = np.logspace(np.log10(0.5e-10), np.log10(2.5e-10), 25)
    profR = np.array([rar_total(a0, 0.0) for a0 in a0_grid])
    a0_best, a0_lo, a0_hi = sigma1_a0(a0_grid, profR)
    fR = fY = fN = 0.0
    fR0_tot = profR.min(); fRfit_tot = profR.min()   # no f_int freedom
    fY0_tot = fYfit_tot = fN0_tot = fNfit_tot = None  # G3 not applicable
    print(f"[regression] a0 = {a0_best:.3e}  (1sig [{a0_lo:.2e},{a0_hi:.2e}])")
else:
    # ---- RAR: 2D coarse grid over (a0, f_int) ----
    A0c = np.logspace(np.log10(0.6e-10), np.log10(2.2e-10), 21)
    print("RAR coarse grid (21 x 16) ...", flush=True)
    TR = np.array([[rar_total(a0, f) for f in FINT_COARSE] for a0 in A0c])  # (21,16)
    ia, jf = np.unravel_index(int(np.argmin(TR)), TR.shape)
    # one 11x11 refinement, +-1 coarse step around the minimum
    ia_lo, ia_hi = max(ia-1, 0), min(ia+1, len(A0c)-1)
    jf_lo, jf_hi = max(jf-1, 0), min(jf+1, len(FINT_COARSE)-1)
    A0r = np.logspace(np.log10(A0c[ia_lo]), np.log10(A0c[ia_hi]), 11)
    Fr  = np.linspace(FINT_COARSE[jf_lo], FINT_COARSE[jf_hi], 11)
    print("RAR refine grid (11 x 11) ...", flush=True)
    TRr = np.array([[rar_total(a0, f) for f in Fr] for a0 in A0r])
    iar, jfr = np.unravel_index(int(np.argmin(TRr)), TRr.shape)
    a0_best, fR = A0r[iar], Fr[jfr]
    # a0 1-sigma at fixed best f_int (profile over the coarse a0 span)
    profR = np.array([rar_total(a0, fR) for a0 in A0c])
    _, a0_lo, a0_hi = sigma1_a0(A0c, profR)
    # G3 helpers for RAR
    fR0_tot = min(rar_total(a0, 0.0) for a0 in A0c)   # best total at f_int=0
    fRfit_tot = float(TRr[iar, jfr])
    print(f"RAR: a0={a0_best:.3e} (1sig [{a0_lo:.2e},{a0_hi:.2e}]), f_int={fR:.3f}", flush=True)

    def scan_kernel(grid, kfun, name, fcoarse):
        tc = np.array([kern_total(grid, kfun, f) for f in fcoarse])
        jb = int(np.argmin(tc))
        print(f"  {name} coarse argmin at f={fcoarse[jb]:.2f} "
              f"(min index {jb}/{len(fcoarse)-1})", flush=True)
        jlo, jhi = max(jb-1, 0), min(jb+1, len(fcoarse)-1)
        fr = np.linspace(fcoarse[jlo], fcoarse[jhi], 11)
        tr = np.array([kern_total(grid, kfun, f) for f in fr])
        jr = int(np.argmin(tr))
        f_best = float(fr[jr])
        t_f0 = float(tc[0])            # total at f_int = 0
        t_fit = float(tr[jr])
        print(f"{name}: f_int={f_best:.3f} (total {t_fit:.0f} vs f0 {t_f0:.0f})", flush=True)
        return f_best, t_f0, t_fit

    print("Yukawa f_int scan (grid 0..0.50) ...", flush=True)
    fY, fY0_tot, fYfit_tot = scan_kernel(m_grid, yuk, "Yukawa", FINT_COARSE_YUK)
    print("NFW f_int scan (grid 0..0.15) ...", flush=True)
    fN, fN0_tot, fNfit_tot = scan_kernel(rs_grid, nfw, "NFW", FINT_COARSE)


# ================= per-galaxy at each model's global best f_int =================
recs = []
for G in gals:
    nR, cR = rar_gal(G, a0_best, fR)
    nY, cY, bY = kern_gal(G, m_grid, yuk, fY)
    nN, cN, bN = kern_gal(G, rs_grid, nfw, fN)
    recs.append(dict(Galaxy=G['gal'], Q=G['Q'], inc0=G['inc0'], N=len(G['r']),
                     nll_R=nR, chi_R=cR, nll_Y=nY, chi_Y=cY, bY=bY,
                     nll_N=nN, chi_N=cN, bN=bN))
res = pd.DataFrame(recs)
res.to_csv(str(RESULTS_DIR)+'/intrinsic_scatter_comparison.csv', index=False)


# ================= validation gates =================
def total_aic(d):
    n = len(d)
    gR = 2 if not REGRESSION else 1                 # RAR global params
    gK = 1 if not REGRESSION else 0                 # kernel global f_int
    aR = d['nll_R'].sum() + 2*(3*n + gR)
    aY = d['nll_Y'].sum() + 2*(3*n + n + d['bY'].sum() + gK)
    aN = d['nll_N'].sum() + 2*(3*n + n + d['bN'].sum() + gK)
    return aR, aY, aN

gate_msgs = []
if REGRESSION:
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
    # each model's f_int must be strictly interior to ITS OWN grid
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
    # per-galaxy NFW-vs-RAR: dAIC = nll_N - nll_R + 2*(1 + B_N>0)
    dprg = d['nll_N'] - d['nll_R'] + 2*(1 + d['bN'].astype(int))
    rar_pref = int((dprg > 2).sum())
    comp = int((dprg.abs() <= 2).sum())
    nfw_pref = int((dprg < -2).sum())
    # tail concentration: share of the total NFW-vs-RAR gap in the 10 largest |contribs|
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

if not REGRESSION:
    print("\n===== VALIDATION GATES =====")
    for msg in gate_msgs:
        print(msg)

print(f"\nsaved -> {RESULTS_DIR}/intrinsic_scatter_comparison.csv")
