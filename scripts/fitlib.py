"""Shared fitting machinery for the SPARC three-model comparison.

Single source of truth for the data loading, error model, per-galaxy fits, and
grid definitions used by:
  - intrinsic_scatter_comparison.py
  - a0_profile_likelihood.py   (gate G1)
  - heldout_validation.py      (gate G2)

The physics is identical to nuisance_comparison.py / intrinsic_scatter_
comparison.py; this module just factors it out so the scripts import rather
than duplicate it. The regression (old floor) error model is selected per call
via the `regression` argument (no module-level global).

Error model (per inclination-grid point, shape (NI, N)):
    regression: sigma = max(eV*s, 6.0)                        (old floor, EF=6)
    else:       sigma^2 = (eV*s)^2 + (f_int*Vobs*s)^2         (EF=0)
with s = sin(i0)/sin(i) the inclination rescale factor.
"""
import numpy as np, pandas as pd
from _paths import MRT, T1, require

KPC_M = 3.0857e19
KM = 1e6/KPC_M

LOGMU = np.linspace(-0.4, 0.4, 41); MUG = 10.0**LOGMU
PMU = (LOGMU/0.1)**2
ND, NI = 9, 9                                    # grid points for d and i (+-3 sigma)

# intrinsic-scatter grids (fraction of Vobs). Yukawa needs the wider one because
# it rails at the 0.15 ceiling of the base grid.
FINT_COARSE = np.round(np.arange(16)*0.01, 4)        # 0.00 .. 0.15
FINT_COARSE_YUK = np.round(np.arange(51)*0.01, 4)    # 0.00 .. 0.50

m_grid  = np.logspace(np.log10(0.00125), np.log10(0.5), 140)
rs_grid = np.logspace(np.log10(0.5), np.log10(200.0), 80)


def nu(y):
    return 1.0/(1.0 - np.exp(-np.sqrt(np.maximum(y, 1e-30))))

yuk = lambda r, m: (1 - np.exp(-2*m*r))/np.maximum(r, 1e-12)

def nfw(r, rs):
    x = r/rs
    return (np.log(1 + x) - x/(1 + x))/np.maximum(r, 1e-12)


def load_gals(verbose=True):
    """Parse SPARC Table 1 + MassModels and build the per-galaxy record list."""
    require(T1, "Download SPARC_Lelli2016c.mrt (Table 1) from "
               "https://astroweb.case.edu/SPARC/ and place it in data/.")
    require(MRT, "Place MassModels_Lelli2016c.mrt (SPARC) in data/.")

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
    if verbose:
        print(f"Table 1 parsed: {len(t1)} galaxies")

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
    df = pd.DataFrame(rows, columns=['ID', 'R', 'Vobs', 'eV', 'Vgas', 'Vdisk', 'Vbul'])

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
                         sfac=sfac, Q=m['Q'], inc0=m['inc'],
                         sd=sd, si=si,            # for the G1 continuous polish priors
                         Vmax=float(g['Vobs'].max())))
    if verbose:
        print(f"galaxies matched: {len(gals)}")
    return gals


def sig_of(G, f_int, regression=False):
    """Per-(inclination, radius) total sigma, shape (NI, N)."""
    s = G['sfac'][:, None]                        # (I,1)
    eVs = G['eV'][None, :] * s                     # (I,N)
    if regression:
        return np.maximum(eVs, 6.0)                # old floor model
    Vos = G['Vo'][None, :] * s                     # (I,N) observed velocity, rescaled
    return np.sqrt(eVs**2 + (f_int * Vos)**2)


def rar_gal(G, a0, f_int, regression=False):
    """min over (mu,d,i) of data -2lnL + priors; returns (nll_data, chi2pt)."""
    r, Vo = G['r'], G['Vo']
    Vo_i = Vo[None, :] * G['sfac'][:, None]                      # (I,N)
    sig_i = sig_of(G, f_int, regression)                        # (I,N)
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


def kern_gal(G, grid, kfun, f_int, regression=False):
    """Best over (kernel scale, mu, d, i); returns (nll_data, chi2pt, B>0)."""
    r, Vo = G['r'], G['Vo']
    Vo_i = Vo[None, :] * G['sfac'][:, None]                      # (I,N)
    sig_i = sig_of(G, f_int, regression)                        # (I,N)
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


def rar_total(gals, a0, f, regression=False):
    return sum(rar_gal(G, a0, f, regression)[0] for G in gals)

def kern_total(gals, grid, kfun, f, regression=False):
    return sum(kern_gal(G, grid, kfun, f, regression)[0] for G in gals)


def sigma1_a0(a0_grid, prof):
    """~1-sigma a0 range from Delta(total -2lnL)=1 along the a0 axis (grid step)."""
    ib = int(np.argmin(prof))
    lo = hi = a0_grid[ib]
    for k in range(ib, -1, -1):
        if prof[k] - prof[ib] > 1:
            lo = a0_grid[k]; break
    for k in range(ib, len(a0_grid)):
        if prof[k] - prof[ib] > 1:
            hi = a0_grid[k]; break
    return a0_grid[ib], lo, hi


# ===================================================================
# G1-ONLY continuous nuisance polish.
#
# The grid MAP over (mu, d, i) makes the RAR total -2lnL a noisy staircase in
# a0 (adjacent-cell flips ~ +-10 units), which swamps the Delta=1 level and
# makes a fine-grid profile interval meaningless. For the a0 profile-likelihood
# gate ONLY, each galaxy's nuisances are polished continuously: take the grid
# MAP cell as the start, then L-BFGS-B on the SAME objective (data -2lnL +
# Gaussian priors) bounded to the adjacent grid cell. This removes the
# quantization noise. The main pipeline (rar_gal/kern_gal/*_total) does NOT
# call these; its grid results are unchanged and reproduce bit-for-bit.
# ===================================================================

def _rar_grid_argmin(G, a0, f_int, regression=False):
    """Grid MAP over (mu,d,i); returns (data_nll, (mu_idx, d_idx, i_idx))."""
    r, Vo = G['r'], G['Vo']
    Vo_i = Vo[None, :] * G['sfac'][:, None]
    sig_i = sig_of(G, f_int, regression)
    gbar = (G['Vg2'][None, :] + MUG[:, None]*G['S'][None, :])/r[None, :]*KM
    gbar = np.maximum(gbar, 1e-15)
    gpred = gbar*nu(gbar/a0)
    Vp = np.sqrt(gpred[:, None, :]*G['dgrid'][None, :, None]*r[None, None, :]/KM)
    res = (Vo_i[None, None, :, :] - Vp[:, :, None, :])/sig_i[None, None, :, :]
    nll = np.sum(res**2, axis=3) + np.sum(np.log(2*np.pi*sig_i**2), axis=1)[None, None, :]
    obj = nll + PMU[:, None, None] + G['pd_'][None, :, None] + G['pi_'][None, None, :]
    k = np.unravel_index(np.argmin(obj), obj.shape)     # (mu_idx, d_idx, i_idx)
    return float(nll[k]), k


def _rar_cont(G, a0, f_int, log10mu, d, i_deg, regression=False):
    """Continuous (data_nll, prior) for one galaxy at continuous (mu,d,i).
    Reduces to the grid cell value when (log10mu,d,i_deg) sit on a grid node."""
    mu = 10.0**log10mu
    s = np.sin(np.radians(G['inc0']))/np.sin(np.radians(i_deg))
    r, Vo, eV, Vg2, S = G['r'], G['Vo'], G['eV'], G['Vg2'], G['S']
    Vo_i = Vo*s
    eVs = eV*s
    if regression:
        sig2 = np.maximum(eVs, 6.0)**2
    else:
        sig2 = eVs**2 + (f_int*Vo*s)**2
    sig2 = np.maximum(sig2, 1e-12)
    gbar = np.maximum((Vg2 + mu*S)/r*KM, 1e-15)
    gpred = gbar*nu(gbar/a0)
    Vp = np.sqrt(np.maximum(gpred*d*r/KM, 0.0))
    dnll = float(np.sum((Vo_i - Vp)**2/sig2 + np.log(2*np.pi*sig2)))
    prior = (log10mu/0.1)**2 + ((d-1)/G['sd'])**2 + ((i_deg-G['inc0'])/G['si'])**2
    return dnll, prior


def rar_gal_polish(G, a0, f_int, regression=False, x0=None):
    """Data -2lnL for one galaxy with continuously-polished nuisances (G1 only).

    Continuous L-BFGS-B on (log10 mu, d, i) over the FULL nuisance range, seeded
    either at the grid MAP cell (x0=None) or at a warm-start point x0 (the same
    galaxy's solution at the previous a0). Warm-starting over the a0 sequence
    keeps each galaxy in a single likelihood basin, which is what makes the
    total profile smooth -- an adjacent-cell (+-1) bound was verified NOT to
    remove the cell-flip noise, because the per-galaxy MAP cell hops between
    separated basins. Returns (data_nll, x_opt) so the caller can warm-start.
    """
    from scipy.optimize import minimize
    if x0 is None:
        _, (mi, di, ii) = _rar_grid_argmin(G, a0, f_int, regression)
        x0 = [LOGMU[mi], float(G['dgrid'][di]), float(G['igrid'][ii])]
    bounds = [(-0.4, 0.4),
              (float(G['dgrid'][0]), float(G['dgrid'][-1])),
              (float(G['igrid'][0]), float(G['igrid'][-1]))]
    obj = lambda x: sum(_rar_cont(G, a0, f_int, x[0], x[1], x[2], regression))
    try:
        r = minimize(obj, x0, method='L-BFGS-B', bounds=bounds,
                     options={'ftol': 1e-11, 'gtol': 1e-9})
        xx = list(r.x) if obj(r.x) <= obj(x0) else list(x0)
    except Exception:
        xx = list(x0)
    return _rar_cont(G, a0, f_int, xx[0], xx[1], xx[2], regression)[0], xx


def rar_total_polish(gals, a0, f_int, regression=False, warm=None):
    """Polished RAR total. `warm` (dict id(G)->x) is read for seeds and updated
    in place with each galaxy's new solution, enabling warm-starts across a0."""
    tot = 0.0
    for G in gals:
        x0 = warm.get(id(G)) if warm is not None else None
        dnll, xx = rar_gal_polish(G, a0, f_int, regression, x0=x0)
        if warm is not None:
            warm[id(G)] = xx
        tot += dnll
    return tot
