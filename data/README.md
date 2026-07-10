# Data

| File | Provenance |
|------|-----------|
| `MassModels_Lelli2016c.mrt` | SPARC mass models for 175 disk galaxies, Lelli, McGaugh & Schombert (2016), AJ 152, 157. Public dataset from the [SPARC database](http://astroweb.cwru.edu/SPARC/). |
| `SPARC_Lelli2016c.mrt` | SPARC Table 1 (Galaxy Sample): distances, inclinations and their errors (`e_D`, `e_Inc`), Hubble type, quality flag, etc., for the same 175 galaxies. Source: <https://astroweb.case.edu/SPARC/>. Used by `nuisance_comparison.py` for the distance and inclination Gaussian priors. |
| `summary_v2.csv` | Per-galaxy Yukawa-vs-NFW fit summary (175 rows). Best-fit core radius `best_rc`, mass-to-light `best_mu`, χ²/pt, AIC comparison, etc. Produced by the fiducial fitting pipeline. |

`summary_v2.csv` columns used downstream: `Galaxy`, `is_boundary`, `best_rc`,
`best_mu`, `best_chi2_pt`.

The scripts read these from `data/` by default; override with the `SPARC_MRT`,
`SUMMARY_CSV`, and `SPARC_T1` environment variables if the files live elsewhere.
