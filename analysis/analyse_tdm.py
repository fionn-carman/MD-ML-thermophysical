#!/usr/bin/env python
"""
Local TDM analysis of tdm_pipeline truncated-ACF output, temperature-general.
Usage: python analyse_tdm.py [313.15|373.15]   (default 313.15)

Reads results/<mol>/T<T>K/{acf_stress,acf_heatflux}.npz + density.json.
  eta(t)   [mPa.s] = prefactor_visc[r] * cumtrapz(C_P['L<n>'][r], dx=lag_fs)
  kappa(t) [W/m.K] = prefactor_tc[r]   * cumtrapz(C_J['L<n>'][r], dx=lag_fs)

VISCOSITY: running GK integral per replica -> replica mean; sigma/mean=0.4 cutoff;
  robust weighted (w=t^-0.5) bounded double-exp integral fit -> eta_inf.
  UNCERTAINTY = bootstrap over replicas (200 resamples of the replica set, refit the
  resampled mean each time) — the locked paper method. Per-replica fits are NOT used:
  single-replica double-exp fits are unstable and inflate the spread (propylheptyl
  naphthalene 40C gave +/-8.9 that way vs +/-1.3 by bootstrap).
THERMAL COND: normalised heat-flux ACF -> noise floor = std over 30-330 ps;
  ACF-death t* = first lag where smoothed |C/C0| < 2*floor for 5 ps; read window
  [t*, t*+10 ps]; kappa = mean over replicas of window-average; unc = replica std.
DENSITY: fixed NVT box -> single rho per molecule.
Experimental values: benchmark-CSV DYNAMIC convention (kinematic rows kv x rho;
diester rho from NIST-WTT).
"""
import json, os, sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = float(sys.argv[1]) if len(sys.argv) > 1 else 313.15
TAG = "40C" if T < 350 else "100C"
MOLS = ["cyclohexylnonane", "bis2ethylhexyl_sebacate",
        "propylheptyl_naphthalene", "tetraethyleneglycol_diethyl_ether"]
# eta_dynamic mPa.s, kappa W/mK, rho g/cm3 (benchmark CSV; diester kappa/rho from WTT)
EXP = {
    "40C": {
        "cyclohexylnonane": (2.68, 0.136, 0.805),
        "bis2ethylhexyl_sebacate": (10.70, 0.1775, 0.899),
        "propylheptyl_naphthalene": (13.34, 0.210, 0.914),
        "tetraethyleneglycol_diethyl_ether": (5.5, 0.212, 1.069),
    },
    "100C": {
        "cyclohexylnonane": (1.00, 0.128, 0.766),
        "bis2ethylhexyl_sebacate": (2.51, 0.1672, 0.8565),   # 2.93 cSt x WTT rho100
        "propylheptyl_naphthalene": (2.22, 0.199, 0.879),
        "tetraethyleneglycol_diethyl_ether": (2.20, 0.199, 1.019),
    },
}[TAG]


def de_integral(t, A, alpha, tau1, tau2):
    return A * (alpha * tau1 * (1 - np.exp(-t / tau1)) +
                (1 - alpha) * tau2 * (1 - np.exp(-t / tau2)))


def fit_eta(t_ps, eta_mean):
    tail = eta_mean[t_ps > 0.3 * t_ps.max()]
    plateau = np.nanmax(tail) if tail.size else np.nanmax(eta_mean)
    p0 = [plateau / 100.0, 0.5, 5.0, 100.0]
    lb = [0.0, 0.0, 0.5, 5.0]
    ub = [3 * plateau, 1.0, 200.0, 5000.0]
    w = 1.0 / np.sqrt(np.clip(t_ps, 1.0, None))
    try:
        popt, _ = curve_fit(de_integral, t_ps, eta_mean, p0=p0, bounds=(lb, ub),
                            sigma=1.0 / w, maxfev=200000)
    except Exception:
        return plateau
    A, al, t1, t2 = popt
    return A * (al * t1 + (1 - al) * t2)


def cut_index(t_ps, mean, sd):
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(mean) > 0, sd / np.abs(mean), 0.0)
    idx = np.where((t_ps > 20) & (ratio > 0.4))[0]
    return idx[0] if len(idx) else len(t_ps) - 1


def eta_inf_at_L(npz, key, nboot=200, seed=1):
    pref = npz["prefactor_visc"]; lag = float(npz["lag_fs"])
    C = npz[key].astype(np.float64)
    eta_r = np.array([pref[r] * cumulative_trapezoid(C[r], dx=lag, initial=0.0)
                      for r in range(C.shape[0])])
    t_ps = np.arange(C.shape[1]) * lag / 1000.0
    cut = cut_index(t_ps, eta_r.mean(0), eta_r.std(0))
    eta_inf = fit_eta(t_ps[:cut + 1], eta_r.mean(0)[:cut + 1])
    # bootstrap over replicas: resample the replica set, refit the resampled mean
    rng = np.random.default_rng(seed)
    n = eta_r.shape[0]
    boots = []
    for _ in range(nboot):
        s = eta_r[rng.integers(0, n, n)]
        c = cut_index(t_ps, s.mean(0), s.std(0, ddof=1))
        boots.append(fit_eta(t_ps[:c + 1], s.mean(0)[:c + 1]))
    boots = np.array(boots); boots = boots[np.isfinite(boots)]
    return eta_inf, float(boots.std()), t_ps[cut]


def kappa_read(npz, key):
    pref = npz["prefactor_tc"]; lag = float(npz["lag_fs"])
    C = npz[key].astype(np.float64)
    t_ps = np.arange(C.shape[1]) * lag / 1000.0
    dt = lag / 1000.0
    win = int(round(10.0 / dt)); five = int(round(5.0 / dt))
    lo = np.searchsorted(t_ps, 30.0); hi = np.searchsorted(t_ps, 330.0)
    ks = []
    for r in range(C.shape[0]):
        norm = C[r] / C[r, 0]
        kap = pref[r] * cumulative_trapezoid(C[r], dx=lag, initial=0.0)
        floor = np.std(norm[lo:hi])
        k = max(1, int(round(1.0 / dt)))
        sm = np.convolve(np.abs(norm), np.ones(k) / k, mode="same")
        below = sm < 2 * floor
        death = None
        for i in range(1, len(below) - five):
            if below[i:i + five].all():
                death = i; break
        if death is None:
            death = np.searchsorted(t_ps, 10.0)
        w0, w1 = death, min(death + win, len(kap))
        ks.append(np.mean(kap[w0:w1]))
    ks = np.array(ks)
    return ks.mean(), ks.std(), t_ps[death]


def main():
    rows = []; conv = {}
    for mol in MOLS:
        d = os.path.join(ROOT, "results", mol, f"T{T:.2f}K")
        if not os.path.isdir(d):
            print(f"[skip] {mol}: no results at {d}")
            continue
        s = np.load(os.path.join(d, "acf_stress.npz"))
        f = np.load(os.path.join(d, "acf_heatflux.npz"))
        dens = json.load(open(os.path.join(d, "density.json")))
        Ls = sorted([k for k in s.files if k.startswith("L")], key=lambda x: int(x[1:]))
        Lmax = Ls[-1]; nns = int(Lmax[1:])
        eta_inf, eta_unc, tcut = eta_inf_at_L(s, Lmax)
        kap, kap_unc, tdeath = kappa_read(f, Lmax)
        rho = dens["rho_g_cm3_mean"]
        ee, ke, re = EXP[mol]
        conv[mol] = [(int(L[1:]), eta_inf_at_L(s, L, nboot=0 or 50)[0]) for L in Ls]
        rows.append(dict(mol=mol, nns=nns, eta=eta_inf, eta_unc=eta_unc, tcut=tcut,
                         kap=kap, kap_unc=kap_unc, tdeath=tdeath, rho=rho,
                         exp_eta=ee, exp_kap=ke, exp_rho=re))

    def rat(m, e): return f"{m/e:.2f}x" if e else "  -  "
    print(f"\nT = {T} K ({TAG})")
    print(f"{'molecule':<34}{'ns':>3} | {'eta_MD':>16} {'exp':>6} {'r':>6} | "
          f"{'kappa_MD':>16} {'exp':>6} {'r':>6} | {'rho_MD':>7} {'exp':>6} {'r':>6}")
    print("-" * 130)
    for r in rows:
        eta_s = f"{r['eta']:6.2f}+/-{r['eta_unc']:4.2f}"
        kap_s = f"{r['kap']:6.3f}+/-{r['kap_unc']:5.3f}"
        print(f"{r['mol']:<34}{r['nns']:>3} | {eta_s:>16} "
              f"{('%.2f'%r['exp_eta']) if r['exp_eta'] else '  -  ':>6} {rat(r['eta'],r['exp_eta']):>6} | "
              f"{kap_s:>16} {('%.3f'%r['exp_kap']) if r['exp_kap'] else '  -  ':>6} {rat(r['kap'],r['exp_kap']):>6} | "
              f"{r['rho']:7.3f} {('%.3f'%r['exp_rho']) if r['exp_rho'] else '  -  ':>6} {rat(r['rho'],r['exp_rho']):>6}")

    print("\nViscosity convergence eta_inf(L) [mPa.s]:")
    for mol in MOLS:
        if mol not in conv:
            continue
        print(f"  {mol:<34} " + " ".join(f"{L}ns:{v:5.2f}" for L, v in conv[mol]))

    out = os.path.join(os.path.dirname(__file__), f"results_{TAG}.json")
    json.dump(rows, open(out, "w"), indent=2, default=float)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
