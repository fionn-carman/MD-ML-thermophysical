#!/usr/bin/env python
"""
Local TDM analysis of tdm_pipeline 40 C (313.15 K) truncated-ACF output.

For each molecule reads results/<mol>/T313.15K/{acf_stress,acf_heatflux}.npz + density.json.
  eta(t)   [mPa.s] = prefactor_visc[r] * cumtrapz(C_P['L<n>'][r], dx=lag_fs)
  kappa(t) [W/m.K] = prefactor_tc[r]   * cumtrapz(C_J['L<n>'][r], dx=lag_fs)

VISCOSITY: running GK integral per replica -> replica mean; sigma/mean=0.4 cutoff;
  robust weighted (w=t^-0.5) bounded double-exp integral fit -> eta_inf (bound <=3x plateau).
  Reported at the longest truncation L; convergence eta_inf(L) also computed.
THERMAL COND: normalised heat-flux ACF -> noise floor = std over 30-330 ps;
  ACF-death t* = first lag where smoothed |C/C0| < 2*floor for 5 ps; read window [t*, t*+10 ps];
  kappa = mean over replicas of each replica's window-average; uncertainty = std across replicas.
DENSITY: fixed NVT box -> single rho per molecule.
"""
import json, os
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = 313.15
MOLS = ["cyclohexylnonane", "bis2ethylhexyl_sebacate",
        "propylheptyl_naphthalene", "tetraethyleneglycol_diethyl_ether"]
EXP = {  # 40 C: eta mPa.s, kappa W/mK, rho g/cm3  (None = not in benchmark CSV)
    "cyclohexylnonane": (2.68, 0.136, 0.805),
    "bis2ethylhexyl_sebacate": (None, None, None),
    "propylheptyl_naphthalene": (14.6, 0.21, 0.914),
    "tetraethyleneglycol_diethyl_ether": (5.5, 0.212, 1.069),
}


# ---- viscosity: TDM double-exponential integral fit ------------------------
def de_integral(t, A, alpha, tau1, tau2):
    """running GK integral (Zhang/Maginn TDM); eta_inf = A*(alpha*tau1+(1-alpha)*tau2)."""
    return A * (alpha * tau1 * (1 - np.exp(-t / tau1)) +
                (1 - alpha) * tau2 * (1 - np.exp(-t / tau2)))


def fit_eta(t_ps, eta_mean):
    """robust bounded weighted double-exp fit of running eta(t); returns eta_inf, curve, popt."""
    plateau = np.nanmax(eta_mean[t_ps > 0.3 * t_ps.max()])  # tail-region max
    p0 = [plateau / 100.0, 0.5, 5.0, 100.0]
    lb = [0.0, 0.0, 0.5, 5.0]
    ub = [3 * plateau, 1.0, 200.0, 5000.0]
    w = 1.0 / np.sqrt(np.clip(t_ps, 1.0, None))            # downweight noisy long-t tail
    try:
        popt, _ = curve_fit(de_integral, t_ps, eta_mean, p0=p0, bounds=(lb, ub),
                            sigma=1.0 / w, maxfev=200000)
    except Exception:
        return plateau, None, None
    A, al, t1, t2 = popt
    eta_inf = A * (al * t1 + (1 - al) * t2)
    return eta_inf, de_integral(t_ps, *popt), popt


def eta_inf_at_L(npz, key):
    pref = npz["prefactor_visc"]; lag = float(npz["lag_fs"])
    C = npz[key].astype(np.float64)                          # (nrep, nlag)
    runs = np.arange(C.shape[0])
    eta_r = np.array([pref[r] * cumulative_trapezoid(C[r], dx=lag, initial=0.0) for r in runs])
    t_ps = np.arange(C.shape[1]) * lag / 1000.0             # ps
    mean = eta_r.mean(0); sd = eta_r.std(0)
    # sigma/mean = 0.4 cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = sd / np.abs(mean)
    idx = np.where((t_ps > 20) & (ratio > 0.4))[0]
    cut = idx[0] if len(idx) else len(t_ps) - 1
    tc = t_ps[:cut + 1]; mc = mean[:cut + 1]
    eta_inf, _, _ = fit_eta(tc, mc)
    # per-replica eta_inf spread for uncertainty
    reps = []
    for r in runs:
        ei, _, _ = fit_eta(tc, eta_r[r][:cut + 1])
        if np.isfinite(ei):
            reps.append(ei)
    unc = np.std(reps) if reps else np.nan
    return eta_inf, unc, t_ps[cut]


# ---- thermal conductivity: ACF-death window read ---------------------------
def kappa_read(npz, key):
    pref = npz["prefactor_tc"]; lag = float(npz["lag_fs"])
    C = npz[key].astype(np.float64)                          # (nrep, nlag)
    t_ps = np.arange(C.shape[1]) * lag / 1000.0
    dt = lag / 1000.0
    win = int(round(10.0 / dt))                             # 10 ps in samples
    five = int(round(5.0 / dt))
    lo = np.searchsorted(t_ps, 30.0); hi = np.searchsorted(t_ps, 330.0)
    ks = []
    for r in range(C.shape[0]):
        c0 = C[r, 0]
        norm = C[r] / c0
        kap = pref[r] * cumulative_trapezoid(C[r], dx=lag, initial=0.0)
        floor = np.std(norm[lo:hi])
        # smooth |norm| (moving avg over 1 ps) and find sustained-below-2*floor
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
    rows = []
    conv = {}
    for mol in MOLS:
        d = os.path.join(ROOT, "results", mol, "T313.15K")
        s = np.load(os.path.join(d, "acf_stress.npz"))
        f = np.load(os.path.join(d, "acf_heatflux.npz"))
        dens = json.load(open(os.path.join(d, "density.json")))
        Ls = sorted([k for k in s.files if k.startswith("L")], key=lambda x: int(x[1:]))
        Lmax = Ls[-1]; nns = int(Lmax[1:])
        eta_inf, eta_unc, tcut = eta_inf_at_L(s, Lmax)
        kap, kap_unc, tdeath = kappa_read(f, Lmax)
        rho = dens["rho_g_cm3_mean"]
        ee, ke, re = EXP[mol]
        conv[mol] = [(int(L[1:]), *eta_inf_at_L(s, L)[:1]) for L in Ls]
        rows.append(dict(mol=mol, nns=nns, eta=eta_inf, eta_unc=eta_unc, tcut=tcut,
                        kap=kap, kap_unc=kap_unc, tdeath=tdeath, rho=rho,
                        exp_eta=ee, exp_kap=ke, exp_rho=re))

    # ---- print table ----
    def rat(m, e): return f"{m/e:.2f}x" if e else "  -  "
    print(f"\n{'molecule':<34}{'ns':>3} | {'eta_MD':>16} {'exp':>6} {'r':>6} | "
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
        seq = " ".join(f"{L}ns:{v:5.2f}" for L, v in conv[mol])
        print(f"  {mol:<34} {seq}")

    json.dump(rows, open(os.path.join(os.path.dirname(__file__), "results_40C.json"), "w"),
              indent=2, default=float)
    print(f"\nsaved -> {os.path.join(os.path.dirname(__file__),'results_40C.json')}")


if __name__ == "__main__":
    main()
