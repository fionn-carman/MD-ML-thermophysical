#!/usr/bin/env python
"""
fig_kappa_convergence_8mol.png : kappa vs trajectory length (2x4 grid), 40 C.
Same layout/style as fig_convergence_8mol.png (make_8mol_figs.py).
  orig 4: flux_acf_L{L} from TDM_40C_100C_analysis/acf_<mol>_T313.15.npz with the
          locked ACF-death window estimator (kap_death, make_figs_revised.py --
          inlined here because that module runs on import)
  new 4 : kappa_read (analyse_40C.py) applied to acf_heatflux.npz at each L.
Kappa error bars are replica standard deviations.
"""
import json, os, sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
ORIG = "/Users/fionncarman/Desktop/HIGH_THROUGHPUT_STUDIES/TDM_40C_100C_analysis"
OUT = os.path.join(HERE, "figures")

sys.path.insert(0, HERE)
from analyse_40C import kappa_read
from make_8mol_figs import MOLS  # 8-molecule master table (group-ordered)

# ---- locked orig-4 estimator (verbatim from make_figs_revised.py) -----------
KB = 1.3806504e-23
A2M = 1e-10
FS2S = 1e-15
KCAL2J = 4184.0 / 6.02214076e23
CT = KCAL2J**2 / FS2S / A2M


def kap_run(acf, V, T, dt):
    return cumulative_trapezoid(acf.astype(float), dx=dt, initial=0.) * CT / (KB * T * T * V)


def kap_death(acfs, V, T, dt):
    Cn = acfs.mean(0); cn = Cn / Cn[0]; nf = cn[int(30 * 1000 / dt):].std()
    sw = max(int(1 * 1000 / dt), 1); ac = np.convolve(np.abs(cn), np.ones(sw) / sw, mode="same")
    hold = int(5 * 1000 / dt); tC = np.arange(len(cn)) * dt / 1000.; tdeath = tC[-1]
    for i in range(int(0.4 * 1000 / dt), len(cn) - hold):
        if (ac[i:i + hold] < 2 * nf).all():
            tdeath = tC[i]; break
    w0, w1 = tdeath, tdeath + 10.
    K = np.array([kap_run(f, V, T, dt) for f in acfs]); a, b = int(w0 * 1000 / dt), int(w1 * 1000 / dt)
    per = K[:, a:b].mean(1)
    return float(per.mean()), float(per.std(ddof=1))


def kap_curve(key, src):
    """[(L, kap, kap_err)] at 40 C."""
    if src == "orig":
        z = np.load(os.path.join(ORIG, f"acf_{key}_T313.15.npz"))
        V = json.load(open(os.path.join(ORIG, f"tdm_{key}_T313.15.json")))["mean_volume_A3"]
        dt = float(z["dt_fs"])
        Ls = sorted(int(k.split("L")[1]) for k in z.files if k.startswith("flux_acf_L"))
        return [(L, *kap_death(z[f"flux_acf_L{L}"], V, 313.15, dt)) for L in Ls]
    z = np.load(os.path.join(PIPE, "results", key, "T313.15K", "acf_heatflux.npz"))
    Ls = sorted([k for k in z.files if k.startswith("L")], key=lambda x: int(x[1:]))
    return [(int(L[1:]), *kappa_read(z, L)[:2]) for L in Ls]


def main():
    fig, axs = plt.subplots(2, 4, figsize=(16, 7)); axs = axs.ravel()
    for ax, (key, disp, smi, src, grp, exp40, exp100) in zip(axs, MOLS):
        cc = kap_curve(key, src)
        L = [c[0] for c in cc]; y = [c[1] for c in cc]; e = [c[2] for c in cc]
        col = "C0" if src == "orig" else "C2"
        ax.errorbar(L, y, yerr=e, fmt="o-", color=col, lw=1.8, ms=6, capsize=3, zorder=5,
                    label="MD $\\kappa$ (orig.)" if src == "orig" else "MD $\\kappa$ (new)")
        if exp40[1] is not None:
            ax.axhline(exp40[1], color="C3", ls="--", lw=1.3, alpha=.8, label=f"exp {exp40[1]:.3f}")
        ax.set_title(disp, fontsize=9.5)
        ax.set_xlabel("trajectory length (ns)")
        ax.set_ylabel("$\\kappa$ (W m$^{-1}$K$^{-1}$)")
        ax.set_xticks(range(1, 9))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Green–Kubo thermal conductivity convergence vs trajectory length — 40 °C, 10 replicas", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(OUT, "fig_kappa_convergence_8mol.png")
    fig.savefig(p, dpi=160); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
