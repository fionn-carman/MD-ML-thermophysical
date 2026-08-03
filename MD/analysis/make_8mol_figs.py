#!/usr/bin/env python
"""
Merged 8-molecule figures: original 4 lubricants + 4 new pipeline molecules.
  fig_bar_8mol.png / fig_bar_8mol_100C.png : (a) density, (b) dynamic viscosity,
      (c) thermal conductivity — MD vs experiment vs ML(OOF), % deviations from
      experiment labelled on the MD and ML bars. No titles; journal style.
  fig_convergence_8mol.png : eta_inf vs trajectory length (2x4 grid), 40 C
  Benchmark_8mol.png       : RDKit structure grid
Exp viscosities are DYNAMIC (kinematic-flagged rows converted kv x rho); diester
kappa/rho/rho100 from NIST-WTT. MD: orig4 locked reads (results_4mol_8ns_40C.json /
results_table_reconciled.txt for 100C) + new4 from results_{40C,100C}.json
(bootstrap eta uncertainty). ML: results/oof_8mol_benchmark_dynamic.json — the
benchmark's locked-fold OOF predictions (viscosity from the dynamic-label retraining);
sebacate viscosity/density labels were added from NIST WTT (fold 4), so its OOF values
come from the fold-4 models; its TC values remain full-model out-of-sample predictions.
"""
import json, os, re
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
ORIG = "/Users/fionncarman/Desktop/HIGH_THROUGHPUT_STUDIES/TDM_40C_100C_analysis"
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)

# ---- 8-molecule master table, ORDERED BY FUNCTIONAL GROUP -------------------
# exp = (eta_dyn mPa.s, kappa W/mK, rho g/cm3) at each T; kinematic rows converted x rho.
MOLS = [
    # key, display, SMILES, source, group, exp40, exp100
    ("squalane", "Squalane", "CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", "orig", "alkanes",
     (15.06, 0.123, 0.796), (3.12, 0.115, 0.756)),
    ("cyclohexylnonane", "Nonylcyclohexane", "CCCCCCCCCC1CCCCC1", "new", "alkanes",
     (2.68, 0.136, 0.805), (1.00, 0.128, 0.766)),
    ("hexyl_diphenylheptane", "4-Hexyl-1,7-diphenylheptane", "C(c1ccccc1)CCC(CCCc1ccccc1)CCCCCC", "orig", "aromatics",
     (15.57, 0.167, 0.904), (2.79, 0.158, 0.870)),
    ("propylheptyl_naphthalene", "2-(1-Propylheptyl)naphthalene", "CCCCCCC(CCC)c1ccc2ccccc2c1", "new", "aromatics",
     (13.34, 0.210, 0.914), (2.22, 0.199, 0.879)),
    ("decyl_stearate", "Decyl stearate", "CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCC", "orig", "esters",
     (11.18, 0.160, 0.863), (3.13, 0.154, 0.832)),
    ("bis2ethylhexyl_sebacate", "Bis(2-ethylhexyl) sebacate", "CCCCC(CC)COC(=O)CCCCCCCCC(=O)OCC(CC)CCCC", "new", "esters",
     (10.45, 0.1775, 0.899), (2.69, 0.1672, 0.8565)),
    ("trioxanonadecane", "7,10,13-Trioxanonadecane", "CCCCCCOCCOCCOCCCCCC", "orig", "ethers",
     (6.40, 0.195, 0.859), (2.40, 0.183, 0.820)),
    ("tetraethyleneglycol_diethyl_ether", "Tetraethylene glycol diethyl ether", "CCOCCOCCOCCOCCOCC", "new", "ethers",
     (5.5, 0.212, 1.069), (2.20, 0.199, 1.019)),
]

# ---- MD values ---------------------------------------------------------------
orig_res40 = json.load(open(os.path.join(ORIG, "results_4mol_8ns_40C.json")))
orig_rho = json.load(open(os.path.join(ORIG, "md_density.json")))          # [rho40, rho100]

def orig_100C():
    """parse locked 100C eta/kappa reads from results_table_reconciled.txt."""
    out = {}
    for ln in open(os.path.join(ORIG, "results_table_reconciled.txt")):
        m = re.match(r"(\w+)\s+100\s+\d+n\s+([\d.]+)±([\d.]+)\s+[\d.]+\s+([\d.]+)±([\d.]+)", ln)
        if m:
            out[m.group(1)] = dict(eta=float(m.group(2)), eta_err=float(m.group(3)),
                                   kap=float(m.group(4)), kap_err=float(m.group(5)))
    return out

def load_md(temp):
    tag = "40C" if temp == 40 else "100C"
    new_res = {r["mol"]: r for r in json.load(open(os.path.join(HERE, f"results_{tag}.json")))}
    o100 = orig_100C() if temp == 100 else None
    md = {}
    for key, _, _, src, _, _, _ in MOLS:
        if src == "orig":
            if temp == 40:
                r = orig_res40[key]
                md[key] = dict(eta=r["eta"], eta_e=r["eta_err"], kap=r["kap"], kap_e=r["kap_err"],
                               rho=orig_rho[key][0])
            else:
                r = o100[key]
                md[key] = dict(eta=r["eta"], eta_e=r["eta_err"], kap=r["kap"], kap_e=r["kap_err"],
                               rho=orig_rho[key][1])
        else:
            r = new_res[key]
            md[key] = dict(eta=r["eta"], eta_e=r["eta_unc"], kap=r["kap"], kap_e=r["kap_unc"],
                           rho=r["rho"])
    return md

def load_oof(temp):
    """Benchmark locked-fold OOF predictions (dynamic-viscosity dataset); the
    sebacate molecule has no thermal-conductivity labels, so its TC values are
    full-model out-of-sample predictions from the corresponding fold-4 models."""
    raw = json.load(open(os.path.join(PIPE, "results", "oof_8mol_benchmark_dynamic.json")))
    tag = f"{temp}C"
    return {k: dict(eta=v.get(f"eta_{tag}"), kappa=v.get(f"kappa_{tag}"), rho=v.get(f"rho_{tag}"))
            for k, v in raw.items()}

# ============================================================================
# BAR FIGURE — (a) rho, (b) eta, (c) kappa; % deviations on MD and ML bars
# ============================================================================
C_MD, C_EXP, C_ML = "#0072B2", "#7A7A7A", "#E69F00"       # MD / exp / ML-OOF

def _dev_label(ax, xpos, top, val, exp, color):
    if exp is None or val is None:
        return
    d = (val / exp - 1.0) * 100.0
    lab = "0%" if abs(d) < 0.5 else f"{d:+.0f}%"
    ax.text(xpos, top, lab, ha="center", va="bottom",
            fontsize=7.2, color=color, rotation=90)

def fig_bars(temp):
    md = load_md(temp)
    oof = load_oof(temp)
    names = [d for _, d, _, _, _, _, _ in MOLS]
    keys = [k for k, _, _, _, _, _, _ in MOLS]
    groups = [g for _, _, _, _, g, _, _ in MOLS]
    exps = [e40 if temp == 40 else e100 for _, _, _, _, _, e40, e100 in MOLS]
    x = np.arange(len(MOLS)); w = 0.27
    props = [("rho", 2, "rho", r"$\rho$ (g cm$^{-3}$)"),
             ("eta", 0, "eta", r"$\eta$ (mPa·s)"),
             ("kap", 1, "kappa", r"$\kappa$ (W m$^{-1}$K$^{-1}$)")]
    fig, axs = plt.subplots(3, 1, figsize=(12.5, 11.5), sharex=True)
    dark_md, dark_ml = "#005a8e", "#b57c00"
    for pi, (ax, (pk, ei, ok, ylab)) in enumerate(zip(axs, props)):
        mdv = [md[k][pk] for k in keys]
        mde = [md[k].get(pk + "_e", 0) or 0 for k in keys]
        exv = [e[ei] for e in exps]
        mlv = [oof[k].get(ok) for k in keys]
        ax.bar(x - w, mdv, w, yerr=mde, capsize=2.5, color=C_MD,
               error_kw=dict(lw=1.0), zorder=3)
        ax.bar(x, exv, w, color=C_EXP, zorder=3)
        ax.bar(x + w, mlv, w, color=C_ML, zorder=3)
        ymax = max(max(np.array(mdv) + np.array(mde)), max(exv), max(mlv))
        for xi, k, mv, me, ev, lv in zip(x, keys, mdv, mde, exv, mlv):
            _dev_label(ax, xi - w, mv + me + 0.015 * ymax, mv, ev, dark_md)
            _dev_label(ax, xi + w, lv + 0.015 * ymax, lv, ev, dark_ml)
        ax.set_ylabel(ylab, fontsize=11)
        ax.set_xlim(-0.7, len(MOLS) - 0.3)
        ax.set_ylim(0, ymax * 1.32)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.065, 1.02, f"({'abc'[pi]})", transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="bottom")
    # functional-group headers above the top panel only
    seen = {}
    for xi, g in zip(x, groups):
        seen.setdefault(g, []).append(xi)
    for g, xs in seen.items():
        axs[0].text(np.mean(xs), 1.02, g, transform=mtransforms.blended_transform_factory(
            axs[0].transData, axs[0].transAxes), ha="center", va="bottom",
            fontsize=10, color="0.45", style="italic")
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels(names, rotation=25, ha="right", fontsize=9.5)
    handles = [plt.matplotlib.patches.Patch(color=C_MD, label="MD (LOPLS-AA)"),
               plt.matplotlib.patches.Patch(color=C_EXP, label="Experiment"),
               plt.matplotlib.patches.Patch(color=C_ML, label="XGBoost + descriptors (OOF)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.995), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    name = "fig_bar_8mol.png" if temp == 40 else "fig_bar_8mol_100C.png"
    p = os.path.join(OUT, name); fig.savefig(p, dpi=300); plt.close(fig)
    print("wrote", p)

# ============================================================================
# convergence grid (40 C) and structure grid — unchanged from previous version
# ============================================================================
def de_integral(t, A, alpha, tau1, tau2):
    return A * (alpha * tau1 * (1 - np.exp(-t / tau1)) + (1 - alpha) * tau2 * (1 - np.exp(-t / tau2)))

def fit_eta(t_ps, mean):
    tail = mean[t_ps > 0.3 * t_ps.max()]
    plateau = np.nanmax(tail) if tail.size else np.nanmax(mean)
    p0 = [plateau / 100., 0.5, 5., 100.]; lb = [0, 0, 0.5, 5.]; ub = [3 * plateau, 1, 200., 5000.]
    w = 1. / np.sqrt(np.clip(t_ps, 1., None))
    try:
        popt, _ = curve_fit(de_integral, t_ps, mean, p0=p0, bounds=(lb, ub), sigma=1. / w, maxfev=200000)
    except Exception:
        return plateau
    A, al, t1, t2 = popt
    return A * (al * t1 + (1 - al) * t2)

def eta_runs(key, src, T="313.15"):
    out = {}
    if src == "orig":
        z = np.load(os.path.join(ORIG, f"acf_{key}_T{T}.npz"))
        for k in z.files:
            if k.startswith("eta_run_L"):
                L = int(k.split("L")[1]); dt = float(z[f"run_dt_L{L}"])
                er = z[k].astype(np.float64)
                out[L] = (np.arange(er.shape[1]) * dt / 1000., er)
    else:
        z = np.load(os.path.join(PIPE, "results", key, f"T{T}K", "acf_stress.npz"))
        pref = z["prefactor_visc"]; lag = float(z["lag_fs"])
        for k in z.files:
            if k.startswith("L"):
                L = int(k[1:]); C = z[k].astype(np.float64)
                er = np.array([pref[r] * cumulative_trapezoid(C[r], dx=lag, initial=0.) for r in range(C.shape[0])])
                out[L] = (np.arange(C.shape[1]) * lag / 1000., er)
    return out

def conv_curve(key, src, T="313.15"):
    runs = eta_runs(key, src, T)
    vals = []
    for L in sorted(runs):
        t, er = runs[L]
        mean, sd = er.mean(0), er.std(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = sd / np.abs(mean)
        idx = np.where((t > 20) & (ratio > 0.4))[0]
        cut = idx[0] if len(idx) else len(t) - 1
        vals.append((L, fit_eta(t[:cut + 1], mean[:cut + 1])))
    return vals

C40, C100 = "#0072B2", "#D55E00"  # 40 C blue, 100 C red

def fig_convergence():
    """eta_inf vs trajectory length, 2x4 grid, (a)-(h): 40 C blue, 100 C red,
    dashed experimental lines in matching colors; MD curves drawn for every
    temperature whose results exist on disk."""
    fig, axs = plt.subplots(2, 4, figsize=(16, 7)); axs = axs.ravel()
    for i, (ax, (key, disp, smi, src, grp, exp40, exp100)) in enumerate(zip(axs, MOLS)):
        cc = conv_curve(key, src, "313.15")
        ax.plot([c[0] for c in cc], [c[1] for c in cc], "o-", color=C40, lw=1.8, ms=6,
                zorder=5, label="MD 40 °C")
        has100 = (os.path.exists(os.path.join(ORIG, f"acf_{key}_T373.15.npz")) if src == "orig"
                  else os.path.isdir(os.path.join(PIPE, "results", key, "T373.15K")))
        if has100:
            cc = conv_curve(key, src, "373.15")
            ax.plot([c[0] for c in cc], [c[1] for c in cc], "o-", color=C100, lw=1.8, ms=6,
                    zorder=5, label="MD 100 °C")
        if exp40[0] is not None:
            ax.axhline(exp40[0], color=C40, ls="--", lw=1.3, alpha=.75, label="exp 40 °C")
        if exp100[0] is not None:
            ax.axhline(exp100[0], color=C100, ls="--", lw=1.3, alpha=.75, label="exp 100 °C")
        ax.set_title(disp, fontsize=9.5)
        ax.text(0.02, 0.98, f"({'abcdefgh'[i]})", transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="top")
        ax.set_xlabel("trajectory length (ns)"); ax.set_ylabel("$\\eta_\\infty$ (mPa·s)")
        ax.set_xticks(range(1, 9))
        ax.grid(alpha=.25)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "fig_convergence_8mol.png"); fig.savefig(p, dpi=160); plt.close(fig)
    print("wrote", p)

def fig_structures():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.Draw import rdMolDraw2D
    except Exception as e:
        print("RDKit unavailable, skipping structure grid:", e); return
    mols, legs = [], []
    for key, disp, smi, src, grp, e40, e100 in MOLS:
        m = Chem.MolFromSmiles(smi); AllChem.Compute2DCoords(m)
        mols.append(m); legs.append(disp)
    sub = (1100, 560)
    d = rdMolDraw2D.MolDraw2DCairo(4 * sub[0], 2 * sub[1], sub[0], sub[1])
    o = d.drawOptions()
    o.legendFontSize = 52; o.bondLineWidth = 5; o.padding = 0.03
    o.legendFraction = 0.14; o.fixedBondLength = -1
    o.drawMolsSameScale = False  # let each molecule fill its own panel
    d.DrawMolecules(mols, legends=legs); d.FinishDrawing()
    p = os.path.join(OUT, "Benchmark_8mol.png"); open(p, "wb").write(d.GetDrawingText())
    print("wrote", p)

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if not args or "40" in args:
        fig_bars(40)
    if "100" in args:
        fig_bars(100)
    if "conv" in args:
        fig_convergence()
    if "struct" in args:
        fig_structures()
