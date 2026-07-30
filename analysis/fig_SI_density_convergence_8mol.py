#!/usr/bin/env python3
"""SI figure: density convergence during the 1 ns NPT equilibration for all eight
benchmark molecules, 4x2 grid, 40 C (blue) + 100 C (red), exp dashed, shaded
final-0.25 ns averaging window. Extends fig_SI_density_convergence_4mol.py to the
four molecules added in the revision; style is unchanged.

Logs are named <mol>_T313.out / <mol>_T373.out (the original four keep their short
SMILES2LAMMPS names). Set EQLOGS to the directory holding them.
"""
import os, re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
EQLOGS = os.environ.get("EQLOGS", os.path.join(HERE, "eq_logs_8mol"))
os.makedirs(OUT, exist_ok=True)

# (log stem, display name, exp rho 40 C, exp rho 100 C)
MOLS = [
    ("squalane",                          "Squalane",                          0.796, 0.756),
    ("cyclohexylnonane",                  "Nonylcyclohexane",                  0.805, 0.766),
    ("hexyl",                             "4-Hexyl-1,7-diphenylheptane",       0.904, 0.870),
    ("propylheptyl_naphthalene",          "2-(1-Propylheptyl)naphthalene",     0.914, 0.879),
    ("decyl",                             "Decyl stearate",                    0.863, 0.832),
    ("bis2ethylhexyl_sebacate",           "Bis(2-ethylhexyl) sebacate",        0.899, 0.857),
    ("trioxanonadecane",                  "7,10,13-Trioxanonadecane",          0.859, 0.820),
    ("tetraethyleneglycol_diethyl_ether", "Tetraethylene glycol diethyl ether", 1.069, 1.019),
]
TEMPS = [("T313", "40 °C", "tab:blue", 2), ("T373", "100 °C", "tab:red", 3)]
NPT_NS, AVG_NS = 1.0, 0.25
TAG = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]


def parse_npt(path):
    """Return (t_ns, rho) for the 1,000,000-step NPT block of a LAMMPS equilibrate log."""
    lines = open(path, errors="ignore").read().splitlines()
    i0 = next(i for i, l in enumerate(lines) if re.match(r"^run\s+1000000\b", l))
    i = i0
    while not lines[i].lstrip().startswith("Step"):
        i += 1
    header = lines[i].split()
    dcol = header.index("Density")
    step, rho = [], []
    for l in lines[i + 1:]:
        p = l.split()
        if len(p) != len(header):
            break
        try:
            step.append(float(p[0])); rho.append(float(p[dcol]))
        except ValueError:
            break
    return np.array(step) * 1e-6, np.array(rho)  # 1 fs timestep -> ns


fig, axs = plt.subplots(4, 2, figsize=(11, 15))
axs = axs.ravel()
for i, (stem, title, e40, e100) in enumerate(MOLS):
    ax = axs[i]
    ax.axvspan(NPT_NS - AVG_NS, NPT_NS, color="tab:orange", alpha=0.14, lw=0,
               label="Averaging window")
    for suf, lab, c, _ in TEMPS:
        path = os.path.join(EQLOGS, f"{stem}_{suf}.out")
        if not os.path.exists(path):
            continue
        t, rho = parse_npt(path)
        ax.plot(t, rho, color=c, lw=1.6, label=lab)
        exp = e40 if suf == "T313" else e100
        ax.axhline(exp, color=c, ls="--", lw=1.2, alpha=0.7)
        m = (t >= NPT_NS - AVG_NS) & (t <= NPT_NS)
        print(f"{stem}_{suf}: <rho> = {rho[m].mean():.4f} (exp {exp:.3f}, "
              f"{100*(rho[m].mean()-exp)/exp:+.1f}%)")
    ax.set_xlim(0, NPT_NS); ax.set_ylim(0.25, 1.15)
    ax.set_title(title, fontsize=11, pad=6)
    if i // 2 == 3:
        ax.set_xlabel("NPT time $t$ (ns)")
    if i % 2 == 0:
        ax.set_ylabel(r"$\rho$ (g cm$^{-3}$)")
    ax.legend(fontsize=9, frameon=False, loc="lower center")
    ax.text(-0.02, 1.04, TAG[i], transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="bottom", ha="right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_SI_density_convergence_8mol.png"), dpi=600)
print("wrote fig_SI_density_convergence_8mol.png")
