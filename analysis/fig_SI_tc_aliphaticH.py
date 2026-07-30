#!/usr/bin/env python3
"""SI figure: MD thermal-conductivity over-prediction against aliphatic hydrogen content.

Supports the main-text observation that the LOPLS-AA over-prediction of thermal
conductivity orders by the density of aliphatic C-H bonds. The descriptor is the number
of hydrogens bonded to non-aromatic carbon, divided by the heavy-atom count, computed
from each molecule's SMILES with RDKit. Filled markers are 40 C (all eight molecules);
open markers are 100 C where the simulations are complete.
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr, linregress

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)

# name, SMILES, (exp kappa, MD kappa) at 40 C, and at 100 C (None where not yet simulated)
MOLS = [
    ("Squalane",            "CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", (0.123, 0.241), (0.115, 0.215)),
    ("Nonylcyclohexane",    "CCCCCCCCCC1CCCCC1",                          (0.136, 0.231), None),
    ("4-Hexyl-1,7-diphenylheptane", "CCCCCCC(CCCc1ccccc1)CCCc1ccccc1",    (0.167, 0.186), (0.158, 0.174)),
    ("2-(1-Propylheptyl)naphthalene", "CCCCCCC(CCC)c1ccc2ccccc2c1",       (0.210, 0.225), (0.199, 0.215)),
    ("Decyl stearate",      "CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCC",          (0.160, 0.251), (0.154, 0.237)),
    ("Bis(2-ethylhexyl) sebacate", "CCCCC(CC)COC(=O)CCCCCCCCC(=O)OCC(CC)CCCC", (0.177, 0.248), (0.167, 0.250)),
    ("7,10,13-Trioxanonadecane", "CCCCCCOCCOCCOCCCCCC",                    (0.195, 0.211), (0.183, 0.192)),
    ("Tetraethylene glycol diethyl ether", "CCOCCOCCOCCOCCOCC",           (0.212, 0.252), (0.199, 0.242)),
]


def aliphatic_h_per_heavy(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    alh = sum(1 for a in m.GetAtoms()
              if a.GetAtomicNum() == 1
              and a.GetNeighbors()[0].GetAtomicNum() == 6
              and not a.GetNeighbors()[0].GetIsAromatic())
    return alh / heavy


x40, y40, names, x100, y100 = [], [], [], [], []
for name, smi, k40, k100 in MOLS:
    d = aliphatic_h_per_heavy(smi)
    x40.append(d); y40.append(100 * (k40[1] - k40[0]) / k40[0]); names.append(name)
    if k100 is not None:
        x100.append(d); y100.append(100 * (k100[1] - k100[0]) / k100[0])

x40, y40 = np.array(x40), np.array(y40)
r, pr = pearsonr(x40, y40)
rs, ps = spearmanr(x40, y40)
fit = linregress(x40, y40)

fig, ax = plt.subplots(figsize=(6.9, 5.2))
xs = np.linspace(x40.min() - 0.08, x40.max() + 0.08, 50)
ax.plot(xs, fit.intercept + fit.slope * xs, color="0.45", lw=1.2, ls="-", zorder=1)
ax.scatter(x40, y40, s=64, facecolor="tab:blue", edgecolor="k", lw=0.6, zorder=3, label="40 °C")
ax.scatter(x100, y100, s=64, facecolor="none", edgecolor="tab:red", lw=1.4, zorder=3, label="100 °C")

# Label each 40 C point; nudge the crowded aromatic pair apart.
# (dx, dy, ha) per label; the two aromatics sit on the left edge so they read rightwards.
offsets = {
    "4-Hexyl-1,7-diphenylheptane":     (10, 6, "left"),
    "2-(1-Propylheptyl)naphthalene":   (10, -12, "left"),
    "Squalane":                        (0, 8, "center"),
    "Nonylcyclohexane":                (-6, 8, "right"),
    "Decyl stearate":                  (-8, 4, "right"),
    "Bis(2-ethylhexyl) sebacate":      (-8, 4, "right"),
    "7,10,13-Trioxanonadecane":        (0, 9, "center"),
}
for xi, yi, nm in zip(x40, y40, names):
    dx, dy, ha = offsets.get(nm, (0, 9, "center"))
    short = nm.replace("Tetraethylene glycol diethyl ether", "Tetraethylene glycol\ndiethyl ether")
    ax.annotate(short, (xi, yi), textcoords="offset points", xytext=(dx, dy),
                ha=ha, fontsize=7.4, color="0.25")

ax.axhline(0, color="0.7", lw=0.8, ls=":")
ax.set_xlabel("Aliphatic hydrogens per heavy atom")
ax.set_ylabel(r"MD deviation in $\lambda$ from experiment (\%)".replace("\\%", "%"))
ax.set_xlim(0.90, 2.30); ax.set_ylim(-8, 118)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.text(0.97, 0.05, f"$r = {r:.2f}$ ($p = {pr:.3f}$)\n$r_s = {rs:.2f}$ ($p = {ps:.3f}$)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_SI_tc_aliphaticH.png"), dpi=600)
print(f"40 C: Pearson r={r:.3f} p={pr:.4f}; Spearman rs={rs:.3f} p={ps:.4f}; n={len(x40)}")
for nm, xi, yi in zip(names, x40, y40):
    print(f"  {nm:38s} {xi:.2f}  {yi:+.0f}%")
print("wrote fig_SI_tc_aliphaticH.png")
