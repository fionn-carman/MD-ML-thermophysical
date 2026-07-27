#!/usr/bin/env python3
"""SI figure: density convergence during the 1 ns NPT equilibration for all four
molecules, 2x2 grid, 40 C (blue) + 100 C (red), exp dashed, shaded final-0.25 ns
averaging window. Style matches fig_SI_eta_convergence_4mol.py. Data = NPT thermo
blocks parsed from eq_logs/log_<dir>[_T373].out (thermo every 5000 steps, 1 fs)."""
import os, re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"figures")
LOGS=os.path.join(HERE,"eq_logs")
os.makedirs(OUT,exist_ok=True)
MOLS=["squalane","decyl_stearate","hexyl_diphenylheptane","trioxanonadecane"]
DIRN={"squalane":"squalane_163","decyl_stearate":"decyl_stearate_174",
      "hexyl_diphenylheptane":"hexyl_diphenylheptane_246","trioxanonadecane":"trioxanonadecane_283"}
TITLE={"squalane":"Squalane","decyl_stearate":"Decyl stearate",
       "hexyl_diphenylheptane":"4-Hexyl-1,7-diphenylheptane","trioxanonadecane":"7,10,13-Trioxanonadecane"}
# exp density g/cm3: (40C, 100C) — from the ML training CSV (verified values)
EXP={"squalane":(0.796,0.756),"decyl_stearate":(0.863,0.832),
     "hexyl_diphenylheptane":(0.904,0.870),"trioxanonadecane":(0.859,0.820)}
TEMPS=[("","40 °C","tab:blue"),("_T373","100 °C","tab:red")]
NPT_NS=1.0; AVG_NS=0.25  # NPT length and trailing averaging window

def parse_npt(path):
    """Return (t_ns, rho) for the 1,000,000-step NPT block of a LAMMPS equilibrate log."""
    lines=open(path).read().splitlines()
    try: i0=next(i for i,l in enumerate(lines) if re.match(r"^run\s+1000000\b",l))
    except StopIteration: raise RuntimeError(f"no NPT run block in {path}")
    i=i0
    while not lines[i].lstrip().startswith("Step"): i+=1
    step,rho=[],[]
    for l in lines[i+1:]:
        p=l.split()
        if len(p)<4: break
        try: s=float(p[0]); r=float(p[3])
        except ValueError: break
        step.append(s); rho.append(r)
    return np.array(step)*1e-6, np.array(rho)  # 1 fs timestep -> ns

fig,axs=plt.subplots(2,2,figsize=(11,8.6)); axs=axs.ravel()
TAG=["(a)","(b)","(c)","(d)"]
for i,mol in enumerate(MOLS):
    ax=axs[i]
    ax.axvspan(NPT_NS-AVG_NS,NPT_NS,color="tab:orange",alpha=0.14,lw=0,label="Fitting region")
    for suf,lab,c in TEMPS:
        f=os.path.join(LOGS,f"log_{DIRN[mol]}{suf}.out")
        t,rho=parse_npt(f)
        ax.plot(t,rho,color=c,lw=1.6,label=lab)
        m=(t>=NPT_NS-AVG_NS)&(t<=NPT_NS)
        print(f"{mol}{suf or '_T313'}: <rho>_final{AVG_NS}ns = {rho[m].mean():.4f} g/cm3 "
              f"(exp {EXP[mol][0 if not suf else 1]:.3f})")
        ax.axhline(EXP[mol][0 if not suf else 1],color=c,ls="--",lw=1.2,alpha=.7)
    ax.set_xlim(0,NPT_NS); ax.set_ylim(0.25,1.0)
    ax.set_title(TITLE[mol],fontsize=11,pad=6)
    if i//2==1: ax.set_xlabel("NPT time $t$ (ns)")
    if i%2==0: ax.set_ylabel(r"$\rho$ (g cm$^{-3}$)")
    ax.legend(fontsize=9,frameon=False,loc="lower center")
    ax.text(-0.02,1.04,TAG[i],transform=ax.transAxes,fontsize=13,fontweight="bold",va="bottom",ha="right")
fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig_SI_density_convergence_4mol.png"),dpi=600)
print("wrote fig_SI_density_convergence_4mol.png")
