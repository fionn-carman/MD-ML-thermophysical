#!/usr/bin/env python3
"""SI figure: viscosity convergence (eta_inf vs trajectory length) for all four
molecules, 2x2 grid, 40 C (blue) + 100 C (red), exp dashed. Matches the main-text
decyl convergence style (fig_decyl_convergence.png). Uses the locked bounded
double-exp + bootstrap read on the eta_run_L{L} running integrals."""
import os, json
import numpy as np
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"figures")
os.makedirs(OUT,exist_ok=True)
MOLS=["squalane","decyl_stearate","hexyl_diphenylheptane","trioxanonadecane"]
TITLE={"squalane":"Squalane","decyl_stearate":"Decyl stearate",
       "hexyl_diphenylheptane":"4-Hexyl-1,7-diphenylheptane","trioxanonadecane":"7,10,13-Trioxanonadecane"}
# exp eta: (40C, 100C)
EXP={"squalane":(15.06,3.12),"decyl_stearate":(12.95,3.76),
     "hexyl_diphenylheptane":(17.22,3.21),"trioxanonadecane":(6.40,2.40)}
TEMPS=[("313.15","40 °C","tab:blue"),("373.15","100 °C","tab:red")]

def double_exp(t,y,a,t1,t2): return y*(a*t1*(1-np.exp(-t/t1))+(1-a)*t2*(1-np.exp(-t/t2)))/(a*t1+(1-a)*t2)
def cutoff(m,sd,dt,ratio=0.4,t0=2.0):
    s=max(int(t0*1000/dt),1)
    with np.errstate(divide="ignore",invalid="ignore"): bad=(m[s:]>0)&(sd[s:]/np.abs(m[s:])>ratio)
    return s+int(np.argmax(bad)) if bad.any() else len(m)-1
def fit_eta(m,dt,c,t0=2.0,mp=2000):
    s=max(int(t0*1000/dt),1)
    if c-s<20: return np.nan,None
    idx=np.arange(s,c)
    if len(idx)>mp: idx=idx[np.linspace(0,len(idx)-1,mp).astype(int)]
    t=idx*dt;y=m[idx];w=1/np.sqrt(np.maximum(t,dt));ym=float(np.nanmax(y))
    try:
        p,_=curve_fit(double_exp,t,y,p0=[y[-1] if y[-1]>0 else ym,.5,50,5000],sigma=1/w,
                      bounds=([0,0,1,1],[3*ym,1,1e5,1e5]),maxfev=100000); return float(p[0]),p
    except Exception: return float(np.mean(y[-max(len(y)//4,1):])),None
def eta_boot(P,dt,nb=200,seed=1):
    n=len(P);rng=np.random.default_rng(seed);v=[]
    for _ in range(nb):
        s=P[rng.integers(0,n,n)];m,sd=s.mean(0),s.std(0,ddof=1);v.append(fit_eta(m,dt,cutoff(m,sd,dt))[0])
    v=np.array(v);v=v[np.isfinite(v)];return (float(v.mean()),float(v.std())) if len(v) else (np.nan,np.nan)

def sweep(mol,T):
    f=os.path.join(HERE,f"acf_{mol}_T{T}.npz")
    if not os.path.exists(f): return None
    d=np.load(f); rows=[]
    for L in [int(x) for x in d["lengths_ns"]]:
        k=f"eta_run_L{L}"
        if k not in d.files: continue
        P=d[k].astype(float); dt=float(d[f"run_dt_L{L}"]); em,es=eta_boot(P,dt)
        rows.append((L,em,es))
    return np.array(rows,float) if rows else None

fig,axs=plt.subplots(2,2,figsize=(11,8.6)); axs=axs.ravel()
TAG=["(a)","(b)","(c)","(d)"]
for i,mol in enumerate(MOLS):
    ax=axs[i]; ymax=0
    for T,lab,c in TEMPS:
        a=sweep(mol,T)
        if a is None: continue
        ax.errorbar(a[:,0],a[:,1],yerr=a[:,2],marker="o",color=c,capsize=3,lw=1.9,label=lab)
        ev=EXP[mol][0 if T=="313.15" else 1]; ax.axhline(ev,color=c,ls="--",lw=1.2,alpha=.7)
        ymax=max(ymax,ev,np.nanmax(a[:,1]+a[:,2]))
    ax.set_ylim(0,ymax*1.12); ax.set_xlim(0.5,8.5); ax.set_xticks(range(1,9))
    ax.set_title(TITLE[mol],fontsize=11,pad=6)
    if i//2==1: ax.set_xlabel("Trajectory length (ns)")
    if i%2==0: ax.set_ylabel(r"$\eta_\infty$ (mPa·s)")
    ax.legend(fontsize=9,frameon=False,loc="lower right")
    ax.text(-0.02,1.04,TAG[i],transform=ax.transAxes,fontsize=13,fontweight="bold",va="bottom",ha="right")
fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig_SI_eta_convergence_4mol.png"),dpi=600)
print("wrote fig_SI_eta_convergence_4mol.png")
