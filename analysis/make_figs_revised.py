#!/usr/bin/env python3
"""Revised manuscript figures:
  Figure A  (fig_method_squalane.png): method-validity for one molecule (squalane) -
            (a) eta convergence vs length, (b) kappa convergence vs length,
            (c) running GK eta(t) with double-exp TDM fit + sigma/eta=0.4 cutoff,
            (d) running GK kappa(t) with 3-10 ps plateau read.
  Figure B  (fig_bar_MDvsMLvsexp.png): rho / eta / kappa, 40 & 100 C, three bars per
            molecule: MD (LOPLS) vs Experimental vs XGBoost (PLACEHOLDER - not leakage-free).
Exp values are the authoritative training-dataset values (verified by canonical-SMILES match).
"""
import os, json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"figures")
KB=1.3806504e-23; ATM2PA=101325.0; A2M=1e-10; FS2S=1e-15; MPAS=1e3
KCAL2J=4184.0/6.02214076e23
CV=ATM2PA**2*FS2S*A2M**3*MPAS; CT=KCAL2J**2/FS2S/A2M
MOLS=["squalane","decyl_stearate","hexyl_diphenylheptane","trioxanonadecane"]
TITLE={"squalane":"Squalane","decyl_stearate":"Decyl stearate",
       "hexyl_diphenylheptane":"4-hexyl-1,7-diphenylheptane","trioxanonadecane":"7,10,13-trioxanonadecane"}
SHORT={"squalane":"Squalane","decyl_stearate":"Decyl\nstearate",
       "hexyl_diphenylheptane":"Hexyl-\ndiphenylheptane","trioxanonadecane":"Trioxa-\nnonadecane"}
MLNAME={"squalane":"Squalane","decyl_stearate":"Decyl stearate",
        "hexyl_diphenylheptane":"4-hexyl-1,7-diphenylheptane","trioxanonadecane":"7,10,13-trioxanonadecane"}
# exp (training dataset): eta40, eta100, tc40, tc100, rho40, rho100
EXP={"squalane":(15.06,3.12,0.123,0.115,0.796,0.756),
     "decyl_stearate":(12.95,3.76,0.160,0.154,0.863,0.832),
     "hexyl_diphenylheptane":(17.22,3.21,0.167,0.158,0.904,0.870),
     "trioxanonadecane":(6.40,2.40,0.195,0.183,0.859,0.820)}
MDRHO=json.load(open(os.path.join(HERE,"md_density.json")))
# Real out-of-fold predictions from the leakage-free XGBoost + descriptors model
# (five locked outer folds; each molecule predicted by the fold in which it is the held-out test set).
# Viscosity was modelled as ln(eta/mPa s); values here are already back-transformed to mPa s.
ML=json.load(open(os.path.join(HERE,"xgb_oof_preds.json")))
TEMPS=[("313.15","40 °C","C3"),("373.15","100 °C","C0")]

def double_exp(t,yinf,a,t1,t2):
    return yinf*(a*t1*(1-np.exp(-t/t1))+(1-a)*t2*(1-np.exp(-t/t2)))/(a*t1+(1-a)*t2)
def cutoff(mean,std,dt,ratio=0.4,t0=2.0):
    s=max(int(t0*1000/dt),1)
    with np.errstate(divide="ignore",invalid="ignore"):
        bad=(mean[s:]>0)&(std[s:]/np.abs(mean[s:])>ratio)
    return s+int(np.argmax(bad)) if bad.any() else len(mean)-1
def fit_eta(mean,dt,cut,t0=2.0,maxpts=2000):
    s=int(t0*1000/dt)
    if cut-s<20: return np.nan,None
    idx=np.arange(s,cut)
    if len(idx)>maxpts: idx=idx[np.linspace(0,len(idx)-1,maxpts).astype(int)]
    t=idx*dt; y=mean[idx]; w=1.0/np.sqrt(np.maximum(t,dt)); ymax=float(np.nanmax(y))
    try:
        p,_=curve_fit(double_exp,t,y,p0=[y[-1] if y[-1]>0 else ymax,0.5,50.,5000.],
                      sigma=1.0/w,bounds=([0,0,1,1],[3*ymax,1,1e5,1e5]),maxfev=100000)
        return float(p[0]),p
    except Exception:
        return float(np.mean(y[-max(len(y)//4,1):])),None
def eta_run(acf,V,T,dt): return cumulative_trapezoid(acf.astype(float),dx=dt,initial=0.)*(V*CV)/(KB*T)
def kap_run(acf,V,T,dt): return cumulative_trapezoid(acf.astype(float),dx=dt,initial=0.)*CT/(KB*T*T*V)
def eta_boot(acfs,V,T,dt,nb=200,seed=1):
    P=np.array([eta_run(a,V,T,dt) for a in acfs]); n=len(P); rng=np.random.default_rng(seed); v=[]
    for _ in range(nb):
        sub=P[rng.integers(0,n,n)]; m,sd=sub.mean(0),sub.std(0,ddof=1); v.append(fit_eta(m,dt,cutoff(m,sd,dt))[0])
    v=np.array(v); v=v[np.isfinite(v)]
    return (float(v.mean()),float(v.std())) if len(v) else (np.nan,np.nan)
# --- LOCKED reads (match fig_decyl_paper_final.py): eta from decimated eta_run_L{L}
#     integrals; kappa from the ACF-death window with std across replicas. ---
def eta_boot_run(P,dt,nb=200,seed=1):
    n=len(P); rng=np.random.default_rng(seed); v=[]
    for _ in range(nb):
        sub=P[rng.integers(0,n,n)]; m,sd=sub.mean(0),sub.std(0,ddof=1); v.append(fit_eta(m,dt,cutoff(m,sd,dt))[0])
    v=np.array(v); v=v[np.isfinite(v)]
    return (float(v.mean()),float(v.std())) if len(v) else (np.nan,np.nan)
def kap_death(acfs,V,T,dt):
    Cn=acfs.mean(0); cn=Cn/Cn[0]; nf=cn[int(30*1000/dt):].std()
    sw=max(int(1*1000/dt),1); ac=np.convolve(np.abs(cn),np.ones(sw)/sw,mode="same")
    hold=int(5*1000/dt); tC=np.arange(len(cn))*dt/1000.; tdeath=tC[-1]
    for i in range(int(0.4*1000/dt),len(cn)-hold):
        if (ac[i:i+hold]<2*nf).all(): tdeath=tC[i]; break
    w0,w1=tdeath,tdeath+10.
    K=np.array([kap_run(f,V,T,dt) for f in acfs]); a,b=int(w0*1000/dt),int(w1*1000/dt)
    per=K[:,a:b].mean(1); return float(per.mean()),float(per.std(ddof=1))

def load(mol,T):
    d=np.load(os.path.join(HERE,f"acf_{mol}_T{T}.npz"))
    V=json.load(open(os.path.join(HERE,f"tdm_{mol}_T{T}.json")))["mean_volume_A3"]
    return d,V,float(T),float(d["dt_fs"])

def conv_rows(mol,T):
    d,V,Tf,dt=load(mol,T); rows=[]
    for L in [int(x) for x in d["lengths_ns"]]:
        ek,fk=f"eta_run_L{L}",f"flux_acf_L{L}"
        if ek not in d.files: continue
        P=d[ek].astype(float); dtr=float(d[f"run_dt_L{L}"])
        em,es=eta_boot_run(P,dtr)                 # locked: fit eta_run integral
        km,ks=kap_death(d[fk],V,Tf,dt)            # locked: ACF-death window
        rows.append((L,em,es,km,ks,P.shape[0]))
    return rows

# =================== FIGURE A: squalane method validity ===================
MOL="squalane"
fig,axs=plt.subplots(2,2,figsize=(12,9)); axs=axs.ravel()
# convergence rows both T
CR={T:conv_rows(MOL,T) for T,_,_ in TEMPS}
# (a) eta convergence
ax=axs[0]
for T,lab,c in TEMPS:
    a=np.array(CR[T],float)
    ax.errorbar(a[:,0],a[:,1],yerr=a[:,2],marker="o",color=c,capsize=3,lw=1.8,label=f"MD {lab}")
    ev=EXP[MOL][0 if T=="313.15" else 1]; ax.axhline(ev,color=c,ls="--",lw=1.1,alpha=.7,label=f"exp {lab}: {ev}")
ax.set_title("(a) Viscosity convergence"); ax.set_xlabel("trajectory length (ns)")
ax.set_ylabel(r"$\eta$ (mPa·s)"); ax.grid(alpha=.25); ax.legend(fontsize=8)
# (b) kappa convergence
ax=axs[1]
for T,lab,c in TEMPS:
    a=np.array(CR[T],float)
    ax.errorbar(a[:,0],a[:,3],yerr=a[:,4],marker="o",color=c,capsize=3,lw=1.8,label=f"MD {lab}")
    ev=EXP[MOL][2 if T=="313.15" else 3]; ax.axhline(ev,color=c,ls="--",lw=1.1,alpha=.7,label=f"exp {lab}: {ev}")
ax.set_title("(b) Thermal-conductivity convergence"); ax.set_xlabel("trajectory length (ns)")
ax.set_ylabel(r"$\kappa$ (W m$^{-1}$K$^{-1}$)"); ax.grid(alpha=.25); ax.legend(fontsize=8)
# running integrals at 40C using the longest available length
d,V,Tf,dt=load(MOL,"313.15")
Lrun=max(int(x) for x in d["lengths_ns"] if f"stress_acf_L{int(x)}" in d.files)
S=d[f"stress_acf_L{Lrun}"]; F=d[f"flux_acf_L{Lrun}"]
# (c) running eta(t) + double-exp fit
ax=axs[2]
P=np.array([eta_run(s,V,Tf,dt) for s in S]); t=np.arange(P.shape[1])*dt/1000.
m,sd=P.mean(0),P.std(0)
for row in P: ax.plot(t,row,color="0.6",lw=.5,alpha=.5)
ax.fill_between(t,m-sd,m+sd,color="0.7",alpha=.35); ax.plot(t,m,"k",lw=1.8,zorder=5,label="replica mean")
ci=cutoff(m,sd,dt); est,p=fit_eta(m,dt,ci)
# fit was performed with t in fs (idx*dt, dt in fs); plot axis t is in ps -> convert
if p is not None: ax.plot(t,double_exp(t*1000.,*p),color="C1",lw=2.0,ls="--",label=f"double-exp fit ($\\eta_\\infty$={est:.1f})")
ax.axvline(t[ci],color="k",ls=":",lw=1.1,label=f"$\\sigma/\\eta$=0.4 cutoff ({t[ci]:.0f} ps)")
ax.axhline(EXP[MOL][0],color="C3",ls="-.",lw=1.1,alpha=.7,label=f"exp: {EXP[MOL][0]}")
ax.set_title(f"(c) Running GK $\\eta(t)$ @ 40 °C ({Lrun} ns, {P.shape[0]} replicas)")
ax.set_xlabel("t (ps)"); ax.set_ylabel(r"$\eta(t)$ (mPa·s)"); ax.grid(alpha=.2); ax.legend(fontsize=8)
# (d) running kappa(t) + 3-10 ps plateau
ax=axs[3]
Pk=np.array([kap_run(f,V,Tf,dt) for f in F]); tk=np.arange(Pk.shape[1])*dt/1000.
mk,sdk=Pk.mean(0),Pk.std(0)
for row in Pk: ax.plot(tk,row,color="0.6",lw=.5,alpha=.5)
ax.fill_between(tk,mk-sdk,mk+sdk,color="0.7",alpha=.35); ax.plot(tk,mk,"k",lw=1.8,zorder=5,label="replica mean")
kv,ke=kap_death(F,V,Tf,dt)
ax.axvspan(3,10,color="C0",alpha=.15,label="3–10 ps plateau"); ax.axhline(kv,color="C1",lw=1.8,ls="--",label=f"plateau read: {kv:.3f}")
ax.axhline(EXP[MOL][2],color="C3",ls="-.",lw=1.1,alpha=.7,label=f"exp: {EXP[MOL][2]}")
ax.set_xlim(0,30); ax.set_title(f"(d) Running GK $\\kappa(t)$ @ 40 °C ({Lrun} ns, {Pk.shape[0]} replicas)")
ax.set_xlabel("t (ps)"); ax.set_ylabel(r"$\kappa(t)$ (W m$^{-1}$K$^{-1}$)"); ax.grid(alpha=.2); ax.legend(fontsize=8)
fig.suptitle(f"{TITLE[MOL]} — TDM method validation (LOPLS-AA, Green–Kubo)",fontsize=13)
fig.tight_layout()
# fig_method_squalane.png is not used in the paper -> do not regenerate it
# fig.savefig(os.path.join(OUT,"fig_method_squalane.png"),dpi=140)
# print("wrote fig_method_squalane.png  (40C run length =",Lrun,"ns)")
plt.close(fig)

# =================== FIGURE B: MD vs exp vs ML(placeholder) ===================
# MD longest-length values
MD={}
for mol in MOLS:
    for T,_,_ in TEMPS:
        rows=conv_rows(mol,T); L,em,es,km,ks,nr=rows[-1]
        MD[(mol,T,"eta")]=(em,es); MD[(mol,T,"kappa")]=(km,ks); MD[(mol,T,"L")]=L
props=[("rho",None,4,5,r"$\rho$ (g cm$^{-3}$)","Density",False),
       ("eta",None,0,1,r"$\eta$ (mPa s)","Viscosity",False),
       ("kappa",None,2,3,r"$\kappa$ (W m$^{-1}$ K$^{-1}$)","Thermal conductivity",False)]
PANEL=[["(a)","(b)"],["(c)","(d)"],["(e)","(f)"]]

# Okabe-Ito colour-blind-safe palette; Experimental sits in the middle as the neutral reference.
C_MD="#0072B2"; C_EXP="#7A7A7A"; C_ML="#E69F00"
C_MD_TXT="#005B8F"; C_ML_TXT="#9A6A00"          # darkened for legible % labels on white
plt.rcParams.update({"font.size":11,"axes.linewidth":0.8,"xtick.direction":"out",
                     "ytick.direction":"out","savefig.facecolor":"white"})

fig,axs=plt.subplots(3,2,figsize=(11,12.6))
x=np.arange(len(MOLS)); w=0.26
bars_for_legend=None
for ri,(which,_,i40,i100,ylab,ttl,_) in enumerate(props):
    for ci,(T,lab,_) in enumerate(TEMPS):
        ax=axs[ri,ci]; ei=i40 if T=="313.15" else i100; tkey="40C" if T=="313.15" else "100C"
        md=[]; mde=[]; ex=[]; ml=[]
        for mol in MOLS:
            if which=="rho": mdv,mds=MDRHO[mol][0 if T=="313.15" else 1],0.0
            else: mdv,mds=MD[(mol,T,which)]
            md.append(mdv); mde.append(mds); ex.append(EXP[mol][ei])
            base={"eta":"Viscosity","kappa":"Thermal_Conductivity","rho":"Density"}[which]
            ml.append(ML[MLNAME[mol]][f"{base}_{tkey}"])
        md=np.array(md,float); mde=np.array(mde,float); ex=np.array(ex,float); ml=np.array(ml,float)
        b1=ax.bar(x-w,md,w,yerr=mde,capsize=2.5,error_kw=dict(lw=1.0,capthick=1.0),
                  label="MD (LOPLS-AA)",color=C_MD,edgecolor="white",linewidth=0.4,zorder=3)
        b2=ax.bar(x,  ex,w,label="Experimental",color=C_EXP,edgecolor="white",linewidth=0.4,zorder=3)
        b3=ax.bar(x+w,ml,w,label="XGBoost + descriptors (OOF)",color=C_ML,edgecolor="white",linewidth=0.4,zorder=3)
        # headroom so the signed-% labels never collide with the top spine
        top=float(max((md+mde).max(),ex.max(),ml.max())); off=top*0.02
        ax.set_ylim(0,top*1.20)
        for xi in range(len(MOLS)):
            ev=ex[xi]
            if ev and np.isfinite(md[xi]):
                dm=round((md[xi]/ev-1)*100)
                ax.text(x[xi]-w,md[xi]+mde[xi]+off,("0%" if dm==0 else f"{dm:+d}%"),
                        ha="center",va="bottom",fontsize=7.5,color=C_MD_TXT,fontweight="bold")
            if ev and np.isfinite(ml[xi]):
                dl=round((ml[xi]/ev-1)*100)
                ax.text(x[xi]+w,ml[xi]+off,("0%" if dl==0 else f"{dl:+d}%"),
                        ha="center",va="bottom",fontsize=7.5,color=C_ML_TXT,fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MOLS],fontsize=8.5)
        ax.set_ylabel(ylab,fontsize=11)
        ax.grid(alpha=.18,axis="y",lw=0.6); ax.set_axisbelow(True)
        for sp in ("top","right"): ax.spines[sp].set_visible(False)
        ax.text(-0.015,1.04,PANEL[ri][ci],transform=ax.transAxes,fontsize=13,
                fontweight="bold",va="bottom",ha="right")
        if ri==0:  # column headers give the (previously missing) temperature
            ax.set_title(lab,fontsize=12,fontweight="bold",pad=20)
        if bars_for_legend is None: bars_for_legend=[b1,b2,b3]
fig.legend(bars_for_legend,["MD (LOPLS-AA)","Experimental","XGBoost + descriptors (OOF)"],
           loc="upper center",ncol=3,frameon=False,fontsize=11,bbox_to_anchor=(0.5,0.995))
fig.tight_layout(rect=[0,0,1,0.965])
fig.savefig(os.path.join(OUT,"fig_bar_MDvsMLvsexp.png"),dpi=600,bbox_inches="tight")
print("wrote fig_bar_MDvsMLvsexp.png")

# reconciled results table
with open(os.path.join(HERE,"results_table_reconciled.txt"),"w") as fo:
    fo.write(f"{'molecule':<28}{'T':>5}{'L':>4}{'eta_MD':>14}{'eta_exp':>9}{'kappa_MD':>16}{'kappa_exp':>10}{'rho_MD':>8}{'rho_exp':>8}\n")
    for mol in MOLS:
        for T,lab,_ in TEMPS:
            i=0 if T=="313.15" else 1
            em,es=MD[(mol,T,"eta")]; km,ks=MD[(mol,T,"kappa")]; L=MD[(mol,T,"L")]
            fo.write(f"{mol:<28}{lab.replace(' °C',''):>5}{L:>3}n{em:>9.2f}±{es:<4.2f}{EXP[mol][i]:>9.2f}{km:>10.4f}±{ks:<5.4f}{EXP[mol][2+i]:>10.3f}{MDRHO[mol][i]:>8.3f}{EXP[mol][4+i]:>8.3f}\n")
print("wrote results_table_reconciled.txt")
print("DONE")
