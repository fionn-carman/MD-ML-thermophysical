#!/usr/bin/env python3
"""Matched decyl 40 C pair (consistent style, no titles, capitalised axis label):
  MD_decyl_eta_vs_t_40C.png : viscosity eta(t), full lag, double-exp fit + sigma/eta cutoff.
  MD_decyl_tc_40C.png       : thermal cond. lambda(t), zoomed to the fit regime (0-20 ps),
                              10 ps cutoff, kappa = replica mean +/- replica std.
Shared style: grey +/-sigma band, blue replicas solid->grey dotted beyond cutoff,
black mean solid->dashed, dashed cutoff line."""
import os, json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"figures")
KB=1.3806504e-23;ATM2PA=101325.0;A2M=1e-10;FS2S=1e-15;MPAS=1e3
KCAL2J=4184.0/6.02214076e23; CV=ATM2PA**2*FS2S*A2M**3*MPAS; CT=KCAL2J**2/FS2S/A2M
T="313.15"; EX_ETA=12.95; EX_TC=0.160
d=np.load(os.path.join(HERE,f"acf_decyl_stearate_T{T}.npz")); dt=float(d["dt_fs"])
V=json.load(open(os.path.join(HERE,f"tdm_decyl_stearate_T{T}.json")))["mean_volume_A3"]
XLAB="Integration time $t$ (ps)"; XLAB_C="Correlation time $t$ (ps)"

def panel_label(ax,tag): ax.text(-0.02,1.03,tag,transform=ax.transAxes,fontsize=14,fontweight="bold",va="bottom",ha="right")

def double_exp(t,y,a,t1,t2): return y*(a*t1*(1-np.exp(-t/t1))+(1-a)*t2*(1-np.exp(-t/t2)))/(a*t1+(1-a)*t2)
def cutoff(m,sd,dt,ratio=0.4,t0=2.0):
    s=max(int(t0*1000/dt),1)
    with np.errstate(divide="ignore",invalid="ignore"): bad=(m[s:]>0)&(sd[s:]/np.abs(m[s:])>ratio)
    return s+int(np.argmax(bad)) if bad.any() else len(m)-1
def fit_eta(m,dt,c,t0=2.0,mp=2000):
    s=max(int(t0*1000/dt),1); idx=np.arange(s,c)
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
def kap_run(a,V,T,dt): return cumulative_trapezoid(a.astype(float),dx=dt,initial=0.)*CT/(KB*float(T)**2*V)

def replicas_meanband(ax,t,P,ci):
    m,sd=P.mean(0),P.std(0,ddof=1)
    ax.fill_between(t,m-sd,m+sd,color="0.8",alpha=.8,zorder=1)
    for j,row in enumerate(P):
        ax.plot(t[:ci+1],row[:ci+1],color="tab:blue",lw=.5,alpha=.35,zorder=2,
                label="Replicas" if j==0 else None)
        ax.plot(t[ci:],row[ci:],color="0.6",lw=.45,alpha=.4,ls=":",zorder=2)
    ax.plot(t[:ci+1],m[:ci+1],"k",lw=1.8,zorder=5,label="Replica mean")
    ax.plot(t[ci:],m[ci:],"k",lw=1.4,ls="--",zorder=5)

def acf_panel(ax,S,dt_fs,xmax,ci_t):
    """Normalised mean ACF C(t)/C(0) with faint replicas, fit region + cutoff line."""
    Cn=S.astype(float); C0=Cn.mean(0)[0]; tC=np.arange(Cn.shape[1])*dt_fs/1000.
    for row in Cn: ax.plot(tC,row/C0,color="tab:blue",lw=.4,alpha=.3,zorder=2)
    ax.plot(tC,Cn.mean(0)/C0,"k",lw=1.4,zorder=5)
    ax.axhline(0,color="0.6",lw=.6,zorder=1)
    ax.set_xlim(0,xmax); ax.set_ylabel(r"$C(t)/C(0)$")

# ---------- viscosity (full lag): ACF above, running integral below ----------
Lv=max(int(x) for x in d["lengths_ns"] if f"eta_run_L{int(x)}" in d.files)
P=d[f"eta_run_L{Lv}"].astype(float); dtv=float(d[f"run_dt_L{Lv}"]); tv=np.arange(P.shape[1])*dtv/1000.
m,sd=P.mean(0),P.std(0,ddof=1); ci=cutoff(m,sd,dtv); est,p=fit_eta(m,dtv,ci); _,eb=eta_boot(P,dtv)
Sv=d[f"stress_acf_L{Lv}"]; dts=float(d["dt_fs"])
fig,(axa,ax)=plt.subplots(2,1,figsize=(8,6.6),gridspec_kw=dict(height_ratios=[1,2]))
acf_panel(axa,Sv,dts,10,tv[ci])          # full SACF decay on its own short axis
axa.set_ylim(-0.15,1.05); axa.set_xlabel(XLAB_C)
replicas_meanband(ax,tv,P,ci)
ax.axvspan(2.0,tv[ci],color="tab:orange",alpha=.14,lw=0,zorder=1,label="Fit region")
ax.plot(tv[:ci+1],double_exp(tv[:ci+1]*1000.,*p),color="tab:orange",lw=2.3,zorder=6,label="Double-exp fit")
ax.plot(tv[ci:],double_exp(tv[ci:]*1000.,*p),color="tab:orange",lw=2.0,ls="--",zorder=6)
ax.axvline(tv[ci],color="k",ls="--",lw=1.1,zorder=4)
ax.annotate(r"$\sigma_\eta/\eta_\infty=0.4$",xy=(tv[ci],1.55*est),
            xytext=(tv[ci]+1600,1.75*est),fontsize=9,va="center",
            arrowprops=dict(arrowstyle="->",lw=1.0))
ax.set_ylim(-1.1*est,2.4*est); ax.set_xlim(0,8000)
ax.set_xlabel(XLAB); ax.set_ylabel(r"$\eta(t)$ (mPa·s)")
ax.legend(fontsize=9,loc="upper right",frameon=False)
panel_label(axa,"(a)"); panel_label(ax,"(b)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"MD_decyl_eta_vs_t_40C.png"),dpi=300); print("wrote MD_decyl_eta_vs_t_40C.png")

# ---------- thermal conductivity (read = ACF-death .. +10 ps window) ----------
Lk=max(int(x) for x in d["lengths_ns"] if f"flux_acf_L{int(x)}" in d.files)
Cn=d[f"flux_acf_L{Lk}"].mean(0); cn=Cn/Cn[0]; tC=np.arange(len(cn))*dt/1000.
nf=cn[int(30*1000/dt):].std()                              # ACF noise floor
sw=max(int(1*1000/dt),1); ac=np.convolve(np.abs(cn),np.ones(sw)/sw,mode="same")
hold=int(5*1000/dt); tdeath=tC[-1]
for i in range(int(0.4*1000/dt),len(cn)-hold):
    if (ac[i:i+hold]<2*nf).all(): tdeath=tC[i]; break
w0,w1=tdeath,tdeath+10.0                                    # fit window
K=np.array([kap_run(f,V,T,dt) for f in d[f"flux_acf_L{Lk}"]]); tk=np.arange(K.shape[1])*dt/1000.
a,b=int(w0*1000/dt),int(w1*1000/dt); per=K[:,a:b].mean(1)
lam=float(per.mean()); std=float(per.std(ddof=1))
fig,(axa,ax)=plt.subplots(2,1,figsize=(8,6.6),gridspec_kw=dict(height_ratios=[1,2]))
acf_panel(axa,d[f"flux_acf_L{Lk}"],dt,10,w0)   # full HCACF decay on its own short axis
axa.set_ylim(-0.15,1.05); axa.set_xlabel(XLAB_C)
replicas_meanband(ax,tk,K,b)                               # solid to window end, dotted beyond
ax.axvspan(w0,w1,color="tab:orange",alpha=.14,lw=0,zorder=1,label="Fit region")
ax.axvline(w0,color="k",ls="--",lw=1.1,zorder=4); ax.axvline(w1,color="k",ls="--",lw=1.1,zorder=4)
ax.set_xlim(0,50); ax.set_ylim(0,0.45)
ax.set_xlabel(XLAB); ax.set_ylabel(r"$\lambda(t)$ (W m$^{-1}$ K$^{-1}$)")
ax.legend(fontsize=9,loc="upper right",frameon=False)
panel_label(axa,"(a)"); panel_label(ax,"(b)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"MD_decyl_tc_40C.png"),dpi=300)
print(f"wrote MD_decyl_tc_40C.png (ACF death={tdeath:.1f}ps, window {w0:.0f}-{w1:.0f}ps, lambda={lam:.3f}+/-{std:.3f}, {lam/EX_TC:.2f}x)")
