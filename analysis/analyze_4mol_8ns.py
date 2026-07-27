#!/usr/bin/env python3
"""Proper 8 ns TDM read for all 4 lubricants at 40 C, using the locked FC methods:
   eta  = bounded weighted double-exp fit (2 ps -> sigma/eta=0.4 cutoff) + bootstrap over replicas
   kappa= running-integral mean over [ACF-death, ACF-death+10 ps], std over replicas
Reuses the exact functions from fig_decyl_paper_final.py."""
import os, json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
KB=1.3806504e-23;ATM2PA=101325.0;A2M=1e-10;FS2S=1e-15;MPAS=1e3
KCAL2J=4184.0/6.02214076e23; CV=ATM2PA**2*FS2S*A2M**3*MPAS; CT=KCAL2J**2/FS2S/A2M
T="313.15"

MOLS = {  # name: (exp_eta_40C, exp_tc_40C)
    "squalane":              (15.06, 0.123),
    "decyl_stearate":        (12.95, 0.160),
    "hexyl_diphenylheptane": (17.22, 0.167),
    "trioxanonadecane":      (6.40,  0.195),
}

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
def kap_run(a,V,Tv,dt): return cumulative_trapezoid(a.astype(float),dx=dt,initial=0.)*CT/(KB*float(Tv)**2*V)

def analyse(mol):
    d=np.load(os.path.join(HERE,f"acf_{mol}_T{T}.npz"))
    V=json.load(open(os.path.join(HERE,f"tdm_{mol}_T{T}.json")))["mean_volume_A3"]
    dt=float(d["dt_fs"])
    # viscosity at max available length
    Lv=max(int(x) for x in d["lengths_ns"] if f"eta_run_L{int(x)}" in d.files)
    P=d[f"eta_run_L{Lv}"].astype(float); dtv=float(d[f"run_dt_L{Lv}"])
    m,sd=P.mean(0),P.std(0,ddof=1); ci=cutoff(m,sd,dtv); est,_=fit_eta(m,dtv,ci); _,eb=eta_boot(P,dtv)
    tcut=ci*dtv/1000.
    # thermal conductivity at max available length (ACF-death window)
    Lk=max(int(x) for x in d["lengths_ns"] if f"flux_acf_L{int(x)}" in d.files)
    Cn=d[f"flux_acf_L{Lk}"].mean(0); cn=Cn/Cn[0]; tC=np.arange(len(cn))*dt/1000.
    nf=cn[int(30*1000/dt):].std()
    sw=max(int(1*1000/dt),1); ac=np.convolve(np.abs(cn),np.ones(sw)/sw,mode="same")
    hold=int(5*1000/dt); tdeath=tC[-1]
    for i in range(int(0.4*1000/dt),len(cn)-hold):
        if (ac[i:i+hold]<2*nf).all(): tdeath=tC[i]; break
    w0,w1=tdeath,tdeath+10.0
    K=np.array([kap_run(f,V,T,dt) for f in d[f"flux_acf_L{Lk}"]])
    a,b=int(w0*1000/dt),int(w1*1000/dt); per=K[:,a:b].mean(1)
    lam=float(per.mean()); lstd=float(per.std(ddof=1))
    return dict(Lv=Lv,eta=est,eta_err=eb,tcut=tcut,Lk=Lk,kap=lam,kap_err=lstd,tdeath=tdeath)

print(f"{'molecule':24s} {'Lη':>3s} {'η∞±boot':>14s} {'exp η':>6s} {'η/exp':>6s}   "
      f"{'Lκ':>3s} {'κ±std':>13s} {'exp κ':>6s} {'κ/exp':>6s}  {'death':>5s}")
rows=[]
for mol,(ee,et) in MOLS.items():
    r=analyse(mol)
    rows.append((mol,r,ee,et))
    print(f"{mol:24s} {r['Lv']:>3d} {r['eta']:>7.2f}±{r['eta_err']:<5.2f} {ee:>6.2f} {r['eta']/ee:>5.2f}x   "
          f"{r['Lk']:>3d} {r['kap']:>6.3f}±{r['kap_err']:<5.3f} {et:>6.3f} {r['kap']/et:>5.2f}x  {r['tdeath']:>4.1f}p")
json.dump({m:{**{k:r[k] for k in r}, "exp_eta":ee, "exp_tc":et} for m,r,ee,et in rows},
          open(os.path.join(HERE,"results_4mol_8ns_40C.json"),"w"), indent=2)
print("\nwrote results_4mol_8ns_40C.json")
