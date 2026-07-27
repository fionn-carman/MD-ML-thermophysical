#!/usr/bin/env python3
"""Emit truncated-trajectory ACFs for ONE molecule so you can integrate them and run the TDM
analysis yourself (viscosity from the stress ACF, thermal conductivity from the heat-flux ACF).

For each replica it computes, from the first 1, 2, ..., n ns of trajectory:
  * stress ACF   C_P(tau) = Maginn combination of the 6 pressure-tensor autocorrelations
  * heat-flux ACF C_J(tau) = [ACF(Jx)+ACF(Jy)+ACF(Jz)]/3
Each ACF is stored (float32, lag spacing `lag_fs`, capped at `lag_cap_ns` of lag) together with a
per-replica prefactor so a plain cumulative integral gives physical units:
    eta(t)  [mPa.s]  = prefactor_visc[r] * cumulative_trapezoid(C_P[L][r], dx=lag_fs)
    kappa(t)[W/m.K]  = prefactor_tc[r]   * cumulative_trapezoid(C_J[L][r], dx=lag_fs)

Outputs (small, no raw tensors) in --out_dir:
  acf_stress.npz    keys L1..Ln -> (n_replicas, n_lag); lag_fs, lengths_ns, runs, prefactor_visc
  acf_heatflux.npz  keys L1..Ln -> (n_replicas, n_lag); lag_fs, lengths_ns, runs, prefactor_tc
  density.json      per-replica rho + volume + system mass
  metadata.json     SMILES, T, N, atoms, units, integration recipe, experimental values
"""
import argparse, json, os, math
import numpy as np
from tdm_cache import TDMCache, CONVERT_VISC, CONVERT_TC, KB


def system_mass_amu(in_data):
    """Total system mass (amu): sum over atoms of their type mass (atom_style full)."""
    lines = open(in_data).read().splitlines()
    masses, i = {}, next(k for k, l in enumerate(lines) if l.strip() == "Masses")
    for l in lines[i + 2:]:
        if not l.strip():
            if masses:
                break
            continue
        p = l.split(); masses[int(p[0])] = float(p[1])
    j = next(k for k, l in enumerate(lines) if l.strip().startswith("Atoms"))
    tot = 0.0
    for l in lines[j + 2:]:
        if not l.strip():
            if tot > 0:
                break
            continue
        p = l.split()
        if len(p) >= 3:
            tot += masses[int(p[2])]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", required=True)
    ap.add_argument("--dumps_dir", required=True, help="$EPHEMERAL/tdm_pipeline/<mol> with run_<i>/")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--system_dir", required=True, help="molecules/<mol> with in.data, metadata.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--T", default="313.15")
    ap.add_argument("--dump_fs", type=float, default=5.0, help="LAMMPS dump interval in fs (DUMP_EVERY_FS)")
    ap.add_argument("--decim", type=int, default=1, help="extra stride on the dumped samples (1 = use all)")
    ap.add_argument("--acf_stride", type=int, default=2, help="store every acf_stride-th ACF point (5 fs x2 ->10 fs)")
    ap.add_argument("--lag_cap_ns", type=float, default=2.0, help="store ACF lag up to this (per truncation)")
    ap.add_argument("--exp_eta", type=float, default=None)
    ap.add_argument("--exp_tc", type=float, default=None)
    ap.add_argument("--exp_rho", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cache = TDMCache(a.dumps_dir, a.cache_dir, T=a.T, decim=a.decim, dump_fs=a.dump_fs)
    dt = cache.dt                         # fs between samples used for the ACF (5 fs)
    lag_fs = dt * a.acf_stride            # stored ACF lag spacing (10 fs)
    Tk = float(a.T)

    # load all replicas (cached), keep series in memory for truncation
    S, F, V = {}, {}, {}
    for rid in cache.replicas():
        s = cache.load(rid, "stress"); f = cache.load(rid, "flux")
        if s is None or f is None:
            print(f"  run {rid}: skipped (missing dumps)"); continue
        n = min(len(s), len(f))
        S[rid], F[rid], V[rid] = s[:n].astype(np.float32), f[:n].astype(np.float32), cache.volume(rid)
        print(f"  run {rid}: {n} samples ({n*dt/1e6:.2f} ns), V={V[rid]:.0f} A^3")
    rids = sorted(S)
    if len(rids) < 2:
        raise SystemExit("need >= 2 replicas with data")

    max_ns = min(len(S[r]) for r in rids) * dt / 1e6
    lengths = list(range(1, int(math.floor(max_ns)) + 1)) or [round(max_ns, 2)]
    lag_cap = int(a.lag_cap_ns * 1e6 / dt)
    print(f"  truncations (ns): {lengths}   lag_cap {a.lag_cap_ns} ns @ {lag_fs:.0f} fs")

    stress_out, flux_out = {}, {}
    for L in lengths:
        nL = int(L * 1e6 / dt)
        cap = min(lag_cap, nL)
        sa = np.stack([cache.stress_acf(S[r][:nL].astype(np.float64))[:cap][::a.acf_stride] for r in rids]).astype(np.float32)
        fa = np.stack([cache.flux_acf(F[r][:nL].astype(np.float64))[:cap][::a.acf_stride] for r in rids]).astype(np.float32)
        stress_out[f"L{L}"] = sa; flux_out[f"L{L}"] = fa
    runs = np.array(rids)
    pref_visc = np.array([V[r] * CONVERT_VISC / (KB * Tk) for r in rids], dtype=np.float64)
    pref_tc = np.array([CONVERT_TC / (KB * Tk * Tk * V[r]) for r in rids], dtype=np.float64)
    common = dict(lag_fs=np.float64(lag_fs), lengths_ns=np.array(lengths, float), runs=runs)
    np.savez_compressed(os.path.join(a.out_dir, "acf_stress.npz"), **stress_out, **common, prefactor_visc=pref_visc)
    np.savez_compressed(os.path.join(a.out_dir, "acf_heatflux.npz"), **flux_out, **common, prefactor_tc=pref_tc)

    # density (NVT: fixed box; rho = system_mass / (N_A * V))
    NA = 6.02214076e23
    mass_amu = system_mass_amu(os.path.join(a.system_dir, "in.data"))
    rho = {r: mass_amu / NA / (V[r] * 1e-24) for r in rids}
    json.dump({"rho_g_cm3_mean": float(np.mean(list(rho.values()))),
               "per_replica_rho_g_cm3": rho, "per_replica_volume_A3": V,
               "system_mass_amu": mass_amu, "exp_rho_g_cm3": a.exp_rho},
              open(os.path.join(a.out_dir, "density.json"), "w"), indent=2)

    meta = json.load(open(os.path.join(a.system_dir, "metadata.json"))) \
        if os.path.isfile(os.path.join(a.system_dir, "metadata.json")) else {}
    json.dump({
        "molecule": a.mol, "smiles": meta.get("smiles"), "T_K": Tk,
        "n_replicas": len(rids), "atoms_total": meta.get("atoms_per_molecule", 0) * meta.get("n_molecules", 0),
        "n_molecules": meta.get("n_molecules"), "acf_lag_fs": lag_fs, "lengths_ns": lengths,
        "total_ns_per_replica": {int(r): round(len(S[r]) * dt / 1e6, 2) for r in rids},
        "experimental": {"eta_mPa_s": a.exp_eta, "tc_W_mK": a.exp_tc, "rho_g_cm3": a.exp_rho},
        "integration_recipe": {
            "viscosity_mPa_s": "eta(t) = prefactor_visc[r] * cumulative_trapezoid(acf_stress['L<n>'][r], dx=lag_fs)",
            "thermal_cond_W_mK": "kappa(t) = prefactor_tc[r] * cumulative_trapezoid(acf_heatflux['L<n>'][r], dx=lag_fs)",
            "note": "acf keys L1..Ln are ACFs from the first 1..n ns of trajectory; average over replicas, "
                    "apply the TDM sigma/mean cutoff + double-exp for eta, read the 3-10 ps plateau for kappa.",
        },
    }, open(os.path.join(a.out_dir, "metadata.json"), "w"), indent=2)
    print(f"\nwrote truncated-ACF package -> {a.out_dir}  (lengths {lengths} ns, {len(rids)} replicas)")


if __name__ == "__main__":
    main()
