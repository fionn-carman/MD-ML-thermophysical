"""Cache-backed loading of TDM per-step dumps (stress + heat flux), so re-analysis does not
re-read the multi-GB raw dumps or recompute ACFs each time.

Design (all cache lives under CACHE_DIR, regenerable):
  * Per-segment stress/flux decimated to `decim`x (default 5 fs) stored as float32 .npy, written
    once a segment is COMPLETE (its seg<N>_final.restart exists => dump immutable). The running
    segment (no final restart) is re-read each call, so the cache self-extends as segments finish.
  * Per-replica running GK integral eta(t)/kappa(t) stored as .npy keyed by trajectory length
    (row count) — recomputed only when a new segment lengthens the trajectory.

Paths are passed in (no hardcoded user/project), so it is portable to any account.
"""
import os
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

# Green-Kubo unit conversions (real units).
KB = 1.3806504e-23
ATM2PA = 101325.0
A2M = 1.0e-10
FS2S = 1.0e-15
MPAS = 1.0e3
KCAL2J = 4186.0 / 6.02214e23
CONVERT_VISC = ATM2PA**2 * FS2S * A2M**3 * MPAS   # <P P>[atm^2]*V[A^3]*dt[fs] -> mPa.s
CONVERT_TC = KCAL2J**2 / FS2S / A2M               # <J J>*dt -> W/(m.K) (with /(KB T^2 V))

NCOL = {"stress": 6, "flux": 3}
PREFIX = {"stress": "Stress_perstep", "flux": "HeatFlux_perstep"}


def _read_decim(path, decim):
    """Robust per-step read (skips a truncated final line from a killed job), decimated."""
    d = pd.read_csv(path, sep=r"\s+", comment="#", header=None, engine="c", on_bad_lines="skip")
    a = d.apply(pd.to_numeric, errors="coerce").dropna().to_numpy()
    return a[::decim, 1:]  # drop timestep col 0; keep the tensor/flux components


def _save_npy(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


class TDMCache:
    def __init__(self, dumps_dir, cache_dir, T="313.15", decim=1, dump_fs=5.0):
        self.dumps = dumps_dir          # <...>/<mol> containing run_<i>/
        self.cache = cache_dir          # <...>/<mol> cache root
        self.T = T
        self.decim = decim              # extra stride on the dumped samples (1 = keep all)
        self.dump_fs = float(dump_fs)   # LAMMPS dump interval (fs between written samples)
        self.dt = self.dump_fs * decim  # fs between the samples used for the ACF

    # ---- file helpers ----
    def _run(self, rid):
        return os.path.join(self.dumps, f"run_{rid}")

    def _seg_files(self, rid, kind):
        rdir = self._run(rid)
        if not os.path.isdir(rdir):
            return []
        pre = PREFIX[kind]
        segs = []
        for f in os.listdir(rdir):
            if f.startswith(f"{pre}_T{self.T}K_run{rid}_seg") and f.endswith(".out"):
                s = int(f.split("_seg")[-1].split(".")[0])
                segs.append((s, os.path.join(rdir, f)))
        return sorted(segs)

    def _seg_complete(self, rid, seg):
        return os.path.isfile(os.path.join(
            self._run(rid), f"prod_T{self.T}K_run{rid}_seg{seg}_final.restart"))

    def _seg_array(self, rid, kind, seg, path):
        cp = os.path.join(self.cache, f"run_{rid}", f"{kind}_seg{seg}.npy")
        if self._seg_complete(rid, seg) and os.path.isfile(cp):
            return np.load(cp)
        a = _read_decim(path, self.decim)[:, :NCOL[kind]].astype(np.float32)
        if self._seg_complete(rid, seg):
            _save_npy(cp, a)
        return a

    # ---- public loading ----
    def load(self, rid, kind):
        """Concatenated decimated series (Nstep, ncol) across segments; None if no data."""
        parts = []
        for seg, path in self._seg_files(rid, kind):
            a = self._seg_array(rid, kind, seg, path)
            if seg > 1:
                a = a[1:]  # drop boundary step duplicated from previous segment
            if len(a) > 10:
                parts.append(a)
        return np.vstack(parts).astype(np.float64) if parts else None

    def volume(self, rid):
        f = os.path.join(self._run(rid), f"volume_T{self.T}K_run{rid}.txt")
        return float(np.loadtxt(f))

    def replicas(self):
        return sorted(int(d.split("_")[1]) for d in os.listdir(self.dumps)
                      if d.startswith("run_") and os.path.isdir(self._run(int(d.split("_")[1]))))

    # ---- ACFs and running integrals ----
    @staticmethod
    def acf(x):
        n = len(x)
        xm = x - x.mean()
        f = np.fft.rfft(xm, n=2 * n)
        return np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)

    def stress_acf(self, stress):
        """Maginn combination of the 6 pressure-tensor autocorrelations."""
        Pxx, Pyy, Pzz, Pxy, Pxz, Pyz = stress.T
        return (self.acf(Pxy) + self.acf(Pxz) + self.acf(Pyz)) / 6.0 \
            + (self.acf(Pxx - Pyy) + self.acf(Pyy - Pzz) + self.acf(Pxx - Pzz)) / 24.0

    def flux_acf(self, flux):
        Jx, Jy, Jz = flux.T
        return (self.acf(Jx) + self.acf(Jy) + self.acf(Jz)) / 3.0

    def eta_running(self, stress, V):
        C = self.stress_acf(stress)
        return cumulative_trapezoid(C, dx=self.dt, initial=0.0) * (V * CONVERT_VISC) / (KB * float(self.T))

    def kappa_running(self, flux, V):
        C = self.flux_acf(flux)
        Tk = float(self.T)
        return cumulative_trapezoid(C, dx=self.dt, initial=0.0) * CONVERT_TC / (KB * Tk * Tk * V)

    def running(self, rid, kind):
        """Cached running integral (eta for stress, kappa for flux), keyed by length."""
        series = self.load(rid, kind)
        if series is None:
            return None, None
        V = self.volume(rid)
        n = len(series)
        cp = os.path.join(self.cache, f"run_{rid}", f"{'eta' if kind == 'stress' else 'kappa'}_full_{n}.npy")
        if os.path.isfile(cp):
            return np.load(cp).astype(np.float64), V
        prof = (self.eta_running(series, V) if kind == "stress"
                else self.kappa_running(series, V)).astype(np.float32)
        _save_npy(cp, prof)
        d = os.path.dirname(cp)
        for fn in os.listdir(d):  # prune stale-length copies
            if fn.startswith(("eta_full_", "kappa_full_")) and fn != os.path.basename(cp) \
                    and fn.split("_")[0] == os.path.basename(cp).split("_")[0]:
                try:
                    os.remove(os.path.join(d, fn))
                except OSError:
                    pass
        return prof.astype(np.float64), V
