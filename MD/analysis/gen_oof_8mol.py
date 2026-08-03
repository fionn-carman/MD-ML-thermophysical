#!/usr/bin/env python
"""
Out-of-fold XGBoost predictions for the 8 benchmark molecules @ 40 C.
Pooled (Train+Test) repeated 5-fold CV, averaged over 10 seeds -> a stable,
leakage-free prediction for every molecule. Viscosity target is ln-transformed and
stored in MIXED units (raw Experimental column); kinematic-flagged molecules are
converted to dynamic (x rho) to match MD/experiment. TC and density are raw targets.
Model hyperparameters taken from the retrained_xgboost joblibs (max_depth 6, eta 0.3, 2000 trees).
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

DS = "/Users/fionncarman/Desktop/HIGH_THROUGHPUT_STUDIES/MLForTribology/GeneticAlgoMLRun/ModelsandDatasets"
HP = dict(n_estimators=2000, max_depth=6, learning_rate=0.3, reg_lambda=1, reg_alpha=0,
          subsample=1, colsample_bytree=1, n_jobs=4)
SEEDS = list(range(10)); NSPLIT = 5

def can(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.MolToSmiles(m) if m else None

# molecule -> (SMILES, kinematic?, rho_for_conversion)  [rho only used if kinematic]
MOLS = {
 "squalane":                          ("CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", False, None),
 "decyl_stearate":                    ("CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCC", True, 0.863),
 "hexyl_diphenylheptane":             ("C(c1ccccc1)CCC(CCCc1ccccc1)CCCCCC", True, 0.904),
 "trioxanonadecane":                  ("CCCCCCOCCOCCOCCCCCC", False, None),
 "cyclohexylnonane":                  ("CCCCCCCCCC1CCCCC1", False, None),
 "bis2ethylhexyl_sebacate":           ("CCCCC(CC)COC(=O)CCCCCCCCC(=O)OCC(CC)CCCC", True, 0.90),
 "propylheptyl_naphthalene":          ("CCCCCCC(CCC)c1ccc2ccccc2c1", True, 0.914),
 "tetraethyleneglycol_diethyl_ether": ("CCOCCOCCOCCOCCOCC", False, None),
}
TCAN = {k: can(m[0]) for k, m in MOLS.items()}

def pooled_oof(prop):
    """return dict mol->pred (in target units), plus CV metrics."""
    tr = pd.read_csv(os.path.join(DS, f"{prop}_Train_Descriptors.csv"))
    te = pd.read_csv(os.path.join(DS, f"{prop}_Test_Descriptors.csv"))
    df = pd.concat([tr, te], ignore_index=True)
    feats = [c for c in df.columns if c not in ("SMILES", prop)]
    X = df[feats].values; y = df[prop].values
    cans = df["SMILES"].map(can).values
    oof_acc = np.zeros(len(y)); r2s = []; maes = []
    for seed in SEEDS:
        kf = KFold(n_splits=NSPLIT, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for trI, vaI in kf.split(X):
            m = XGBRegressor(random_state=seed, **HP); m.fit(X[trI], y[trI]); oof[vaI] = m.predict(X[vaI])
        oof_acc += oof
        r2s.append(r2_score(y, oof)); maes.append(mean_absolute_error(y, oof))
    oof_acc /= len(SEEDS)
    out = {}
    for mol, c in TCAN.items():
        idx = np.where(cans == c)[0]
        out[mol] = float(oof_acc[idx[0]]) if len(idx) else None
    return out, float(np.mean(r2s)), float(np.mean(maes)), len(y)

result = {}
meta = {}
for prop in ["Viscosity_40C", "Thermal_Conductivity_40C", "Density_40C"]:
    preds, r2, mae, n = pooled_oof(prop)
    result[prop] = preds; meta[prop] = dict(cv_r2=r2, cv_mae=mae, n=n)
    print(f"{prop}: pooled CV R2={r2:.3f} MAE={mae:.4f} (n={n})")

# assemble dynamic-converted values
final = {}
for mol, (smi, kin, rho) in MOLS.items():
    v = result["Viscosity_40C"][mol]
    eta = np.exp(v) if v is not None else None          # target was ln(visc)
    if eta is not None and kin: eta *= rho              # kinematic -> dynamic
    final[mol] = dict(
        eta=eta,
        kappa=result["Thermal_Conductivity_40C"][mol],
        rho=result["Density_40C"][mol],
        kinematic=kin)
    print(f"  {mol:34s} eta={eta if eta is None else round(eta,2)}  "
          f"kappa={result['Thermal_Conductivity_40C'][mol]}  rho={result['Density_40C'][mol]}")

json.dump(dict(preds=final, cv=meta), open(os.path.join(os.path.dirname(__file__), "oof_preds_8mol.json"), "w"), indent=2)
print("\nsaved oof_preds_8mol.json")
