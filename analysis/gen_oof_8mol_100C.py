#!/usr/bin/env python
"""
Out-of-fold XGBoost predictions for the 8 benchmark molecules @ 100 C.
Identical protocol to gen_oof_8mol.py (pooled Train+Test repeated 5-fold CV,
averaged over 10 seeds; ln-viscosity target; kinematic-flagged molecules
converted to dynamic x rho_100C). Writes oof_preds_8mol_100C.json.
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

# molecule -> (SMILES, kinematic?, rho_100C for conversion)
MOLS = {
 "squalane":                          ("CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", False, None),
 "decyl_stearate":                    ("CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCC", True, 0.832),
 "hexyl_diphenylheptane":             ("C(c1ccccc1)CCC(CCCc1ccccc1)CCCCCC", True, 0.870),
 "trioxanonadecane":                  ("CCCCCCOCCOCCOCCCCCC", False, None),
 "cyclohexylnonane":                  ("CCCCCCCCCC1CCCCC1", False, None),
 "bis2ethylhexyl_sebacate":           ("CCCCC(CC)COC(=O)CCCCCCCCC(=O)OCC(CC)CCCC", True, 0.8565),
 "propylheptyl_naphthalene":          ("CCCCCCC(CCC)c1ccc2ccccc2c1", True, 0.879),
 "tetraethyleneglycol_diethyl_ether": ("CCOCCOCCOCCOCCOCC", False, None),
}
TCAN = {k: can(m[0]) for k, m in MOLS.items()}

def pooled_oof(prop):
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

def full_model_pred(prop, mols_missing):
    """full-model OOS prediction for molecules absent from a property's Train+Test."""
    tr = pd.read_csv(os.path.join(DS, f"{prop}_Train_Descriptors.csv"))
    te = pd.read_csv(os.path.join(DS, f"{prop}_Test_Descriptors.csv"))
    df = pd.concat([tr, te], ignore_index=True)
    feats = [c for c in df.columns if c not in ("SMILES", prop)]
    m = XGBRegressor(random_state=0, **HP); m.fit(df[feats].values, df[prop].values)
    # descriptors for the missing molecule must come from another property's sheet
    out = {}
    for prop2 in ["Viscosity_100C", "Thermal_Conductivity_100C", "Density_100C", "Viscosity_40C"]:
        tr2 = pd.read_csv(os.path.join(DS, f"{prop2}_Train_Descriptors.csv"))
        te2 = pd.read_csv(os.path.join(DS, f"{prop2}_Test_Descriptors.csv"))
        d2 = pd.concat([tr2, te2], ignore_index=True)
        cans2 = d2["SMILES"].map(can).values
        for mol in list(mols_missing):
            if mol in out: continue
            idx = np.where(cans2 == TCAN[mol])[0]
            if len(idx):
                f2 = [c for c in d2.columns if c not in ("SMILES", prop2)]
                if f2 == [c for c in d2.columns if c not in ("SMILES", prop2)] and len(f2) == len(feats):
                    out[mol] = float(m.predict(d2[f2].values[idx[:1]])[0])
    return out

result = {}; meta = {}
for prop in ["Viscosity_100C", "Thermal_Conductivity_100C", "Density_100C"]:
    preds, r2, mae, n = pooled_oof(prop)
    result[prop] = preds; meta[prop] = dict(cv_r2=r2, cv_mae=mae, n=n)
    print(f"{prop}: pooled CV R2={r2:.3f} MAE={mae:.4f} (n={n})")

# molecules missing from a property's data -> full-model OOS prediction
for prop in ["Viscosity_100C", "Thermal_Conductivity_100C", "Density_100C"]:
    missing = [m for m, v in result[prop].items() if v is None]
    if missing:
        oos = full_model_pred(prop, missing)
        for m2, v in oos.items():
            result[prop][m2] = v
        print(f"{prop}: full-model OOS for {missing} -> {oos}")

final = {}
for mol, (smi, kin, rho) in MOLS.items():
    v = result["Viscosity_100C"][mol]
    eta = np.exp(v) if v is not None else None
    if eta is not None and kin: eta *= rho
    final[mol] = dict(eta=eta, kappa=result["Thermal_Conductivity_100C"][mol],
                      rho=result["Density_100C"][mol], kinematic=kin)
    print(f"  {mol:34s} eta={eta if eta is None else round(eta,2)}  "
          f"kappa={result['Thermal_Conductivity_100C'][mol]}  rho={result['Density_100C'][mol]}")

json.dump(dict(preds=final, cv=meta),
          open(os.path.join(os.path.dirname(__file__), "oof_preds_8mol_100C.json"), "w"), indent=2)
print("\nsaved oof_preds_8mol_100C.json")
