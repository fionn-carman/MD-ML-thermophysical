"""XGBoost on frozen ChemBERTa embeddings, full leakage-free protocol (new combination)."""
import os, sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from thermo_ml_benchmark.run_paper_benchmark import read_fold_assignments, split_frames, normalize_training_data, model_target, static_estimator
from thermo_ml_benchmark.constants import RANDOM_SEED, VISCOSITY_TARGETS
P=Path(__file__).resolve().parents[2]   # repository ML/ directory
OUT=Path(os.environ.get("OUTPUT", P/"results/raw"))/"xgboost_chemberta_embeddings"; (OUT/"models").mkdir(parents=True,exist_ok=True)
emb=pd.read_pickle(os.environ.get("CHEMBERTA_CACHE", P/"training/chemberta_embedding_cache.pkl"))
assign=read_fold_assignments(os.environ.get("DATA", P/"data/dataset.csv"))
data=normalize_training_data(pd.read_csv(os.environ.get("DATA", P/"data/dataset.csv")),assign)
f=lambda s: emb.loc[s].values
TARGETS=os.environ.get("TARGETS_LIST","viscosity_40c viscosity_100c density_40c density_100c thermal_conductivity_40c thermal_conductivity_100c").split()
TRIALS=25; allpred=[]; allmet=[]; allsel=[]
for t in TARGETS:
    for fold in range(5):
        tr,va,te=split_frames(data,assign,fold,t)
        xtr,ytr=f(tr.canonical_smiles.tolist()),model_target(tr,t)
        xva,yva=f(va.canonical_smiles.tolist()),model_target(va,t)
        base,space=static_estimator("xgboost",RANDOM_SEED+fold)
        best,bl=None,1e18
        for params in ParameterSampler(space,n_iter=TRIALS,random_state=RANDOM_SEED+fold):
            m=base.__class__(**{**base.get_params(),**params}).fit(xtr,ytr)
            l=mean_squared_error(yva,m.predict(xva))**0.5
            if l<bl: best,bl=params,l
        allt=pd.concat([tr,va]); xall,yall=f(allt.canonical_smiles.tolist()),model_target(allt,t)
        final=base.__class__(**{**base.get_params(),**best}).fit(xall,yall)
        joblib.dump(final,OUT/"models"/f"xgboost_chemberta_embeddings__{t}__fold_{fold}.joblib")
        xte,yte=f(te.canonical_smiles.tolist()),model_target(te,t)
        p=final.predict(xte)
        rows=te[["molecule_id","canonical_smiles"]].copy()
        rows["experiment"],rows["target"],rows["outer_fold"]="xgboost_chemberta_embeddings",t,fold
        rows["y_true_model_scale"],rows["y_pred_model_scale"]=yte,p
        rows["y_true_original_scale"]=np.exp(yte) if t in VISCOSITY_TARGETS else yte
        rows["y_pred_original_scale"]=np.exp(p) if t in VISCOSITY_TARGETS else p
        allpred.append(rows)
        allmet.append(dict(experiment="xgboost_chemberta_embeddings",target=t,outer_fold=fold,
            rmse=mean_squared_error(yte,p)**0.5,mae=mean_absolute_error(yte,p),r2=r2_score(yte,p),n=len(te)))
        allsel.append(dict(target=t,outer_fold=fold,selected_parameters=json.dumps(best),validation_rmse=bl))
    print(f"done {t}",flush=True)
pd.concat(allpred,ignore_index=True).to_csv(OUT/"predictions.csv",index=False)
met=pd.DataFrame(allmet); met.to_csv(OUT/"metrics.csv",index=False)
pd.DataFrame(allsel).to_csv(OUT/"selected_parameters.csv",index=False)
fs=met.groupby("target")[["rmse","mae","r2"]].agg(["mean","std"]); fs.to_csv(OUT/"metrics_fold_summary.csv")
print("ALL DONE"); print(met.groupby("target").rmse.mean().round(4).to_string())
