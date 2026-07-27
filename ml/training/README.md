# Training scripts

Each `train_*.sh` file launches exactly one Table S5 model/representation pair with the shared five-fold benchmark split. They are intentionally separate processes because the macOS builds of XGBoost and PyTorch can conflict through OpenMP when loaded together.

## Usage

Run from the project root after installing the project dependencies:

```bash
bash training/train_xgboost_descriptors.sh
```

The default inputs are:

- `deliverables/folds/canonical_molecules.csv` (closest recoverable benchmark input)
- `deliverables/folds/shared_fold_assignments.csv`
- `data/descriptors` (create with `python -m thermo_ml_benchmark.prepare_descriptor_cache ...`)

Override a location by setting `DATA`, `SPLITS`, `DESCRIPTOR_CACHE`, `OUTPUT`, or `TRIALS`, for example:

```bash
TRIALS=25 OUTPUT=results/table_s5 bash training/train_mlp_selfies.sh
```

`data/thermophysical_properties_with_folds.csv` is the reviewer-facing full dynamic-viscosity
export. It retains duplicate source rows, so do not use it as the default reproduction benchmark
input unless a deliberate duplicate-handling policy is selected and recorded.

## GPU guidance

| Model family | GPU required? | Practical guidance |
|---|---|---|
| XGBoost, random forest, kNN, SVM | No | CPU is appropriate for this data size. XGBoost may benefit from GPU acceleration but does not require it. |
| PyTorch MLP, CNN, transformer | No | CPU smoke tests work; use a GPU for the full 25-trial, five-fold rerun. |
| PyG GAT and MPNN | No | CPU works for this ~1,100-molecule set, but GPU is recommended for repeated tuning. |
| ChemBERTa | No technically, **yes in practice** | Full fine-tuning of the cached 77M checkpoint across folds/trials should be run on a GPU. |

All results are written below `results/table_s5/<model_identifier>/` by default.
