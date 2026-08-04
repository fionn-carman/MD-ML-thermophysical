# Out-of-distribution study

Everything behind the applicability-domain section of the paper. The four signals are
Mahalanobis distance and mean 5-nearest-neighbour distance in the space of the 100
descriptors ranked most important by each fold's model, mean Tanimoto distance on Morgan
fingerprints, and cross-fold disagreement (the standard deviation across models trained
on different subsets). All are fitted on training data only, within each locked fold.

| File | Contents | Backs |
|---|---|---|
| `ood_test_set.csv` | The 61 OOD molecules: name, SMILES, category (heteroatom, high viscosity, structural) and measured viscosities. | The OOD-set tables in the SI |
| `in_domain_signals.csv` | Every training molecule at both temperatures: out-of-fold prediction, absolute error, the four signals and their training-referenced percentiles. | Degradation figure, discrimination and flag tables |
| `ood_set_predictions.csv` | The same quantities for the OOD molecules. | Error-against-signal figure, the two-axis domain map, per-category RMSE |
| `degradation_bins.csv` | RMSE, MAE and R² per signal-percentile bin. | The degradation figure directly |
| `family_holdout.csv` | Leave-one-family-out RMSE against a size-matched random-split reference, with inflation factors. | The family-holdout table in the response to reviewers |

Errors are on `ln(viscosity / mPa s)`, the space the models are trained in. The
interval-width and coverage columns produced while exploring calibration are not included:
that analysis is not part of the paper.
