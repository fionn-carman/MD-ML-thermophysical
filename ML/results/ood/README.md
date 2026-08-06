# Out-of-distribution study

Everything behind the applicability-domain section of the paper. The four signals are
Mahalanobis distance and mean 5-nearest-neighbour distance in the space of the 100
descriptors ranked most important by each fold's model, mean Tanimoto distance on Morgan
fingerprints, and cross-fold disagreement (the standard deviation across models trained
on different subsets). The three distance signals are fitted on training data only,
within each locked fold, and their percentiles are referenced to the training
distribution. Cross-fold disagreement is a property of the out-of-fold predictions
themselves, so it has no training-referenced percentile; wherever it is binned or ranked
(the degradation figure and `degradation_bins.csv`), its percentile is the rank of each
molecule's `crossfold_std` within the pooled out-of-fold population.

The external test set is the paper's 40 OOD molecules: 21 in the `different_atom`
category (containing an element absent from training — N, P, S or Si) and 19 in the
`high_viscosity` category (measured viscosity above the training range).

| File | Contents | Backs |
|---|---|---|
| `ood_test_set.csv` | The 40 OOD molecules: name, SMILES, category (`different_atom`, `high_viscosity`) and measured viscosities. | The OOD-set tables in the SI |
| `in_domain_signals.csv` | Every training molecule at both temperatures: out-of-fold prediction, absolute error, the four signals, and training-referenced percentiles for the three distance signals. | Degradation figure, discrimination and flag tables |
| `ood_set_predictions.csv` | The same quantities for the OOD molecules. | Error-against-signal figure, the two-axis domain map, per-category RMSE |
| `degradation_bins.csv` | RMSE, MAE and R² per signal-percentile bin for all four signals, including cross-fold disagreement (pooled-rank percentiles, see above). | The degradation figure |
| `family_holdout.csv` | Leave-one-family-out RMSE against a size-matched random-split reference, with inflation factors. | The family-holdout table in the response to reviewers |

Errors are on `ln(viscosity / mPa s)`, the space the models are trained in. The
interval-width and coverage columns produced while exploring calibration are not included:
that analysis is not part of the paper.

These CSVs are self-contained. They were assembled from the authors' working directory
by `ML/training/scripts/build_ood_release.py`, which is an internal packaging script
kept for provenance: it documents how the files were produced but cannot be re-run
without the private intermediates it copies from.
