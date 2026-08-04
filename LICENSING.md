# Data licensing

The experimental and critically evaluated reference property values in this repository
originate from the NIST Chemistry WebBook and the Landolt-Börnstein series. **Permission
to publish these values has been obtained** (2026), so the labelled dataset
(`ML/data/dataset.csv`) and everything derived from it are included directly, including
`ML/results/predictions_<property>.csv`, which carry the experimental values alongside
each model's out-of-fold prediction.

The raw compiled source tables and the duplicate-conflict lists used to build the dataset
are not redistributed: they are intermediate products of the compilation, and the audited
result is the released dataset. How the labels were derived from them — the
kinematic-to-dynamic viscosity conversion, the duplicate-conflict policy, and the
resulting counts — is recorded in `ML/data/dataset.report.json` and in the manuscript
Methods.

Requirements that remain:

- Retain the source citations (NIST Chemistry WebBook; Landolt-Börnstein) in any reuse
  of the property values, as done in the manuscript's Data Availability statement.
- Do not present the correlation-recovered labels as direct measurements; per-label
  provenance is recorded in the `viscosity_40c_source` / `viscosity_100c_source` columns
  and the SI provenance table.
