# Data licensing

The experimental/reference property values in this repository originate from the NIST
Chemistry WebBook and the Landolt-Börnstein series. **Permission to publish these values
has been obtained** (2026), so the full labelled canonical dataset
(`data/canonical_molecules_dynamic.csv`), its source tables (`data/source/`), and all
derived artifacts (OOF predictions with true-label columns, conflict lists) are included
directly.

Requirements that remain:

- Retain the source citations (NIST Chemistry WebBook; Landolt-Börnstein) in any reuse
  of the property values, as done in the manuscript's Data Availability statement.
- Do not present the correlation-recovered labels as direct measurements; per-label
  provenance is recorded in the `viscosity_40c_source` / `viscosity_100c_source` columns
  and the SI provenance table.
