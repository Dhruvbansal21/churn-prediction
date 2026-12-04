# Churn Prediction Paper Utilities

This repository contains supporting scripts for a research paper on temporally
valid customer churn prediction using the UCI Online Retail II data. The paper
studies RFM segmentation, churn-risk modelling, calibration, and retention
prioritisation.

## Files

- `audit_citations.py` checks citations, bibliography entries, reference-library
  membership, bibliography order, and DOI metadata. It writes
  `citation_audit_report.md`.
- `audit_numbers.py` checks selected values in the manuscript against saved
  analysis outputs.
- `make_tables.py` regenerates LaTeX tables and `numbers_used.json` from saved
  analysis outputs.
- `regen_figures.py` regenerates selected figures from saved outputs and the
  frozen model specification.
- `build.sh` regenerates the tables and compiles `main.tex` with LaTeX and
  BibTeX.

## Requirements

The citation audit requires Python, `pandas`, and `requests`, plus an internet
connection for Crossref DOI checks. The other scripts also use packages such as
`numpy`, `matplotlib`, `shap`, `scikit-learn`, and `catboost`, as well as
project-specific Python modules. Building the paper requires `pdflatex` and
`bibtex`.

Use the dependency versions and environment from the complete analysis project;
this repository does not currently include a dependency lockfile.

## Running

Run scripts from the complete project's expected directory structure. For
example:

```bash
python audit_citations.py
python audit_numbers.py
python make_tables.py
python regen_figures.py
bash build.sh
```

`build.sh` runs `make_tables.py` before compiling the paper. The Python scripts
expect manuscript files, saved model outputs, datasets or derived data, and
project-specific modules in locations outside or alongside the `paper`
directory.

## Scope and reproducibility

This repository contains supporting paper utilities, not the complete model
training pipeline or its input data. A fresh clone alone is therefore not
sufficient to run every script or reproduce the reported results. The complete
analysis workspace and its outputs are required.
