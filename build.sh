#!/bin/bash
# Regenerate tables from saved results, then compile (pdflatex, bibtex, pdflatex x2)
set -e; cd "$(dirname "$0")"; export TEXINPUTS=.: BSTINPUTS=.:
python3 make_tables.py
rm -f main.aux main.bbl main.blg
pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null
grep -c "undefined" main.log || true
