#!/bin/bash
# Builds the figures of the paper, each as a PDF file of its own: figures/src/<name>.tex -> figures/<name>.pdf.
#     bash figures/src/build.sh                 every figure whose source is there
#     bash figures/src/build.sh weights         only this one
# architecture.tex (Figure 1) and weights.tex (appendix) are written by hand; closed_form.tex (Figure 2) and, once the runs
# are there, results.tex (Figure 3) by tables/src/make_tables.py. Needs pdflatex with TikZ, pgfplots and standalone.
set -euo pipefail
cd "$(dirname "$0")"
names=("$@")
if [ $# -eq 0 ]; then
  for name in architecture closed_form results weights; do
    [ -f "$name.tex" ] && names+=("$name")
  done
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in "${names[@]}"; do
  if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$name.tex" > "$tmp/$name.out"; then
    grep -A 4 '^!' "$tmp/$name.out" >&2
    exit 1
  fi
  cp "$tmp/$name.pdf" "../$name.pdf"
  echo "figures/$name.pdf"
done
