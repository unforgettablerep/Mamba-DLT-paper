#!/bin/bash
# Builds the figures as PDF files in figures/, all six or those that are named:
#   bash figures/src/build.sh [teaser] [architecture] [forecasts] [lookback] [stability] [efficiency]
# Figures 1, 2, 4 and 5 are TikZ and need TeX; Figures 3 and 6 are drawn by Python scripts and need Matplotlib.
set -euo pipefail
cd "$(dirname "$0")"
names=("$@")
if [ $# -eq 0 ]; then
  names=(teaser architecture forecasts lookback stability efficiency)
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in "${names[@]}"; do
  case "$name" in
    forecasts) "${PYTHON:-python3}" plot_forecasts.py; continue ;;
    efficiency) "${PYTHON:-python3}" efficiency_plot.py; continue ;;
  esac
  if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$name.tex" > "$tmp/$name.out"; then
    grep -A 4 '^!' "$tmp/$name.out" >&2
    exit 1
  fi
  cp "$tmp/$name.pdf" "../$name.pdf"
  echo "figures/$name.pdf"
done
