#!/bin/sh
# Convierte las fuentes .py (formato "percent" de jupytext) en notebooks y los ejecuta para que queden con resultados.
# Uso: sh _src/construir.sh [fragmento]     ej.: sh _src/construir.sh 2_IA_Ortomosaicos/01
cd "$(dirname "$0")/.." || exit 1
for src in _src/*/*.py; do
  case "$src" in *"${1:-}"*) ;; *) continue ;; esac
  dst="${src#_src/}"; dst="${dst%.py}.ipynb"
  echo "== $dst"
  .venv/bin/jupytext -q --to ipynb "$src" -o "$dst" &&
  (cd "$(dirname "$dst")" && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
     --ExecutePreprocessor.timeout=3600 "$(basename "$dst")" 2>&1 | grep -vE "^\[NbConvertApp\] (Converting|Writing)") || exit 1
done
