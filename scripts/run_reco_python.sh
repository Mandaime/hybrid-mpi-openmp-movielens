#!/bin/bash
# Recommandations + metriques avec le script Python d'origine (reference)
# usage : run_reco_python.sh <repertoire_vecteurs> [K] [N] [rangs]
set -e
MPIRUN="${MPIRUN:-mpirun}"
OVERSUB=""
if "$MPIRUN" --help 2>&1 | grep -q -- "--oversubscribe"; then OVERSUB="--oversubscribe"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VEC="$1"; K="${2:-20}"; N="${3:-10}"; RANGS="${4:-8}"
cd "$VEC"
ln -sf "$ROOT/python_reference/movie_recommandation_para.py" movie_recommandation_para.py
DEB=$(date +%s)
"$MPIRUN" $OVERSUB -n "$RANGS" "${PYTHON:-python3}" movie_recommandation_para.py --K "$K" --N "$N"
FIN=$(date +%s)
echo "[reco Python] $((FIN-DEB)) s"
