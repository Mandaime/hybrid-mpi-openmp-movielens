#!/bin/bash
# Vecteurs par l'implementation d'origine (C + MPI)
# usage : run_vectors_mpi.sh <repertoire_donnees> <sortie> [rangs]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$1" && pwd)"; OUT="$2"; RANGS="${3:-8}"
mkdir -p "$OUT"; cd "$OUT"
ln -sf "$DATA/movies.data" movies.data
ln -sf "$DATA/recent_users_seq.txt" recent_users_seq.txt
ln -sf "$ROOT/mpi_original/method_hybrid_para" method_hybrid_para
DEB=$(date +%s)
mpirun --oversubscribe -n "$RANGS" ./method_hybrid_para 100 50 0 movies.data recent_users_seq.txt 4
FIN=$(date +%s)
echo "[MPI] vecteurs : $((FIN-DEB)) s"
