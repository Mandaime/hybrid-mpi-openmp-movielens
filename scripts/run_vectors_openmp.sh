#!/bin/bash
# Vecteurs par l'approche MPI + OpenMP
# usage : run_vectors_openmp.sh <repertoire_donnees> <sortie> [Tmax] [rangs] [serveur_threads]
set -e
MPIRUN="${MPIRUN:-mpirun}"
OVERSUB=""
if "$MPIRUN" --help 2>&1 | grep -q -- "--oversubscribe"; then OVERSUB="--oversubscribe"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$1" && pwd)"; OUT="$2"; TMAX="${3:-100}"; RANGS="${4:-8}"; SRV="${5:-8}"
mkdir -p "$OUT"
DEB=$(date +%s)
"$MPIRUN" $OVERSUB -n "$RANGS" "$ROOT/mpi_openmp/vectors_hybride" \
    --movies "$DATA/movies.data" --sequences "$DATA/recent_users_seq.txt" \
    --outdir "$OUT" --data-mode shared --server-threads "$SRV" --threads 1 \
    --features 4 --max-movies "$TMAX" --max-iter 50 --epsilon 1e-10 \
    --criterion legacy --merge 1
FIN=$(date +%s)
echo "[MPI+OpenMP] vecteurs : $((FIN-DEB)) s"
