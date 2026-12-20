#!/bin/bash
# Chaine complete : les deux approches, de A a Z, avec la recommandation en C.
# usage : run_all.sh <repertoire_donnees> [Tmax] [K] [N] [rangs]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$1" && pwd)"; TMAX="${2:-100}"; K="${3:-20}"; N="${4:-10}"; RANGS="${5:-8}"
mkdir -p "$ROOT/out"
"$ROOT/scripts/build.sh"
"$ROOT/scripts/run_vectors_mpi.sh"    "$DATA" "$ROOT/out/mpi_original" "$RANGS"
"$ROOT/scripts/run_vectors_openmp.sh" "$DATA" "$ROOT/out/mpi_openmp" "$TMAX" "$RANGS"
ln -sf "$DATA/recent_users_seq.txt" "$ROOT/out/mpi_original/recent_users_seq.txt"
ln -sf "$DATA/recent_users_seq.txt" "$ROOT/out/mpi_openmp/recent_users_seq.txt"
echo "== recommandation (C) sur les vecteurs MPI d'origine =="
"$ROOT/scripts/run_reco_c.sh" "$ROOT/out/mpi_original" "$K" "$N" "$RANGS"
echo "== recommandation (C) sur les vecteurs MPI+OpenMP =="
"$ROOT/scripts/run_reco_c.sh" "$ROOT/out/mpi_openmp" "$K" "$N" "$RANGS"
