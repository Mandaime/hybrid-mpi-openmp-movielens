#!/bin/bash
# Construit les deux implementations et l'etape de recommandation en C.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "== implementation d'origine (C + MPI) =="
cd "$ROOT/mpi_original"
mpicc -O2 -Wl,-stack_size,0x20000000 -o method_hybrid_para method_hybrid_para.c
echo "   ok (method_hybrid_para)"

echo "== approche MPI + OpenMP =="
cd "$ROOT/mpi_openmp"
make -s
echo "   ok (vectors_hybride)"

echo "== recommandation en C =="
make -s reco
echo "   ok (reco_c)"
