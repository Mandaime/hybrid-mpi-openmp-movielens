#!/bin/bash
# Recommandations + metriques avec le programme C (rapide)
# usage : run_reco_c.sh <repertoire_vecteurs> [K] [N] [rangs] [OMP_threads]
set -e
MPIRUN="${MPIRUN:-mpirun}"
OVERSUB=""
if "$MPIRUN" --help 2>&1 | grep -q -- "--oversubscribe"; then OVERSUB="--oversubscribe"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VEC="$1"; K="${2:-20}"; N="${3:-10}"; RANGS="${4:-8}"
cd "$VEC"
# UserVectors.bin est construit par la fusion (Python) s'il manque
if [ ! -f UserVectors.bin ]; then
    "${PYTHON:-python3}" - "$ROOT" <<'PY'
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "python_reference"))
import movie_recommandation_para as m
m.merge_vectors_bin([f"FeatureVectors_CB_{i}.dat" for i in range(1, 5)],
                    "UserVectors.bin")
print("UserVectors.bin construit")
PY
fi
DEB=$(date +%s)
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" "$MPIRUN" $OVERSUB -n "$RANGS" \
    "$ROOT/mpi_openmp/reco_c" "$K" "$N" UserVectors.bin MovieVectors.csv recent_users_seq.txt
FIN=$(date +%s)
echo "[reco C] $((FIN-DEB)) s"
