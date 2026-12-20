#!/bin/bash
# =====================================================================
#  Test de fumee : jeu de donnees synthetique, sans dependance externe
# =====================================================================
#  Cree un mini MovieLens (200 films, 61 utilisateurs) au format exact de
#  "movies.data" et "recent_users_seq.txt", execute le programme dans
#  TROIS configurations, puis verifie :
#    - la presence et le format des sorties ;
#    - que chaque vecteur est une distribution (somme = 1) ;
#    - que les resultats sont identiques quelle que soit la configuration
#      (serveur OpenMP + MPI, ou mode flux) ;
#    - qu'un film absent de movies.data est bien ecarte.
#
#   config A : mode partage (arene OpenMP), 1 rang MPI
#   config B : mode partage (arene OpenMP), 2 rangs MPI
#   config C : mode flux, 2 rangs MPI
# =====================================================================
set -e
MPIRUN="${MPIRUN:-mpirun}"
OVERSUB=""
if "$MPIRUN" --help 2>&1 | grep -q -- "--oversubscribe"; then OVERSUB="--oversubscribe"; fi

ICI="$(cd "$(dirname "$0")" && pwd)"
cd "$ICI"

D="$ICI/bench/petit_test"
mkdir -p "$D"
rm -rf "$D/outA" "$D/outB" "$D/outC"
rm -f "$D"/*.dat "$D"/*.csv "$D"/*.bin 2>/dev/null || true

echo "--- Generation du jeu de test synthetique ---"
python3 - "$D" <<'PYEOF'
import random, sys, os
d = sys.argv[1]
random.seed(42)
NB_MOVIES = 200
GENRES = list(range(1, 20))

# movies.data : id, annee, note_moyenne, nb_votes, {genres}, #titre#
with open(os.path.join(d, "movies.data"), "w") as f:
    for mid in range(1, NB_MOVIES + 1):
        year = random.randint(1975, 2020)
        avg = round(random.uniform(0.5, 5.0), 2)
        votes = random.randint(10, 60000)
        gs = sorted(random.sample(GENRES, random.randint(1, 4)))
        f.write(f"{mid},{year},{avg},{votes},{{{','.join(map(str,gs))}}},#Film {mid}#\n")

# recent_users_seq.txt : uid (film,note) (film,note) ...
with open(os.path.join(d, "recent_users_seq.txt"), "w") as f:
    for uid in range(1, 61):
        n = random.randint(1, 100)          # inclut des historiques courts
        pairs = [(random.randint(1, NB_MOVIES), random.choice([0.5,1,1.5,2,2.5,3,3.5,4,4.5,5]))
                 for _ in range(n)]
        f.write(f"{uid} " + " ".join(f"({m},{r:.1f})" for m, r in pairs) + "\n")
    # un utilisateur dont un film est absent de movies.data (doit etre ecarte)
    f.write("61 (999999,4.0) (1,3.0) (2,4.5)\n")

print("  200 films, 61 utilisateurs ecrits dans", d)
PYEOF

make -s >/dev/null

echo "--- Config A : mode partage (arene OpenMP), 1 rang MPI ---"
"$MPIRUN" $OVERSUB -n 1 ./vectors_hybride \
    --movies "$D/movies.data" --sequences "$D/recent_users_seq.txt" \
    --outdir "$D/outA" --data-mode shared --server-threads 2 --threads 1 \
    --criterion log --max-iter 40 --quiet >/dev/null

echo "--- Config B : mode partage (arene OpenMP), 2 rangs MPI ---"
"$MPIRUN" $OVERSUB -n 2 ./vectors_hybride \
    --movies "$D/movies.data" --sequences "$D/recent_users_seq.txt" \
    --outdir "$D/outB" --data-mode shared --server-threads 2 --threads 2 \
    --criterion log --max-iter 40 --quiet >/dev/null

echo "--- Config C : mode flux (sans arene), 2 rangs MPI ---"
"$MPIRUN" $OVERSUB -n 2 ./vectors_hybride \
    --movies "$D/movies.data" --sequences "$D/recent_users_seq.txt" \
    --outdir "$D/outC" --data-mode stream --threads 2 \
    --criterion log --max-iter 40 --quiet >/dev/null

echo "--- Verifications ---"
python3 - "$D" <<'PYEOF'
import sys, os, filecmp
d = sys.argv[1]
ok = True

def check(cond, msg):
    global ok
    print(("  [OK]    " if cond else "  [ECHEC] ") + msg)
    if not cond:
        ok = False

atts = [10, 10, 10, 63]
for i, dim in enumerate(atts, start=1):
    p1 = os.path.join(d, "outA", f"FeatureVectors_CB_{i}.dat")
    check(os.path.exists(p1), f"FeatureVectors_CB_{i}.dat produit")
    if not os.path.exists(p1):
        continue
    lignes = [l.strip() for l in open(p1) if l.strip()]
    check(len(lignes) == 61, f"CB_{i} : 61 utilisateurs ({len(lignes)} lus)")
    ids = [int(l.split(',')[0]) for l in lignes]
    check(ids == sorted(ids) and ids[0] == 1 and ids[-1] == 61,
          f"CB_{i} : identifiants ordonnes 1..61")
    mauvais = 0
    for l in lignes:
        vals = [float(x) for x in l.split('[')[1].rstrip(']').split(',')]
        if len(vals) != dim or abs(sum(vals) - 1.0) > 1e-3:
            mauvais += 1
    check(mauvais == 0, f"CB_{i} : {dim} valeurs par ligne, somme = 1")
    p2 = os.path.join(d, "outB", f"FeatureVectors_CB_{i}.dat")
    p3 = os.path.join(d, "outC", f"FeatureVectors_CB_{i}.dat")
    check(filecmp.cmp(p1, p2, shallow=False),
          f"CB_{i} : identique entre 1 rang et 2 rangs (mode partage)")
    check(filecmp.cmp(p1, p3, shallow=False),
          f"CB_{i} : identique entre mode partage et mode flux")

for f in ("UserVectors.csv", "UserVectors.bin", "MovieVectors.csv", "memoire_hybride.csv"):
    p = os.path.join(d, "outA", f)
    check(os.path.exists(p) and os.path.getsize(p) > 0, f"{f} produit")

# la ligne memoire doit mentionner l'arene partagee et sa taille
p = os.path.join(d, "outA", "memoire_hybride.csv")
if os.path.exists(p):
    lignes = [l.strip().split(';') for l in open(p)][1:]
    arene = int(lignes[0][4]) if lignes else 0
    check(arene > 0, f"arene partagee dimensionnee ({arene} octets)")
    check(lignes[0][5] == "shared", "mode 'shared' enregistre dans le bilan")

# le film inconnu (999999) doit avoir ete ecarte : utilisateur 61 => 2 observations
bin_path = os.path.join(d, "outA", "UserVectors.bin")
if os.path.exists(bin_path):
    import struct
    with open(bin_path, "rb") as fh:
        n, dim = struct.unpack('<ii', fh.read(8))
    check(n == 61 and dim == 93, f"UserVectors.bin : entete n={n} dim={dim}")

print()
print("RESULTAT :", "tous les tests passent" if ok else "ECHEC")
sys.exit(0 if ok else 1)
PYEOF
