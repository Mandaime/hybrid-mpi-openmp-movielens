#!/usr/bin/env python3
"""
Usage (example):
    mpiexec -n 8 python movie_recommandation_para.py --K 20 --N 20

Options:
    --K    nombre K de voisins pour le KNN (exact, distance de Manhattan)
    --N    nombre N de films recommandes (Top-N)
"""

import os
import sys
import re
import math
import time
import argparse
import csv
import numpy as np
from math import log2, sqrt
from collections import Counter
from scipy.spatial import cKDTree
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def merge_vectors(filenames, outputfile):
    """
    Fusionne plusieurs fichiers contenant des lignes du type :
    id_vect,[v1,v2,...,vk]
    pour produire un fichier où chaque ligne est :
    id_vect, v1, ..., vk, v1', ..., vk'', ...
    """
    if not filenames:
        raise ValueError("Empty list.")

    # --- Lecture de tous les fichiers en mémoire ---
    all_lines = []
    for fname in filenames:
        with open(fname, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            all_lines.append(lines)

    # Vérification du nombre de lignes identique
    n_lines = len(all_lines[0])
    for i, lines in enumerate(all_lines):
        if len(lines) != n_lines:
            raise ValueError(
                f"Le fichier {filenames[i]} contient {len(lines)} lignes, "
                f"alors que les autres en contiennent {n_lines}."
            )

    # --- Parsing et fusion ---
    with open(outputfile, "w", encoding="utf-8") as fout:
        for line_group in zip(*all_lines):
            merged_values = []
            current_id = None

            for line in line_group:
                match = re.match(r"(\d+),\[(.*)\]$", line)
                if not match:
                    raise ValueError(f"Ligne mal formatée : {line}")

                id_vect = match.group(1)
                vector_str = match.group(2)

                if current_id is None:
                    current_id = id_vect
                else:
                    if id_vect != current_id:
                        raise ValueError(
                            f"Incohérence d'identifiants : {current_id} != {id_vect}"
                        )

                values = [v.strip() for v in vector_str.split(",") if v.strip()]
                merged_values.extend(values)

            fout.write(current_id + "," + ",".join(merged_values) + "\n")


# ---------------------------
# 0b. Fichiers binaires mmap-ables (memoire partagee entre processus MPI)
# ---------------------------

# Ints internes (ids films/users) : un seul objet Python par valeur, partage
# par toutes les listes. Divise la memoire des dicts de recommandations
# par ~5 (sinon chaque id duplique coûte 28 octets d'objet int).
_ID_TABLE = list(range(200000))


def _intern(x):
    return _ID_TABLE[x] if 0 <= x < len(_ID_TABLE) else x

def merge_vectors_bin(filenames, binfile):
    """
    Fusionne les fichiers FeatureVectors_CB_*.dat en un binaire compact :
        [n int32][dim int32][ids int32 x n][X float32 n x dim]
    (lignes plus courtes paddees avec des 0 jusqu'a 'dim').
    Ce fichier est ensuite ouvert par tous les rangs via np.memmap :
    les pages physiques sont partagees, chaque processus ne copie rien.
    """
    all_lines = []
    for fname in filenames:
        with open(fname, "r", encoding="utf-8") as f:
            all_lines.append([line.strip() for line in f if line.strip()])

    n_lines = len(all_lines[0])
    for i, lines in enumerate(all_lines):
        if len(lines) != n_lines:
            raise ValueError(
                f"Le fichier {filenames[i]} contient {len(lines)} lignes, "
                f"alors que les autres en contiennent {n_lines}."
            )

    ids = np.empty(n_lines, dtype=np.int32)
    vals = []
    for idx, line_group in enumerate(zip(*all_lines)):
        merged = []
        current_id = None
        for line in line_group:
            m = re.match(r"(\d+),\[(.*)\]$", line)
            if not m:
                raise ValueError(f"Ligne mal formatée : {line}")
            if current_id is None:
                current_id = m.group(1)
            elif m.group(1) != current_id:
                raise ValueError(f"Incohérence d'identifiants : {current_id} != {m.group(1)}")
            merged.extend(float(v) for v in m.group(2).split(",") if v.strip())
        ids[idx] = int(current_id)
        vals.append(merged)

    dim = max(len(v) for v in vals)
    X = np.zeros((n_lines, dim), dtype=np.float32)
    for i, v in enumerate(vals):
        X[i, :len(v)] = v

    with open(binfile, "wb") as f:
        np.asarray([n_lines, dim], dtype=np.int32).tofile(f)
        ids.tofile(f)
        X.tofile(f)


def open_user_vectors_bin(binfile):
    """Ouvre le binaire des vecteurs utilisateurs en memmap lecture seule."""
    hdr = np.memmap(binfile, dtype=np.int32, mode='r', shape=(2,))
    n, dim = int(hdr[0]), int(hdr[1])
    ids = np.memmap(binfile, dtype=np.int32, mode='r', offset=8, shape=(n,))
    X = np.memmap(binfile, dtype=np.float32, mode='r', offset=8 + 4 * n, shape=(n, dim))
    return ids, X


def build_user_seq_bin(textfile, binfile):
    """
    (rank 0 uniquement) Parse recent_users_seq.txt et ecrit le binaire :
        [n int32][nb_max int32][records fixes : nb int32,
         mids int32[nb_max], scores float32[nb_max]]
    uids contigus 1..n -> acces direct data[uid-1].
    """
    rows = []
    nb_max = 0
    with open(textfile, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            uid = int(parts[0])
            pairs = []
            for token in parts[1:]:
                tok = token.strip("()")
                if "," in tok:
                    m_id, score = tok.split(",")
                    pairs.append((int(m_id), float(score)))
            rows.append((uid, pairs))
            nb_max = max(nb_max, len(pairs))

    n = len(rows)
    rec = np.dtype([('nb', np.int32),
                    ('mids', np.int32, (nb_max,)),
                    ('scores', np.float32, (nb_max,))])
    arr = np.zeros(n, dtype=rec)
    for i, (uid, pairs) in enumerate(rows):
        arr[i]['nb'] = len(pairs)
        arr[i]['mids'][:len(pairs)] = [p[0] for p in pairs]
        arr[i]['scores'][:len(pairs)] = [p[1] for p in pairs]

    with open(binfile, "wb") as f:
        np.asarray([n, nb_max], dtype=np.int32).tofile(f)
        arr.tofile(f)
    return n


class UserSeqBin:
    """
    Sequences utilisateurs mappees en memoire (mmap lecture seule) :
    les pages physiques du fichier sont partagees entre tous les rangs MPI,
    chaque processus ne stocke donc aucune copie des donnees.
    """

    def __init__(self, binfile):
        hdr = np.memmap(binfile, dtype=np.int32, mode='r', shape=(2,))
        self.n, self.nb_max = int(hdr[0]), int(hdr[1])
        rec = np.dtype([('nb', np.int32),
                        ('mids', np.int32, (self.nb_max,)),
                        ('scores', np.float32, (self.nb_max,))])
        self.data = np.memmap(binfile, dtype=rec, mode='r', offset=8, shape=(self.n,))

    def record(self, uid):
        """Enregistrement de l'utilisateur uid (uids contigus 1..n)."""
        return self.data[uid - 1]

    def mids(self, uid):
        """Vue numpy des films regardes par uid."""
        r = self.record(uid)
        return r['mids'][:r['nb']]

    def scored(self, uid):
        """Dict {mid: score} de uid (construit a la demande, petit)."""
        r = self.record(uid)
        return {int(m): float(s)
                for m, s in zip(r['mids'][:r['nb']], r['scores'][:r['nb']])}


# ---------------------------
# Utilities for partitioning
# ---------------------------

def chunk_indices(n, p, r):
    """Return list of indices assigned to rank r out of p for range(n) using block partition."""
    base = n // p
    rem = n % p
    start = r * base + min(r, rem)
    length = base + (1 if r < rem else 0)
    end = start + length
    return list(range(start, end))


# ---------------------------
# 1. KNN computation (parallel)
# ---------------------------

def knn_user_vectors_parallel(input_bin, output_file, K, METRIC):
    """
    KNN exact (distance de Manhattan, p=1) via scipy.spatial.cKDTree.
    Les vecteurs sont lus via np.memmap : les pages du fichier binaire
    sont partagees entre tous les rangs MPI (aucune copie par processus).
    Seul l'arbre cKDTree est construit par chaque rang (incompressible).
    Deterministe.
    """
    # --- Step A: open the shared binary (mmap, read-only) ---
    ids, X = open_user_vectors_bin(input_bin)
    n = len(ids)

    # --- Step D: determine chunk ---
    inds = chunk_indices(n, size, rank)

    # --- Step E: compute the K nearest neighbours (exact, cKDTree) ---
    tree = cKDTree(X, compact_nodes=True, copy_data=False)
    partial_lines = []
    CHUNK = 500
    for start in range(0, len(inds), CHUNK):
        chunk = inds[start:start + CHUNK]
        # k plus proches voisins, triés par distance croissante,
        # incluant l'utilisateur lui-même (distance 0)
        _, nn = tree.query(X[chunk], k=K, p=1)
        for r, i in enumerate(chunk):
            neighbor_ids = [str(int(ids[idx])) for idx in nn[r]]
            partial_lines.append((i, ",".join(neighbor_ids)))

    # --- Step F: gather & merge ---
    all_partials = comm.gather(partial_lines, root=0)
    if rank == 0:
        combined = {}
        for proc_list in all_partials:
            for idx, line in proc_list:
                combined[idx] = line

        with open(output_file, "w", encoding="utf-8") as fout:
            for i in range(n):
                fout.write(combined[i] + "\n")
				

# ---------------------------
# 3. initial_recommendations_parallel
# ---------------------------

def initial_recommendations_parallel(neigh_file, seq, out_file):
    """
    seq : UserSeqBin (sequences mappees en memoire, partagees entre rangs)
    For each line (user) the function gathers movies watched by neighbors and writes initial_recoms.
    """
    with open(neigh_file, "r", encoding="utf-8") as fin:
        neigh_lines = [line.rstrip("\n") for line in fin]

    n = len(neigh_lines)
    inds = chunk_indices(n, size, rank)

    partial_rows = []

    for i in inds:
        line = neigh_lines[i]
        tokens = [t.strip() for t in line.strip().split(",") if t.strip()]
        if not tokens:
            continue

        try:
            user_id = int(tokens[0])
            neighbors = tokens[1:]
        except ValueError:
            user_id = i
            neighbors = tokens

        rec_set = set()

        for n_str in neighbors:
            try:
                nid = int(n_str)
            except ValueError:
                continue
            if 1 <= nid <= seq.n:
                # ids internes : objets int partages, listes ~4x plus legeres
                rec_set.update(_intern(int(x)) for x in seq.mids(nid))

        partial_rows.append((i, user_id, list(rec_set)))

    # Chaque rang ecrit ses lignes dans un fichier temporaire (le rang 0
    # n'accumule plus les listes de tous les rangs : pic memoire reduit).
    tmp = f"{out_file}.rank{rank}"
    with open(tmp, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        for i, uid, recs in partial_rows:
            writer.writerow([uid] + recs)

    comm.Barrier()
    if rank == 0:
        with open(out_file, "w", newline="", encoding="utf-8") as fout:
            for r in range(size):
                with open(f"{out_file}.rank{r}", encoding="utf-8") as fin:
                    fout.write(fin.read())
                os.remove(f"{out_file}.rank{r}")


# ---------------------------
# 4. load_movie_vectors
# ---------------------------

def load_movie_vectors(file_path):
    movie_vectors = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            mid = _intern(int(parts[0]))
            vec = np.array(list(map(float, parts[1:])), dtype=float)
            movie_vectors[mid] = vec
    return movie_vectors


# ---------------------------
# 5. load_recoms
# ---------------------------

def load_recoms(file_path):
    initial_recoms = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if not parts or parts[0] == '':
                continue
            uid = _intern(int(parts[0]))
            if len(parts) > 1:
                recoms = [_intern(int(x)) for x in parts[1:] if x]
            else:
                recoms = []
            initial_recoms[uid] = recoms
    return initial_recoms


# ---------------------------
# 6. compute_importance_parallel
# ---------------------------

def compute_importance_parallel(seq, movie_vectors,
                                initial_recoms, output_importance,
                                output_recom, N):

    users = list(range(1, seq.n + 1))
    n = len(users)
    inds = chunk_indices(n, size, rank)

    partial_lines_imp = []
    partial_lines_rec = []

    for idx in inds:
        user = users[idx]
        watched_dict = seq.scored(user)

        if user not in initial_recoms:
            continue

        # extract valid movies seen by the user
        user_movies = [m for m in watched_dict.keys() if m in movie_vectors]
        user_scores = np.array([watched_dict[m] for m in user_movies], dtype=float)

        if len(user_movies) == 0:
            continue

        X_vectors = np.array([movie_vectors[m] for m in user_movies])
        recom_list = initial_recoms.get(user, [])
        recom_counter = Counter(recom_list)

        results = []   # (movie_id, importance)

        for y, Vuy in recom_counter.items():
            if y not in movie_vectors or Vuy == 0:
                continue

            vec_y = movie_vectors[y]

            distances = np.abs(X_vectors - vec_y).sum(axis=1)
            contribs = user_scores / (distances + 1e-150)
            w = Vuy *contribs.sum()

            if w > 0:
                importance = math.log(w)
                results.append((y, importance))

        #    - décroissant par importance réelle
        #    - croissant par movie_id
        results.sort(key=lambda x: (-x[1], x[0]))
			
        if results:
            # build importance line
            line_imp = str(user) + " " + " ".join(
                f"({y},{imp:g})" for y, imp in results
            )

            # topN recommendations
            topN = [str(y) for y, _ in results[:N]]
            line_rec = str(user) + "," + ",".join(topN)

            partial_lines_imp.append((idx, line_imp))
            partial_lines_rec.append((idx, line_rec))

    # Chaque rang ecrit ses lignes dans des fichiers temporaires
    # (les lignes de chaque rang sont deja triees par indice utilisateur,
    # et les blocs de rangs sont contigus -> la concatenation preserve l'ordre).
    tmp_imp = f"{output_importance}.rank{rank}"
    tmp_rec = f"{output_recom}.rank{rank}"
    with open(tmp_imp, "w", encoding="utf-8") as f_imp, \
         open(tmp_rec, "w", encoding="utf-8") as f_rec:
        for idx, line in partial_lines_imp:
            f_imp.write(line + "\n")
        for idx, line in partial_lines_rec:
            f_rec.write(line + "\n")

    comm.Barrier()
    if rank == 0:
        for out in (output_importance, output_recom):
            with open(out, "w", encoding="utf-8") as fout:
                for r in range(size):
                    with open(f"{out}.rank{r}", encoding="utf-8") as fin:
                        fout.write(fin.read())
                    os.remove(f"{out}.rank{r}")


# ---------------------------
# 7. Utility functions
# ---------------------------

def manhattan_distance(v1, v2):
    return np.abs(v1 - v2).sum()


def compute_dmax(movie_vectors):
    if not movie_vectors:
        return 0.0

    movie_ids = list(movie_vectors.keys())
    vectors = np.array([movie_vectors[mid] for mid in movie_ids])

    candidate_ids = set()
    for dim in range(vectors.shape[1]):
        min_idx = np.argmin(vectors[:, dim])
        max_idx = np.argmax(vectors[:, dim])
        candidate_ids.add(movie_ids[min_idx])
        candidate_ids.add(movie_ids[max_idx])

    candidates = list(candidate_ids)
    cand_vecs = np.array([movie_vectors[mid] for mid in candidates])

    dmax = 0.0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            d = np.sum(np.abs(cand_vecs[i] - cand_vecs[j]))
            if d > dmax:
                dmax = d

    return dmax


def compute_scr_p(movie_id, watched_dict, movie_vectors, d_max):
    """
    watched_dict : { mid: score } de l'utilisateur (extrait du mmap par l'appelant)
    """
    epsilon = 1e-10
    if d_max == 0:
        return 0.0

    if movie_id not in movie_vectors:
        return 0.0

    vec_y = movie_vectors[movie_id]
    # build watched list (m, s) only for movies with vectors
    watched = [(m, s) for m, s in watched_dict.items() if m in movie_vectors]

    if not watched:
        return 0.0

    distances = [(m, s, manhattan_distance(vec_y, movie_vectors[m])) for m, s in watched]
    d_min = min(d for _, _, d in distances)
    Z = [(m, s) for m, s, d in distances if abs(d - d_min) <= epsilon]

    score_sum = sum(s * (1 - d_min / d_max) for _, s in Z)
    scr_p = score_sum / len(Z)
    return scr_p


def compute_precision_recall(recommendations, seq):
    """
    recommendations : dict uid -> [m1, m2, ...]
    seq : UserSeqBin (sequences mappees en memoire)
    """
    precs, recs = [], []

    for u, R_u in recommendations.items():
        X_u = set(seq.mids(u).tolist())
        if not X_u or not R_u:
            continue

        R_u_set = set(R_u)
        inter = len(R_u_set & X_u)

        precs.append(inter / len(R_u))
        recs.append(inter / len(X_u))

    PREC = np.mean(precs) if precs else 0.0
    REC = np.mean(recs) if recs else 0.0
    F1 = (2 * PREC * REC / (PREC + REC)) if (PREC + REC) > 0 else 0.0

    STD_PREC = np.std(precs) if precs else 0.0
    STD_REC = np.std(recs) if recs else 0.0

    return PREC, REC, F1, STD_PREC, STD_REC


def compute_rmse_mae(seq, predictions):
    """
    seq : UserSeqBin (sequences mappees en memoire)
    predictions : dict uid -> { mid: predicted_score }
    """
    errors_sq, errors_abs = [], []

    for u, pred_scores in predictions.items():
        d = seq.scored(u)
        for m, scr_p in pred_scores.items():
            if m in d:
                scr = d[m]
                errors_sq.append((scr - scr_p) ** 2)
                errors_abs.append(abs(scr - scr_p))

    RMSE = sqrt(np.mean(errors_sq)) if errors_sq else 0.0
    MAE = np.mean(errors_abs) if errors_abs else 0.0

    STD_RMSE = np.std(errors_sq) if errors_sq else 0.0
    STD_MAE = np.std(errors_abs) if errors_abs else 0.0

    return RMSE, MAE, STD_RMSE, STD_MAE


def compute_ndcg(recommendations, seq, predictions):
    """
    recommendations : dict uid -> [m1, m2, ...]
    seq : UserSeqBin (sequences mappees en memoire)
    predictions : dict uid -> { mid: predicted_score }
    """
    ndcgs = []

    for u, R_u in recommendations.items():
        if not R_u:
            continue

        d = seq.scored(u)
        gains = []
        for rank_idx, m in enumerate(R_u, start=1):
            if m in d:
                gains.append(d[m])
            else:
                gains.append(predictions.get(u, {}).get(m, 0.0))

        dcg = sum(
            (2 ** g - 1) / log2(rank_idx + 1)
            for rank_idx, g in enumerate(gains, start=1)
        )

        ideal_gains = sorted(gains, reverse=True)
        idcg = sum(
            (2 ** g - 1) / log2(rank_idx + 1)
            for rank_idx, g in enumerate(ideal_gains, start=1)
        )

        if idcg > 0:
            ndcgs.append(dcg / idcg)

    NDCG = np.mean(ndcgs) if ndcgs else 0.0
    STD_NDCG = np.std(ndcgs) if ndcgs else 0.0
    return NDCG, STD_NDCG


def save_recom_scores(filename, recommendations, predictions):
    with open(filename, "w") as f:
        for u, recos in recommendations.items():
            line = [str(u)]
            for m in recos:
                scr_p = predictions.get(u, {}).get(m, 0.0)
                line.append(f"({m},{scr_p:g})")
            f.write(" ".join(line) + "\n")


# ---------------------------
# Main parallel workflow
# ---------------------------

def main_parallel(K, N, reuse_knn=False):
    USER_VECTORS_FILE = "UserVectors.csv"
    USER_VECTORS_BIN = "UserVectors.bin"
    MOVIE_VECTORS_FILE = "MovieVectors.csv"
    NEIGHBORS_FILE = "neighbors.csv"
    INIT_RECOM_FILE = "initial_recoms.csv"
    REDUCE_SEQ_RATINGS_FILE = "recent_users_seq.txt"
    USER_SEQ_BIN = "recent_users_seq.bin"
    RECOM_IMPORTANCE_FILE = "recom_importance.txt"
    RECOM_FILE = "recom.txt"
    RECOM_PRED_SCORE_FILE = "recom_score_pred.txt"

    METRIC = "manhattan"

    # 0) Construct user vector file (CSV + binaire mmap-able)
    if rank == 0:
        print("Constructing the user vector file ... ", end="")
        t0 = time.perf_counter()
        filenames = [f"FeatureVectors_CB_{index}.dat" for index in range(1, 5)]
        merge_vectors(filenames, USER_VECTORS_FILE)
        merge_vectors_bin(filenames, USER_VECTORS_BIN)
        t1 = time.perf_counter()
        print(f"{t1 - t0:.2f}s")

    # 1) KNN (lit le binaire partage via mmap)
    comm.Barrier()
    if reuse_knn and os.path.exists(NEIGHBORS_FILE):
        if rank == 0:
            print(f"KNN saute (reutilisation de {NEIGHBORS_FILE})")
            print("Making the recommendations ...")
    else:
        if rank == 0:
            print(f"KNN algorithm with (K = {K}) ...", end="")
            t0 = time.perf_counter()

        knn_user_vectors_parallel(USER_VECTORS_BIN, NEIGHBORS_FILE, K, METRIC)

        comm.Barrier()
        if rank == 0:
            t1 = time.perf_counter()
            print(f" : {t1 - t0:.2f}s")
            print("Making the recommendations ...")

    t0 = time.perf_counter()

    # 2) User sequences : rank 0 construit le binaire, tous les rangs
    #    l'ouvrent en mmap (pages partagees, pas de broadcast)
    if rank == 0:
        print(" 1- Loading user sequences ...")
        if (not os.path.exists(USER_SEQ_BIN)
                or os.path.getmtime(REDUCE_SEQ_RATINGS_FILE) > os.path.getmtime(USER_SEQ_BIN)):
            build_user_seq_bin(REDUCE_SEQ_RATINGS_FILE, USER_SEQ_BIN)

    comm.Barrier()
    seq = UserSeqBin(USER_SEQ_BIN)

    # 3) Initial recommendations
    if rank == 0:
        print(" 2- Computing initial recommendations ...")

    initial_recommendations_parallel(
        NEIGHBORS_FILE, seq, INIT_RECOM_FILE
    )

    comm.Barrier()

    if rank == 0:
        initial_recoms = load_recoms(INIT_RECOM_FILE)
    else:
        initial_recoms = None

    initial_recoms = comm.bcast(initial_recoms, root=0)

    # 4) Load movie vectors
    if rank == 0:
        print(" 3- Loading movie vectors ...")
        movie_vectors = load_movie_vectors(MOVIE_VECTORS_FILE)
    else:
        movie_vectors = None

    movie_vectors = comm.bcast(movie_vectors, root=0)

    comm.Barrier()

    # 5) Importance computation
    if rank == 0:
        print(" 4- Computing and sorting the importance ...")

    compute_importance_parallel(
        seq,
        movie_vectors,
        initial_recoms,
        RECOM_IMPORTANCE_FILE,
        RECOM_FILE,
        N,
    )

    comm.Barrier()

    # 6) Predictions
    if rank == 0:
        recommendations = load_recoms(RECOM_FILE)
        user_ids = sorted(recommendations.keys())
    else:
        recommendations = None
        user_ids = None

    recommendations = comm.bcast(recommendations, root=0)
    user_ids = comm.bcast(user_ids, root=0)

    if rank == 0:
        t1 = time.perf_counter()
        print(f"Recommendation time : {t1 - t0:.2f}s\n")
        print("Computing accuracy metrics ...")
        t0 = time.perf_counter()

    # d_max
    if rank == 0:
        print(" 1- Computing dmax", end="")
        dmax = compute_dmax(movie_vectors)
        print(f" = {dmax:g}")
        print(" 2- Computing the predicted scores ...")
    else:
        dmax = None

    dmax = comm.bcast(dmax, root=0)

    # user partition for predictions
    M = len(user_ids)
    uid_inds = chunk_indices(M, size, rank)

    local_predictions = {}
    local_recommendations_subset = {}

    for pos in uid_inds:
        u = user_ids[pos]
        R_u = recommendations.get(u, [])

        watched_dict = seq.scored(u)
        if not watched_dict:
            continue

        preds = {}

        for m in R_u:
            if m in movie_vectors:
                preds[m] = compute_scr_p(
                    m, watched_dict, movie_vectors, dmax
                )
            else:
                preds[m] = 0.0

        local_predictions[u] = preds
        local_recommendations_subset[u] = R_u

    all_preds = comm.gather(local_predictions, root=0)
    all_recs = comm.gather(local_recommendations_subset, root=0)

    if rank == 0:
        predictions = {}
        recoms_final = {}

        for d in all_preds:
            predictions.update(d)

        for d in all_recs:
            recoms_final.update(d)

        print(" 3- Computing PREC, REC and F1 score ...")
        PREC, REC, F1, STD_PREC, STD_REC = compute_precision_recall(
            recoms_final, seq
        )

        print(" 4- Computing RMSE and MAE ...")
        RMSE, MAE, STD_RMSE, STD_MAE = compute_rmse_mae(
            seq, predictions
        )

        print(" 5- Computing NDCG ...")
        NDCG, STD_NDCG = compute_ndcg(
            recoms_final, seq, predictions
        )

        print("\n=== Metric values ===")
        print(f" PREC = {PREC:.3f} (+/-) {STD_PREC:.3f}")
        print(f" REC = {REC:.3f} (+/-) {STD_REC:.3f}")
        print(f" F1 = {F1:.3f}")
        print(f" RMSE = {RMSE:.3f} (+/-) {STD_RMSE:.3f}")
        print(f" MAE = {MAE:.3f} (+/-) {STD_MAE:.3f}")
        print(f" NDCG = {NDCG:.3f} (+/-) {STD_NDCG:.3f}")

        save_recom_scores(
            RECOM_PRED_SCORE_FILE, recoms_final, predictions
        )

        t1 = time.perf_counter()
        print(f"\nMetric computation time : {t1 - t0:.2f}s\n")
        print("############################################################################\n")

    comm.Barrier()


# ---------------------------
# main
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parallel Movie recommendation with MPI"
    )
    parser.add_argument(
        "--K", type=int, required=True,
        help="Number K of neighbors for the KNN algorithm"
    )
    parser.add_argument(
        "--N", type=int, required=True,
        help="Number N of recommended movies for the Top@N"
    )
    parser.add_argument(
        "--reuse-knn", action="store_true",
        help="Saute le KNN si neighbors.csv existe deja (utile pour tester "
             "plusieurs N sur le meme Tmax : le KNN ne depend que des vecteurs)"
    )

    args = parser.parse_args()
    main_parallel(args.K, args.N, args.reuse_knn)
