/*
 * reco_c.c -- Etape de recommandation portee en C (remplace le script Python).
 * ---------------------------------------------------------------------------
 * Reproduit exactement la chaine du script d'origine
 * (movie_recommandation_para.py) :
 *   1. k-NN exact sur les vecteurs utilisateurs (distance de Manhattan, L1),
 *      K plus proches voisins, l'utilisateur lui-meme en tete ;
 *   2. recommandations initiales : union des films des voisins ;
 *   3. importance de chaque film candidat (distance de Manhattan entre
 *      vecteurs de films, ponderee par les notes de l'utilisateur, log) ;
 *   4. score predit de chaque film recommande (dmax, plus proches films) ;
 *   5. metriques : precision/rappel/F1, RMSE, MAE, NDCG.
 *
 * Parallelisation : rangs MPI = blocs d'utilisateurs ; threads OpenMP pour
 * le balayage du k-NN. Les vecteurs utilisateurs sont lus en mmap (une seule
 * copie en cache). Aucune donnee n'est dupliquee par rang.
 *
 * Compilation : voir Makefile (cible reco_c).
 * Usage : mpirun -n P ./reco_c K N [UserVectors.bin] [MovieVectors.csv]
 *                                   [recent_users_seq.txt]
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mpi.h>
#include <omp.h>

static int rank_g, size_g;

/* ------------------------------------------------------------------ */
/*  Vecteurs utilisateurs (binaire)                                    */
/* ------------------------------------------------------------------ */
typedef struct {
    int32_t  n, dim;
    int32_t *ids;
    float   *X;
    void    *map;
    size_t   bytes;
} UserVecs;

static int load_user_vecs(const char *path, UserVecs *uv)
{
    int fd;
    struct stat st;
    int32_t *raw;

    fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "reco_c: impossible d'ouvrir %s\n", path); return -1; }
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    uv->bytes = (size_t)st.st_size;
    uv->map = mmap(NULL, uv->bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (uv->map == MAP_FAILED) { fprintf(stderr, "reco_c: mmap impossible\n"); return -1; }

    raw = (int32_t *)uv->map;
    uv->n   = raw[0];
    uv->dim = raw[1];
    uv->ids = raw + 2;
    uv->X   = (float *)(uv->ids + uv->n);
    return 0;
}

/* ------------------------------------------------------------------ */
/*  Vecteurs de films (texte)                                          */
/* ------------------------------------------------------------------ */
typedef struct {
    int32_t  n, dim;
    int32_t *ids;
    float   *X;
    int32_t *idmap;     /* id -> index (-1 si absent) */
    int32_t  maxid;
} MovieVecs;

static int load_movie_vecs(const char *path, MovieVecs *mv)
{
    FILE *f;
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    int32_t capn = 1024, i, k, maxid = 0;
    int first_dim = 0;

    memset(mv, 0, sizeof(*mv));
    f = fopen(path, "rt");
    if (f == NULL) { fprintf(stderr, "reco_c: impossible d'ouvrir %s\n", path); return -1; }

    mv->ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)capn);
    while ((len = getline(&line, &cap, f)) > 0) {
        char *p = line, *end;
        int32_t id;
        int32_t d = 0;
        if (line[0] == '\n' || line[0] == '\0') continue;
        id = (int32_t)strtol(p, &end, 10);
        p = end;
        if (mv->n == capn) {
            capn *= 2;
            mv->ids = (int32_t *)realloc(mv->ids, sizeof(int32_t) * (size_t)capn);
        }
        mv->ids[mv->n++] = id;
        if (id > maxid) maxid = id;
        while (*p) {
            if (*p == ',') { d++; }
            p++;
        }
        if (first_dim == 0) first_dim = d;
        if (d != first_dim) { fprintf(stderr, "reco_c: dimensions heterogenes\n"); fclose(f); return -1; }
    }
    fclose(f);
    mv->dim = first_dim;
    if (mv->dim <= 0) { fprintf(stderr, "reco_c: aucune valeur de vecteur de film\n"); return -1; }

    mv->X = (float *)malloc(sizeof(float) * (size_t)mv->n * (size_t)mv->dim);
    f = fopen(path, "rt");
    if (f == NULL) { return -1; }
    for (i = 0; i < mv->n; i++) {
        char *p = line;
        (void)p;
        if (getline(&line, &cap, f) <= 0) break;
        p = line;
        strtol(p, &p, 10);              /* identifiant */
        for (k = 0; k < mv->dim; k++) {
            if (*p == ',') p++;
            mv->X[(size_t)i * mv->dim + k] = (float)strtod(p, &p);
        }
    }
    fclose(f);
    free(line);

    mv->maxid = maxid;
    mv->idmap = (int32_t *)malloc(sizeof(int32_t) * (size_t)(maxid + 1));
    for (i = 0; i <= maxid; i++) mv->idmap[i] = -1;
    for (i = 0; i < mv->n; i++) {
        if (mv->ids[i] >= 0 && mv->ids[i] <= maxid) mv->idmap[mv->ids[i]] = i;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/*  Sequences utilisateurs (texte)                                     */
/* ------------------------------------------------------------------ */
#define MAXSEQ 128            /* Tmax <= 100 dans le protocole */

typedef struct {
    int32_t  n;
    int32_t *nb;              /* nombre de films par utilisateur */
    int32_t *mids;            /* n * MAXSEQ */
    float   *scores;          /* n * MAXSEQ */
} Seqs;

static int load_seqs(const char *path, Seqs *sq)
{
    FILE *f;
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    int32_t capn = 1024;

    memset(sq, 0, sizeof(*sq));
    f = fopen(path, "rt");
    if (f == NULL) { fprintf(stderr, "reco_c: impossible d'ouvrir %s\n", path); return -1; }
    sq->nb = (int32_t *)malloc(sizeof(int32_t) * (size_t)capn);
    while ((len = getline(&line, &cap, f)) > 0) {
        if (line[0] == '\n' || line[0] == '\0') continue;
        if (sq->n == capn) {
            capn *= 2;
            sq->nb = (int32_t *)realloc(sq->nb, sizeof(int32_t) * (size_t)capn);
        }
        sq->nb[sq->n] = -1;          /* rempli apres */
        sq->n++;
    }
    fclose(f);

    sq->mids   = (int32_t *)malloc(sizeof(int32_t) * (size_t)sq->n * MAXSEQ);
    sq->scores = (float *)malloc(sizeof(float) * (size_t)sq->n * MAXSEQ);
    f = fopen(path, "rt");
    if (f == NULL) { return -1; }
    {
        int32_t u = 0;
        while (getline(&line, &cap, f) > 0) {
            char *p = line;
            int32_t nb = 0;
            if (line[0] == '\n' || line[0] == '\0') continue;
            strtol(p, &p, 10);       /* identifiant utilisateur */
            while (*p && nb < MAXSEQ) {
                while (*p == ' ' || *p == '\t') p++;
                if (*p != '(') break;
                p++;
                sq->mids[(size_t)u * MAXSEQ + nb] = (int32_t)strtol(p, &p, 10);
                if (*p == ',') p++;
                sq->scores[(size_t)u * MAXSEQ + nb] = (float)strtod(p, &p);
                if (*p == ')') p++;
                nb++;
            }
            sq->nb[u] = nb;
            u++;
        }
    }
    fclose(f);
    free(line);
    return 0;
}

/* ------------------------------------------------------------------ */
/*  k-NN exact L1 sur les vecteurs utilisateurs                        */
/* ------------------------------------------------------------------ */
#define QBLOCK 16

typedef struct {
    float   d;
    int32_t idx;
} Neigh;

static void insert_neigh(Neigh *h, int K, float d, int32_t idx)
{
    /* h maintenu trie par distance decroissante : h[K-1] = plus grand */
    int i;
    if (d > h[K - 1].d) return;
    i = K - 1;
    while (i > 0 && (h[i - 1].d > d)) {
        h[i] = h[i - 1];
        i--;
    }
    h[i].d = d;
    h[i].idx = idx;
}

static int cmp_neigh(const void *a, const void *b)
{
    const Neigh *x = (const Neigh *)a, *y = (const Neigh *)b;
    if (x->d < y->d) return -1;
    if (x->d > y->d) return 1;
    if (x->idx < y->idx) return -1;
    if (x->idx > y->idx) return 1;
    return 0;
}

static void knn_users(const UserVecs *uv, int32_t u0, int32_t u1, int K,
                      Neigh *out, int nthreads)
{
    int32_t n = uv->n, D = uv->dim;
    const float *X = uv->X;
    int32_t nb_q = u1 - u0;
    int32_t q;

    omp_set_num_threads(nthreads);
#pragma omp parallel for schedule(dynamic, 1) private(q)
    for (q = 0; q < nb_q; q += QBLOCK) {
        int32_t b0 = q;
        int32_t b1 = (q + QBLOCK < nb_q) ? q + QBLOCK : nb_q;
        int32_t nb = b1 - b0;
        Neigh *h = (Neigh *)malloc(sizeof(Neigh) * (size_t)nb * (size_t)K);
        const float *xq[QBLOCK];
        int32_t j, t;
        int i;

        for (t = 0; t < nb; t++) {
            xq[t] = X + (size_t)(u0 + b0 + t) * D;
            for (i = 0; i < K; i++) { h[t * K + i].d = FLT_MAX; h[t * K + i].idx = -1; }
        }
        for (j = 0; j < n; j++) {
            const float *xj = X + (size_t)j * D;
            for (t = 0; t < nb; t++) {
                const float *a = xq[t];
                float dist = 0.0f;
                int32_t k;
                for (k = 0; k < D; k++) dist += fabsf(a[k] - xj[k]);
                if (dist <= h[t * K + K - 1].d) insert_neigh(&h[t * K], K, dist, j);
            }
        }
        for (t = 0; t < nb; t++) {
            qsort(&h[t * K], (size_t)K, sizeof(Neigh), cmp_neigh);
            memcpy(&out[(size_t)(b0 + t) * K], &h[t * K], sizeof(Neigh) * (size_t)K);
        }
        free(h);
    }
}

/* ------------------------------------------------------------------ */
/*  Recommandations + metriques                                        */
/* ------------------------------------------------------------------ */
typedef struct {
    double sum_prec, sum_rec, sum_sq, sum_abs, sum_ndcg;
    double np, nr, ne, nn_;
} Stats;

static double manhattan(const float *a, const float *b, int d)
{
    double s = 0.0;
    int i;
    for (i = 0; i < d; i++) s += fabs((double)a[i] - (double)b[i]);
    return s;
}

static double compute_dmax(const MovieVecs *mv)
{
    int32_t *cand = (int32_t *)malloc(sizeof(int32_t) * (size_t)(2 * mv->dim));
    int nc = 0, d, i, j;
    double dmax = 0.0;
    for (d = 0; d < mv->dim; d++) {
        int32_t imin = 0, imax = 0;
        for (i = 1; i < mv->n; i++) {
            if (mv->X[(size_t)i * mv->dim + d] < mv->X[(size_t)imin * mv->dim + d]) imin = i;
            if (mv->X[(size_t)i * mv->dim + d] > mv->X[(size_t)imax * mv->dim + d]) imax = i;
        }
        cand[nc++] = imin;
        cand[nc++] = imax;
    }
    for (i = 0; i < nc; i++)
        for (j = i + 1; j < nc; j++) {
            double dd = manhattan(&mv->X[(size_t)cand[i] * mv->dim],
                                  &mv->X[(size_t)cand[j] * mv->dim], mv->dim);
            if (dd > dmax) dmax = dd;
        }
    free(cand);
    return dmax;
}

static double scr_p(int32_t mid, const Seqs *sq, int32_t u,
                    const MovieVecs *mv, double dmax)
{
    const int32_t *mids = &sq->mids[(size_t)u * MAXSEQ];
    const float *scores = &sq->scores[(size_t)u * MAXSEQ];
    int32_t nb = sq->nb[u], k;
    int32_t iy = (mid >= 0 && mid <= mv->maxid) ? mv->idmap[mid] : -1;
    double dmin = DBL_MAX, sum = 0.0;
    int nz = 0;
    if (iy < 0 || dmax == 0.0) return 0.0;
    for (k = 0; k < nb; k++) {
        int32_t im = (mids[k] >= 0 && mids[k] <= mv->maxid) ? mv->idmap[mids[k]] : -1;
        if (im < 0) continue;
        double d = manhattan(&mv->X[(size_t)iy * mv->dim], &mv->X[(size_t)im * mv->dim], mv->dim);
        if (d < dmin) dmin = d;
    }
    if (dmin == DBL_MAX) return 0.0;
    for (k = 0; k < nb; k++) {
        int32_t im = (mids[k] >= 0 && mids[k] <= mv->maxid) ? mv->idmap[mids[k]] : -1;
        double d;
        if (im < 0) continue;
        d = manhattan(&mv->X[(size_t)iy * mv->dim], &mv->X[(size_t)im * mv->dim], mv->dim);
        if (fabs(d - dmin) <= 1e-10) { sum += scores[k] * (1.0 - dmin / dmax); nz++; }
    }
    return nz > 0 ? sum / nz : 0.0;
}

typedef struct { int32_t mid; double imp; } Cand;

static int cmp_cand(const void *a, const void *b)
{
    const Cand *x = (const Cand *)a, *y = (const Cand *)b;
    if (x->imp > y->imp) return -1;
    if (x->imp < y->imp) return 1;
    if (x->mid < y->mid) return -1;
    if (x->mid > y->mid) return 1;
    return 0;
}

#define N_MAX_REC 16

static void process_users(const UserVecs *uv, const MovieVecs *mv, const Seqs *sq,
                          const Neigh *nn, int32_t u0, int32_t u1, int K, int N,
                          double dmax, FILE *f_recom, FILE *f_pred, FILE *f_imp, Stats *st)
{
    int32_t u;

    memset(st, 0, sizeof(*st));
    for (u = 0; u < u1 - u0; u++) {
        int32_t sidx = u0 + u;
        int32_t uid = sidx + 1;
        int32_t nb = sq->nb[sidx];
        const int32_t *mids = &sq->mids[(size_t)sidx * MAXSEQ];
        const float *scores = &sq->scores[(size_t)sidx * MAXSEQ];
        int32_t *cand_mid = NULL;
        int32_t n_cand = 0, cap_cand = 0;
        int32_t t, v;
        Cand *list = NULL;
        int32_t nl = 0;
        int32_t rec[N_MAX_REC]; double pred[N_MAX_REC];
        int32_t nrec = 0, r;

        /* --- union des films des voisins (le premier voisin est l'utilisateur) --- */
        for (v = 1; v < K; v++) {
            int32_t vid = uv->ids[nn[(size_t)u * K + v].idx];
            int32_t vi = vid - 1, k;
            if (vi < 0 || vi >= sq->n) continue;
            for (k = 0; k < sq->nb[vi]; k++) {
                int32_t m = sq->mids[(size_t)vi * MAXSEQ + k];
                int found = 0, a;
                for (a = 0; a < n_cand; a++) if (cand_mid[a] == m) { found = 1; break; }
                if (!found) {
                    if (n_cand == cap_cand) {
                        cap_cand = cap_cand ? cap_cand * 2 : 256;
                        cand_mid = (int32_t *)realloc(cand_mid, sizeof(int32_t) * (size_t)cap_cand);
                    }
                    cand_mid[n_cand++] = m;
                }
            }
        }
        if (n_cand == 0) { free(cand_mid); continue; }

        list = (Cand *)malloc(sizeof(Cand) * (size_t)n_cand);
        for (t = 0; t < n_cand; t++) {
            int32_t y = cand_mid[t];
            int32_t iy = (y >= 0 && y <= mv->maxid) ? mv->idmap[y] : -1;
            double sum = 0.0, w;
            int32_t count = 0, k;
            if (iy < 0) continue;
            /* somme sur les films notes par l'utilisateur */
            for (k = 0; k < nb; k++) {
                int32_t im = (mids[k] >= 0 && mids[k] <= mv->maxid) ? mv->idmap[mids[k]] : -1;
                double d;
                if (im < 0) continue;
                d = manhattan(&mv->X[(size_t)iy * mv->dim], &mv->X[(size_t)im * mv->dim], mv->dim);
                sum += (double)scores[k] / (d + 1e-150);
            }
            /* Vuy = 1 : la liste initiale est un ensemble dedoublonne */
            (void)count;
            w = sum;
            if (w > 0.0) { list[nl].mid = y; list[nl].imp = log(w); nl++; }
        }
        if (nl > 0) {
            qsort(list, (size_t)nl, sizeof(Cand), cmp_cand);
            nrec = (nl < N) ? nl : N;
            for (r = 0; r < nrec; r++) {
                rec[r] = list[r].mid;
                pred[r] = scr_p(rec[r], sq, sidx, mv, dmax);
            }
            if (f_recom) {
                int rr;
                fprintf(f_recom, "%d", (int)uid);
                for (rr = 0; rr < nrec; rr++) fprintf(f_recom, ",%d", (int)rec[rr]);
                fputc('\n', f_recom);
            }
            if (f_imp) {
                int rr;
                fprintf(f_imp, "%d", (int)uid);
                for (rr = 0; rr < nl; rr++) fprintf(f_imp, " (%d,%g)", (int)list[rr].mid, list[rr].imp);
                fputc('\n', f_imp);
            }
            if (f_pred) {
                fprintf(f_pred, "%d", (int)uid);
                for (r = 0; r < nrec; r++) fprintf(f_pred, " (%d,%g)", (int)rec[r], pred[r]);
                fputc('\n', f_pred);
            }
            /* --- metriques --- */
            {
                int inter = 0, r2, k2;
                for (r2 = 0; r2 < nrec; r2++)
                    for (k2 = 0; k2 < nb; k2++)
                        if (mids[k2] == rec[r2]) { inter++; break; }
                if (nb > 0 && nrec > 0) {
                    st->sum_prec += (double)inter / (double)nrec;
                    st->sum_rec  += (double)inter / (double)nb;
                    st->np += 1.0;
                }
                for (r2 = 0; r2 < nrec; r2++)
                    for (k2 = 0; k2 < nb; k2++)
                        if (mids[k2] == rec[r2]) {
                            double e = (double)scores[k2] - pred[r2];
                            st->sum_sq += e * e; st->sum_abs += fabs(e); st->ne += 1.0;
                            break;
                        }
                {
                    double gains[N_MAX_REC], tmp[N_MAX_REC];
                    double dcg = 0.0, idcg = 0.0;
                    int g, i0, i1;
                    for (g = 0; g < nrec; g++) {
                        double sc = 0.0; int found = 0, k3;
                        for (k3 = 0; k3 < nb; k3++)
                            if (mids[k3] == rec[g]) { sc = (double)scores[k3]; found = 1; break; }
                        gains[g] = found ? sc : pred[g];
                        tmp[g] = gains[g];
                    }
                    for (i0 = 0; i0 < nrec; i0++)
                        for (i1 = i0 + 1; i1 < nrec; i1++)
                            if (tmp[i1] > tmp[i0]) { double z = tmp[i0]; tmp[i0] = tmp[i1]; tmp[i1] = z; }
                    for (g = 0; g < nrec; g++) {
                        dcg  += (pow(2.0, gains[g]) - 1.0) / log2((double)g + 2.0);
                        idcg += (pow(2.0, tmp[g]) - 1.0) / log2((double)g + 2.0);
                    }
                    if (idcg > 0.0) { st->sum_ndcg += dcg / idcg; st->nn_ += 1.0; }
                }
            }
        }
        free(list);
        free(cand_mid);
    }
}

/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    int K = 20, N = 10;
    const char *f_uv = "UserVectors.bin";
    const char *f_mv = "MovieVectors.csv";
    const char *f_sq = "recent_users_seq.txt";
    char fname[1024];
    UserVecs uv;
    MovieVecs mv;
    Seqs sq;
    int32_t u0, u1;
    Neigh *nn;
    FILE *f_recom = NULL, *f_pred = NULL, *f_imp = NULL;
    Stats st, tot;
    int nthreads = 1;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_g);
    MPI_Comm_size(MPI_COMM_WORLD, &size_g);
    if (argc > 1) K = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) f_uv = argv[3];
    if (argc > 4) f_mv = argv[4];
    if (argc > 5) f_sq = argv[5];
    {
        const char *th = getenv("OMP_NUM_THREADS");
        nthreads = th ? atoi(th) : 1;
        if (nthreads < 1) nthreads = 1;
    }
    if (N > N_MAX_REC) N = N_MAX_REC;

    if (load_user_vecs(f_uv, &uv) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    if (load_movie_vecs(f_mv, &mv) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    if (load_seqs(f_sq, &sq) != 0) MPI_Abort(MPI_COMM_WORLD, 1);

    {
        int32_t n = uv.n;
        int32_t base = n / size_g, rem = n % size_g;
        u0 = rank_g * base + (rank_g < rem ? rank_g : rem);
        u1 = u0 + base + (rank_g < rem ? 1 : 0);
    }
    nn = (Neigh *)malloc(sizeof(Neigh) * (size_t)(u1 - u0) * (size_t)K);
    {
        double t0 = MPI_Wtime();
        knn_users(&uv, u0, u1, K, nn, nthreads);
        if (rank_g == 0) printf("temps k-NN : %.2f s\n", MPI_Wtime() - t0);
    }

    snprintf(fname, sizeof(fname), "recom_c.txt.rank%d", rank_g);
    f_recom = fopen(fname, "wt");
    snprintf(fname, sizeof(fname), "recom_c_pred.txt.rank%d", rank_g);
    f_pred = fopen(fname, "wt");
    if (getenv("RECO_IMP")) {
        snprintf(fname, sizeof(fname), "recom_c_imp.txt.rank%d", rank_g);
        f_imp = fopen(fname, "wt");
    }

    {
        double dmax = compute_dmax(&mv);
        double t0 = MPI_Wtime();
        process_users(&uv, &mv, &sq, nn, u0, u1, K, N, dmax, f_recom, f_pred, f_imp, &st);
        if (rank_g == 0) printf("temps recommandation : %.2f s\n", MPI_Wtime() - t0);
    }
    if (f_recom) fclose(f_recom);
    if (f_pred) fclose(f_pred);
    if (f_imp) fclose(f_imp);

    /* reduction des statistiques */
    {
        double loc[8], glob[8];
        loc[0] = st.sum_prec; loc[1] = st.sum_rec; loc[2] = st.sum_sq;
        loc[3] = st.sum_abs;  loc[4] = st.sum_ndcg;
        loc[5] = st.np;       loc[6] = st.ne;     loc[7] = st.nn_;
        MPI_Reduce(loc, glob, 8, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank_g == 0) {
            double P = glob[5] > 0 ? glob[0] / glob[5] : 0.0;
            double R = glob[5] > 0 ? glob[1] / glob[5] : 0.0;
            double F1 = (P + R > 0) ? 2 * P * R / (P + R) : 0.0;
            double RMSE = glob[6] > 0 ? sqrt(glob[2] / glob[6]) : 0.0;
            double MAE  = glob[6] > 0 ? glob[3] / glob[6] : 0.0;
            double NDCG = glob[7] > 0 ? glob[4] / glob[7] : 0.0;
            printf("=== Metric values (C) ===\n");
            printf(" PREC = %.3f\n REC = %.3f\n F1 = %.3f\n", P, R, F1);
            printf(" RMSE = %.3f\n MAE = %.3f\n NDCG = %.3f\n", RMSE, MAE, NDCG);
            fflush(stdout);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank_g == 0) {
        int r;
        FILE *out = fopen("recom_c.txt", "wt");
        if (out) {
            for (r = 0; r < size_g; r++) {
                FILE *in;
                snprintf(fname, sizeof(fname), "recom_c.txt.rank%d", r);
                in = fopen(fname, "rt");
                if (in) {
                    char buf[4096]; size_t k;
                    while ((k = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, k, out);
                    fclose(in);
                    remove(fname);
                }
            }
            fclose(out);
        }
        out = fopen("recom_c_pred.txt", "wt");
        if (out) {
            for (r = 0; r < size_g; r++) {
                FILE *in;
                snprintf(fname, sizeof(fname), "recom_c_pred.txt.rank%d", r);
                in = fopen(fname, "rt");
                if (in) {
                    char buf[4096]; size_t k;
                    while ((k = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, k, out);
                    fclose(in);
                    remove(fname);
                }
            }
            fclose(out);
        }
    }
    (void)tot;
    MPI_Finalize();
    return 0;
}
