#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <sys/types.h>
#include <sys/stat.h>

#include <mpi.h>
#include <omp.h>

#include "cf.h"
#include "hmm_core.h"
#include "symbols.h"
#include "shm_store.h"
#include "mem_probe.h"
#include "merge.h"

#define CF_MAGIC    0x43463231u     /* "CF21" */
#define CF_SHM_NAME "/dsh_cf_arena"

/* ================================================================== */
/*  Discretisation des profils utilisateurs (identique a l'article)   */
/* ================================================================== */

/* SymbolOf_Age : 7 symboles */
static int cf_symbol_age(int age_code)
{
    switch (age_code) {
        case 1:  return 1;
        case 18: return 2;
        case 25: return 3;
        case 35: return 4;
        case 45: return 5;
        case 50: return 6;
        case 56: return 7;
        default: return 1;
    }
}

/* SymbolOf_Occupation : clusters de frequence, 7 symboles */
static int cf_symbol_occupation(int freq)
{
    if (freq <= 50)  return 1;
    if (freq <= 100) return 2;
    if (freq <= 200) return 3;
    if (freq <= 300) return 4;
    if (freq <= 400) return 5;
    if (freq <= 600) return 6;
    return 7;
}

/* SymbolOf_ZipCode : groupes par premier caractere, 4 symboles */
static int cf_symbol_zipcode(const char *zip, const char *first_chars,
                             const int *freq_by_char, int nb_groups, int group_of[])
{
    int g, freq;
    char c = zip[0];

    g = -1;
    if (group_of != NULL) {
        g = group_of[(unsigned char)c];
    } else {
        int i;
        for (i = 0; i < nb_groups; i++) {
            if (first_chars[i] == c) { g = i; break; }
        }
    }
    if (g < 0 || g >= nb_groups) {
        return 1;
    }
    /* freq_by_char est indexee par le PREMIER CARACTERE du groupe */
    freq = freq_by_char[(unsigned char)first_chars[g]];
    if (freq <= 400) return 1;
    if (freq <= 500) return 2;
    if (freq <= 700) return 3;
    return 4;
}

/* Symbole d'une caracteristique pour un utilisateur donne (1-based). */
static int cf_symbol(int feature, const CfUser *u,
                     const int *freq_occ, const char *zip_chars,
                     const int *zip_freqs, int nb_zip, int *zip_group_of)
{
    switch (feature) {
        case 0: return cf_symbol_age(u->AgeCode);
        case 1: return (u->Gender == 'M') ? 1 : 2;
        case 2: return cf_symbol_occupation(freq_occ[u->Occupation]);
        case 3: return cf_symbol_zipcode(u->ZipCode, zip_chars, zip_freqs,
                                         nb_zip, zip_group_of);
        default: return 1;
    }
}

/* ================================================================== */
/*  Chargement des utilisateurs                                       */
/* ================================================================== */

typedef struct CfUsers {
    CfUser *Users;
    int32_t NbUsers;
    int32_t *IdToIndex;   /* index par identifiant (1..MaxId) */
    int32_t  MaxId;
    int     *FreqOccupation;
    char     ZipChars[256];
    int      ZipFreqs[256];
    int      NbZipGroups;
    int      FreqOcc[32];
} CfUsers;

static int cf_users_load(const char *path, CfUsers *cu, int verbose)
{
    FILE *f;
    char line[512];
    int32_t cap = 1024, i, max_id = 0;
    int occ_max = 0;

    memset(cu, 0, sizeof(*cu));
    cu->Users = (CfUser *)mem_alloc(sizeof(CfUser) * (size_t)cap, "CfUsers");
    cu->NbUsers = 0;

    f = fopen(path, "rt");
    if (f == NULL) {
        fprintf(stderr, "cf: impossible d'ouvrir %s\n", path);
        return -1;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        char *p = line;
        int32_t id;
        char gender;
        int32_t age, occ;
        char zip[16] = {0};
        int n;

        if (line[0] == '\n' || line[0] == '\0') continue;
        id = (int32_t)strtol(p, &p, 10);
        if (*p != '|') continue;
        p++;
        gender = *p;
        while (*p != '\0' && *p != '|') p++;
        if (*p == '|') p++;
        age = (int32_t)strtol(p, &p, 10);
        if (*p == '|') p++;
        occ = (int32_t)strtol(p, &p, 10);
        if (*p == '|') p++;
        n = 0;
        while (*p != '\0' && *p != '\n' && *p != '\r' && n < 15) zip[n++] = *p++;
        zip[n] = '\0';

        if (cu->NbUsers == cap) {
            CfUser *g = (CfUser *)mem_alloc(sizeof(CfUser) * (size_t)(cap * 2), "CfUsers");
            memcpy(g, cu->Users, sizeof(CfUser) * (size_t)cap);
            mem_free(cu->Users, sizeof(CfUser) * (size_t)cap);
            cu->Users = g; cap *= 2;
        }
        cu->Users[cu->NbUsers].AgeCode    = age;
        cu->Users[cu->NbUsers].Occupation = occ;
        cu->Users[cu->NbUsers].Gender     = gender;
        snprintf(cu->Users[cu->NbUsers].ZipCode, sizeof(cu->Users[cu->NbUsers].ZipCode),
                 "%s", zip);
        cu->NbUsers++;
        if (id > max_id) max_id = id;
        if (occ > occ_max) occ_max = occ;
    }
    fclose(f);

    /* index identifiant -> position */
    cu->MaxId = max_id + 1;
    cu->IdToIndex = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)(max_id + 1), "CfIdMap");
    for (i = 0; i <= max_id; i++) cu->IdToIndex[i] = -1;
    /* le fichier est trie par identifiant : on relit dans l'ordre */
    {
        FILE *g = fopen(path, "rt");
        int32_t idx = 0;
        if (g != NULL) {
            while (fgets(line, sizeof(line), g) != NULL) {
                int32_t id;
                if (line[0] == '\n' || line[0] == '\0') continue;
                id = (int32_t)strtol(line, NULL, 10);
                if (id >= 0 && id <= max_id && idx < cu->NbUsers) {
                    cu->IdToIndex[id] = idx;
                }
                idx++;
            }
            fclose(g);
        }
    }

    /* frequences des professions et des groupes de codes postaux */
    cu->FreqOccupation = (int *)mem_calloc((size_t)(occ_max + 2), sizeof(int), "CfFreqOcc");
    for (i = 0; i < cu->NbUsers; i++) {
        int o = cu->Users[i].Occupation;
        if (o >= 0 && o <= occ_max) cu->FreqOccupation[o]++;
    }
    for (i = 0; i < cu->NbUsers; i++) {
        unsigned char c = (unsigned char)cu->Users[i].ZipCode[0];
        if (cu->ZipFreqs[c] == 0) {
            cu->ZipChars[cu->NbZipGroups] = (char)c;
            cu->NbZipGroups++;
        }
        cu->ZipFreqs[c]++;
    }
    if (verbose) {
        printf("  [CF] %d utilisateurs, %d groupes de codes postaux\n",
               cu->NbUsers, cu->NbZipGroups);
    }
    return 0;
}

/* ================================================================== */
/*  Construction des sequences de films                               */
/* ================================================================== */

typedef struct CfBuild {
    CfMovieHead *Heads;
    int32_t      NbMovies;
    int32_t      CapMovies;
    CfObs       *Obs;
    int64_t      NbObs;
    int64_t      CapObs;
} CfBuild;

static void cf_build_push_obs(CfBuild *b, int32_t uidx, float score)
{
    if (b->NbObs == b->CapObs) {
        int64_t nc = (b->CapObs == 0) ? (1 << 16) : b->CapObs * 2;
        CfObs *g = (CfObs *)mem_alloc(sizeof(CfObs) * (size_t)nc, "CfObs");
        if (b->Obs != NULL) {
            memcpy(g, b->Obs, sizeof(CfObs) * (size_t)b->NbObs);
            mem_free(b->Obs, sizeof(CfObs) * (size_t)b->CapObs);
        }
        b->Obs = g; b->CapObs = nc;
    }
    b->Obs[b->NbObs].UserIndex = uidx;
    b->Obs[b->NbObs].Score     = score;
    b->NbObs++;
}

static void cf_build_new_movie(CfBuild *b, int32_t movie_id)
{
    if (b->NbMovies == b->CapMovies) {
        int32_t nc = (b->CapMovies == 0) ? 4096 : b->CapMovies * 2;
        CfMovieHead *g = (CfMovieHead *)mem_alloc(sizeof(CfMovieHead) * (size_t)nc, "CfHeads");
        if (b->Heads != NULL) {
            memcpy(g, b->Heads, sizeof(CfMovieHead) * (size_t)b->NbMovies);
            mem_free(b->Heads, sizeof(CfMovieHead) * (size_t)b->CapMovies);
        }
        b->Heads = g; b->CapMovies = nc;
    }
    b->Heads[b->NbMovies].Movie_Id = movie_id;
    b->Heads[b->NbMovies].Start    = b->NbObs;
    b->Heads[b->NbMovies].Nb       = 0;
    b->NbMovies++;
}

/*
 * Lecture de ratings_movies.csv (MovieID;UserID;Rating;Timestamp), trie par
 * film puis par horodatage : on ne conserve, pour chaque film, que les
 * `max_watching` DERNIERS utilisateurs (regle de l'article).
 */
static int cf_read_ratings(const char *path, CfUsers *cu, CfBuild *b,
                           int max_watching, int verbose)
{
    FILE *f;
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    int32_t cur_movie = -1;
    int32_t *buf_user = NULL;
    float *buf_score = NULL;
    int32_t buf_n = 0, buf_cap = 0;

    memset(b, 0, sizeof(*b));
    f = fopen(path, "rt");
    if (f == NULL) {
        fprintf(stderr, "cf: impossible d'ouvrir %s\n", path);
        return -1;
    }
    buf_cap = (max_watching > 0) ? max_watching * 4 : 1024;
    buf_user  = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)buf_cap, "CfBufU");
    buf_score = (float *)  mem_alloc(sizeof(float)   * (size_t)buf_cap, "CfBufS");

    /* saut de l'en-tete */
    n = getline(&line, &cap, f);
    if (n <= 0) { fclose(f); return -1; }

    while ((n = getline(&line, &cap, f)) > 0) {
        char *p = line;
        int32_t mid, uid;
        float score;
        int32_t uidx, i, keep, first;

        mid = (int32_t)strtol(p, &p, 10);
        while (*p != '\0' && *p != ';') p++;
        if (*p == ';') p++;
        uid = (int32_t)strtol(p, &p, 10);
        while (*p != '\0' && *p != ';') p++;
        if (*p == ';') p++;
        score = (float)strtod(p, &p);

        if (mid != cur_movie) {
            /* on vide le film precedent */
            if (cur_movie >= 0) {
                keep  = (buf_n <= max_watching || max_watching <= 0) ? buf_n : max_watching;
                first = buf_n - keep;
                cf_build_new_movie(b, cur_movie);
                b->Heads[b->NbMovies - 1].Start = b->NbObs;
                for (i = first; i < buf_n; i++) {
                    cf_build_push_obs(b, buf_user[i], buf_score[i]);
                }
                b->Heads[b->NbMovies - 1].Nb = keep;
            }
            cur_movie = mid;
            buf_n = 0;
        }
        uidx = (uid >= 0 && uid <= cu->MaxId) ? cu->IdToIndex[uid] : -1;
        if (uidx < 0) continue;
        if (buf_n == buf_cap) {
            int32_t nc = buf_cap * 2;
            int32_t *gu = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)nc, "CfBufU");
            float   *gs = (float *)  mem_alloc(sizeof(float)   * (size_t)nc, "CfBufS");
            memcpy(gu, buf_user, sizeof(int32_t) * (size_t)buf_cap);
            memcpy(gs, buf_score, sizeof(float) * (size_t)buf_cap);
            mem_free(buf_user, sizeof(int32_t) * (size_t)buf_cap);
            mem_free(buf_score, sizeof(float) * (size_t)buf_cap);
            buf_user = gu; buf_score = gs; buf_cap = nc;
        }
        buf_user[buf_n] = uidx;
        buf_score[buf_n] = score;
        buf_n++;
    }
    /* dernier film */
    if (cur_movie >= 0 && buf_n > 0) {
        int32_t keep  = (buf_n <= max_watching || max_watching <= 0) ? buf_n : max_watching;
        int32_t first = buf_n - keep;
        int32_t i;
        cf_build_new_movie(b, cur_movie);
        for (i = first; i < buf_n; i++) cf_build_push_obs(b, buf_user[i], buf_score[i]);
        b->Heads[b->NbMovies - 1].Nb = keep;
    }
    fclose(f);
    free(line);
    mem_free(buf_user, sizeof(int32_t) * (size_t)buf_cap);
    mem_free(buf_score, sizeof(float) * (size_t)buf_cap);

    if (verbose) {
        printf("  [CF] %d films, %lld observations (<= %d utilisateurs/film)\n",
               b->NbMovies, (long long)b->NbObs, max_watching);
    }
    return 0;
}

/* ================================================================== */
/*  Ecriture des sorties                                              */
/* ================================================================== */

/* parametres d'apprentissage partages par les threads */
static double g_epsilon = 1e-10;
static int    g_max_iter = 50;
static int    g_criterion = 1;

/* Calcule les 4 vecteurs d'un film dans vecs[f][*]. */
static void cf_compute_movie(const CfArena *ar, const CfMovieHead *h,
                             const int *freq_occ, const char *zip_chars,
                             const int *zip_freqs, int nb_zip, int *zip_group_of,
                             HmmWork *work, int fidelity,
                             long double *fa, long double *fb,
                             long double *fa2, long double *fb2,
                             double vecs[CF_NB_FEATURES][HMM_MAX_SYMBOLS])
{
    int f;
    int32_t t, nb = h->Nb;
    int states[CF_MAX_USERS_WATCHING];
    int syms[CF_MAX_USERS_WATCHING];

    for (t = 0; t < nb; t++) {
        const CfObs *o = &ar->Obs[h->Start + t];
        const CfUser *u = &ar->Users[o->UserIndex];
        states[t] = state_of(o->Score) - 1;
        {
            int sym = cf_symbol(f, u, freq_occ, zip_chars, zip_freqs, nb_zip,
                                zip_group_of) - 1;
            (void)sym;
        }
    }

    for (f = 0; f < CF_NB_FEATURES; f++) {
        HmmLite init, lambda;

        for (t = 0; t < nb; t++) {
            const CfObs *o = &ar->Obs[h->Start + t];
            const CfUser *u = &ar->Users[o->UserIndex];
            int sym = cf_symbol(f, u, freq_occ, zip_chars, zip_freqs, nb_zip,
                                zip_group_of) - 1;
            if (sym < 0) sym = 0;
            if (sym >= CF_M[f]) sym = CF_M[f] - 1;
            syms[t] = sym;
        }
        hmm_init_from_sequence_m(&init, CF_M[f], states, syms, (int)nb);
        if (nb >= 2) {
            if (fidelity) {
                hmm_baum_welch_fidelity(&init, syms, (int)nb, g_epsilon,
                                        g_max_iter, fa, fb, fa2, fb2, &lambda);
            } else {
                hmm_baum_welch(&init, syms, (int)nb, g_epsilon, g_max_iter,
                               g_criterion, work, &lambda, NULL);
            }
        } else {
            hmm_copy(&lambda, &init);
        }
        hmm_vector(&lambda, vecs[f]);
    }
}

/* Ecrit les 4 lignes d'un film (appelee dans une region `ordered`). */
static void cf_write_movie(int32_t movie_id,
                           double vecs[CF_NB_FEATURES][HMM_MAX_SYMBOLS],
                           FILE *out[CF_NB_FEATURES])
{
    int f, k;
    for (f = 0; f < CF_NB_FEATURES; f++) {
        if (out[f] == NULL) continue;
        fprintf(out[f], "%d,[", (int)movie_id);
        for (k = 0; k < CF_M[f]; k++) {
            if (k) fputc(',', out[f]);
            fprintf(out[f], "%g", vecs[f][k]);
        }
        fputs("]\n", out[f]);
    }
}

/* ================================================================== */
/*  Programme principal du sous-systeme CF                            */
/* ================================================================== */

int cf_run(const char *users_file, const char *ratings_movies_file,
           const char *out_dir, int max_users_watching, int max_iter,
           double epsilon, int criterion, int nb_threads, int fidelity,
           int rank, int size, MPI_Comm comm, int verbose)
{
    CfUsers cu;
    CfBuild build;
    void *base = NULL;
    int kind = 0;
    size_t total_bytes = 0;
    CfArena ar;
    int32_t my_first, my_count;
    FILE *out[CF_NB_FEATURES];
    char path[2048];
    HmmWork *works = NULL;
    long double *fid_a = NULL, *fid_b = NULL, *fid_a2 = NULL, *fid_b2 = NULL;
    int *zip_group_of = NULL;
    int i, f;

    g_epsilon = epsilon;
    g_max_iter = max_iter;
    g_criterion = criterion;

    if (nb_threads < 1) nb_threads = 1;
    omp_set_num_threads(nb_threads);

    memset(&cu, 0, sizeof(cu));
    memset(&build, 0, sizeof(build));

    /* ---------------- 1. serveur de donnees (rang 0) ---------------- */
    if (rank == 0) {
        int32_t nb;
        int64_t off;
        CfHeader *hdr;
        CfUser *mu;
        CfMovieHead *mh;
        CfObs *mo;

        if (cf_users_load(users_file, &cu, verbose) != 0) return -1;
        if (cf_read_ratings(ratings_movies_file, &cu, &build,
                            max_users_watching, verbose) != 0) return -1;

        off = (int64_t)sizeof(CfHeader);
        off = (off + 7) & ~7LL;
        {
            int64_t users_off = off;
            int64_t heads_off, obs_off;
            off += (int64_t)cu.NbUsers * (int64_t)sizeof(CfUser);
            off = (off + 7) & ~7LL;
            heads_off = off;
            off += (int64_t)build.NbMovies * (int64_t)sizeof(CfMovieHead);
            off = (off + 7) & ~7LL;
            obs_off = off;
            off += build.NbObs * (int64_t)sizeof(CfObs);
            off = (off + 4095) & ~4095LL;
            total_bytes = (size_t)off;

            if (shm_store_create(CF_SHM_NAME, total_bytes, &base, &kind) != 0) {
                fprintf(stderr, "cf: creation de l'arene impossible\n");
                return -1;
            }
            hdr = (CfHeader *)base;
            hdr->Magic = CF_MAGIC;
            hdr->NbMovies = build.NbMovies;
            hdr->NbUsers = cu.NbUsers;
            hdr->ObsCount = build.NbObs;
            hdr->UsersOffset = users_off;
            hdr->HeadsOffset = heads_off;
            hdr->ObsOffset = obs_off;
            hdr->TotalBytes = (int64_t)total_bytes;
            hdr->ServerThreads = nb_threads;

            mu = (CfUser *)((char *)base + users_off);
            mh = (CfMovieHead *)((char *)base + heads_off);
            mo = (CfObs *)((char *)base + obs_off);

            /* recopie parallele (OpenMP) dans le segment partage */
#pragma omp parallel for schedule(static)
            for (nb = 0; nb < cu.NbUsers; nb++) {
                mu[nb] = cu.Users[nb];
            }
#pragma omp parallel for schedule(static)
            for (nb = 0; nb < build.NbMovies; nb++) {
                mh[nb] = build.Heads[nb];
            }
#pragma omp parallel for schedule(static)
            for (i = 0; i < (int)(build.NbObs / 4096 + 1); i++) {
                int64_t s = (int64_t)i * 4096;
                int64_t e = s + 4096;
                int64_t k;
                if (e > build.NbObs) e = build.NbObs;
                for (k = s; k < e; k++) mo[k] = build.Obs[k];
            }
            if (verbose) {
                printf("  [CF] arene partagee : %.2f Mo (%s)\n",
                       (double)total_bytes / 1048576.0,
                       (kind == SHM_KIND_POSIX) ? "shm_open" : "fichier mappe");
            }
        }
        mem_free(cu.Users, sizeof(CfUser) * (size_t)cu.NbUsers);
        mem_free(cu.IdToIndex, sizeof(int32_t) * (size_t)(cu.MaxId + 1));
        mem_free(build.Heads, sizeof(CfMovieHead) * (size_t)build.CapMovies);
        mem_free(build.Obs, sizeof(CfObs) * (size_t)build.CapObs);
        shm_store_detach(base, total_bytes);
    }

    /* ---------------- 2. diffusion et attachement ------------------- */
    {
        long long bytes_ll = (long long)total_bytes;
        int32_t nb_movies = (rank == 0) ? build.NbMovies : 0;
        MPI_Bcast(&bytes_ll, 1, MPI_LONG_LONG, 0, comm);
        MPI_Bcast(&nb_movies, 1, MPI_INT, 0, comm);
        total_bytes = (size_t)bytes_ll;
        if (rank != 0) build.NbMovies = nb_movies;
    }
    memset(&ar, 0, sizeof(ar));
    if (shm_store_attach(CF_SHM_NAME, total_bytes, &base, 0) != 0) {
        fprintf(stderr, "cf: attachement impossible (rang %d)\n", rank);
        return -1;
    }
    ar.Base = base;
    ar.Bytes = total_bytes;
    ar.Hdr = (const CfHeader *)base;
    ar.Users = (const CfUser *)((const char *)base + ar.Hdr->UsersOffset);
    ar.Heads = (const CfMovieHead *)((const char *)base + ar.Hdr->HeadsOffset);
    ar.Obs = (const CfObs *)((const char *)base + ar.Hdr->ObsOffset);

    /* tables de discretisation : recalculées par chaque rang (petites) */
    {
        int occ_max = 21;
        cu.NbUsers = ar.Hdr->NbUsers;
        cu.FreqOccupation = (int *)mem_calloc((size_t)(occ_max + 2), sizeof(int), "CfFreqOcc");
        for (i = 0; i < cu.NbUsers; i++) {
            int o = ar.Users[i].Occupation;
            if (o >= 0 && o < occ_max + 2) cu.FreqOccupation[o]++;
        }
        for (i = 0; i < cu.NbUsers; i++) {
            unsigned char c = (unsigned char)ar.Users[i].ZipCode[0];
            if (cu.ZipFreqs[c] == 0) {
                cu.ZipChars[cu.NbZipGroups] = (char)c;
                cu.NbZipGroups++;
            }
            cu.ZipFreqs[c]++;
        }
        zip_group_of = (int *)mem_calloc(256, sizeof(int), "CfZipGroup");
        for (i = 0; i < 256; i++) zip_group_of[i] = -1;
        for (i = 0; i < cu.NbZipGroups; i++) {
            zip_group_of[(unsigned char)cu.ZipChars[i]] = i;
        }
    }

    /* ---------------- 3. calculs MPI sur les films ------------------ */
    my_first = (int32_t)((int64_t)rank * ar.Hdr->NbMovies / size);
    my_count = (int32_t)((int64_t)(rank + 1) * ar.Hdr->NbMovies / size - my_first);

    for (f = 0; f < CF_NB_FEATURES; f++) {
        snprintf(path, sizeof(path), "%s/FeatureVectors_CF_%d.part%d.dat",
                 out_dir, f + 1, rank);
        out[f] = fopen(path, "wt");
        if (out[f] != NULL) setvbuf(out[f], NULL, _IOFBF, 1u << 20);
    }

    works = (HmmWork *)mem_calloc((size_t)nb_threads, sizeof(HmmWork), "CfWorks");
    for (i = 0; i < nb_threads; i++) hmm_work_init(&works[i], CF_MAX_USERS_WATCHING);
    {
        size_t sz = sizeof(long double) * CF_MAX_USERS_WATCHING * HMM_MAX_STATES;
        fid_a  = (long double *)mem_alloc(sz * nb_threads, "cfFidA");
        fid_b  = (long double *)mem_alloc(sz * nb_threads, "cfFidB");
        fid_a2 = (long double *)mem_alloc(sz * nb_threads, "cfFidA2");
        fid_b2 = (long double *)mem_alloc(sz * nb_threads, "cfFidB2");
    }

    {
        int32_t m;
        double t0 = MPI_Wtime();
#pragma omp parallel for ordered schedule(dynamic, 8) num_threads(nb_threads)
        for (m = 0; m < my_count; m++) {
            HmmWork *w = &works[omp_get_thread_num()];
            const CfMovieHead *h = &ar.Heads[my_first + m];
            double vecs[CF_NB_FEATURES][HMM_MAX_SYMBOLS];

            {
                size_t sz = sizeof(long double) * CF_MAX_USERS_WATCHING * HMM_MAX_STATES;
                int tid = omp_get_thread_num();
                cf_compute_movie(&ar, h, cu.FreqOccupation, cu.ZipChars,
                                 cu.ZipFreqs, cu.NbZipGroups, zip_group_of, w,
                                 fidelity, fid_a + (size_t)tid * (sz / sizeof(long double)),
                                 fid_b + (size_t)tid * (sz / sizeof(long double)),
                                 fid_a2 + (size_t)tid * (sz / sizeof(long double)),
                                 fid_b2 + (size_t)tid * (sz / sizeof(long double)),
                                 vecs);
            }
#pragma omp ordered
            {
                cf_write_movie(h->Movie_Id, vecs, out);
            }
        }
        if (verbose && rank == 0) {
            printf("  [CF] calcul : %.2f s (rang 0)\n", MPI_Wtime() - t0);
        }
    }

    for (f = 0; f < CF_NB_FEATURES; f++) {
        if (out[f] != NULL) fclose(out[f]);
    }
    for (i = 0; i < nb_threads; i++) hmm_work_free(&works[i]);
    {
        size_t sz = sizeof(long double) * CF_MAX_USERS_WATCHING * HMM_MAX_STATES;
        mem_free(fid_a, sz * nb_threads);  mem_free(fid_b, sz * nb_threads);
        mem_free(fid_a2, sz * nb_threads); mem_free(fid_b2, sz * nb_threads);
    }
    mem_free(works, (size_t)nb_threads * sizeof(HmmWork));
    mem_free(cu.FreqOccupation, sizeof(int) * 23);
    mem_free(zip_group_of, 256 * sizeof(int));

    /* ---------------- 4. fusion (rang 0) --------------------------- */
    MPI_Barrier(comm);
    if (rank == 0) {
        for (f = 0; f < CF_NB_FEATURES; f++) {
            FILE *g;
            int r;
            char part[2048];
            snprintf(path, sizeof(path), "%s/FeatureVectors_CF_%d.dat", out_dir, f + 1);
            g = fopen(path, "wb");
            if (g != NULL) {
                char *buf = (char *)malloc(4u << 20);
                for (r = 0; r < size; r++) {
                    FILE *h;
                    size_t nb;
                    snprintf(part, sizeof(part), "%s/FeatureVectors_CF_%d.part%d.dat",
                             out_dir, f + 1, r);
                    h = fopen(part, "rb");
                    if (h == NULL) continue;
                    while ((nb = fread(buf, 1, 4u << 20, h)) > 0) {
                        fwrite(buf, 1, nb, g);
                    }
                    fclose(h);
                }
                free(buf);
                fclose(g);
            }
        }
        /* MovieVectors.csv = concatenation des 4 caracteristiques */
        {
            const char *dats[CF_NB_FEATURES];
            char names[CF_NB_FEATURES][2048];
            for (f = 0; f < CF_NB_FEATURES; f++) {
                snprintf(names[f], sizeof(names[f]), "%s/FeatureVectors_CF_%d.dat",
                         out_dir, f + 1);
                dats[f] = names[f];
            }
            snprintf(path, sizeof(path), "%s/MovieVectors.csv", out_dir);
            if (merge_feature_vectors(dats, CF_NB_FEATURES, path, NULL, verbose) != 0) {
                fprintf(stderr, "cf: echec de la fusion des vecteurs de films\n");
            }
        }
        shm_store_unlink(CF_SHM_NAME);
    }

    shm_store_detach(base, total_bytes);
    return 0;
}
