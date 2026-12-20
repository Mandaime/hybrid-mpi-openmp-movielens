#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>

#include <omp.h>

#include "arena.h"
#include "dataset.h"
#include "shm_store.h"
#include "mem_probe.h"

/* ------------------------------------------------------------------ */
/*  Description d'une tranche de construction                          */
/* ------------------------------------------------------------------ */

typedef struct Chunk {
    long Start;        /* offset octet du debut (sur un debut de ligne)  */
    long End;          /* offset octet de fin (debut de ligne suivant)   */
    long NbUsers;
    long NbObs;
    long UserBase;     /* index du 1er utilisateur dans ArenaUser        */
    long ObsBase;      /* index de la 1re observation dans ArenaObs      */
} Chunk;

/* Lecture brute d'une plage du fichier. */
static char *read_range(const char *path, long start, long end, size_t *len_out)
{
    FILE *f;
    char *buf;
    size_t len;
    size_t got;

    if (end <= start) {
        *len_out = 0;
        return NULL;
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, start, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    len = (size_t)(end - start);
    buf = (char *)mem_alloc(len + 1, "arena_chunk");
    got = fread(buf, 1, len, f);
    fclose(f);
    buf[got] = '\0';
    *len_out = got;
    return buf;
}

/* Passe 1 : comptage pur (scan de caracteres, sans analyse de nombres). */
static void count_chunk(const char *path, Chunk *c)
{
    FILE *f;
    char buf[1u << 20];
    long remaining;
    long users = 0, obs = 0;
    int has_content = 0;

    f = fopen(path, "rb");
    if (f == NULL) {
        c->NbUsers = 0;
        c->NbObs = 0;
        return;
    }
    if (fseek(f, c->Start, SEEK_SET) != 0) {
        fclose(f);
        c->NbUsers = 0;
        c->NbObs = 0;
        return;
    }
    remaining = c->End - c->Start;

    while (remaining > 0) {
        size_t want = (remaining < (long)sizeof(buf)) ? (size_t)remaining : sizeof(buf);
        size_t n = fread(buf, 1, want, f);
        size_t i;

        if (n == 0) {
            break;
        }
        for (i = 0; i < n; i++) {
            const char ch = buf[i];
            if (ch == '(') {
                obs++;
                has_content = 1;
            } else if (ch == '\n') {
                if (has_content) {
                    users++;
                }
                has_content = 0;
            } else if (!isspace((unsigned char)ch)) {
                has_content = 1;
            }
        }
        remaining -= (long)n;
    }
    if (has_content) {
        users++;
    }
    fclose(f);

    c->NbUsers = users;
    c->NbObs = obs;
}

/* Passe 2 : remplissage de l'arene (analyse complete + resolution des films). */
static void fill_chunk(const char *path, Chunk *c,
                       ArenaUser *users, ArenaObs *obs,
                       const MovieTable *mt, int max_movies)
{
    size_t len = 0;
    char *buf = read_range(path, c->Start, c->End, &len);
    const char *p;
    const char *pend;
    long u = c->UserBase;
    long opos = c->ObsBase;
    long dropped = 0;

    if (buf == NULL) {
        c->NbUsers = 0;
        c->NbObs = 0;
        return;
    }

    p = buf;
    pend = buf + len;

    while (p < pend) {
        const char *line_end = (const char *)memchr(p, '\n', (size_t)(pend - p));
        const char *q;
        ArenaUser *au;
        int32_t n = 0;

        if (line_end == NULL) {
            line_end = pend;
        }
        q = p;
        while (q < line_end && isspace((unsigned char)*q)) {
            q++;
        }
        if (q >= line_end) {            /* ligne vide : ignoree */
            p = line_end + 1;
            continue;
        }

        au = &users[u];
        au->User_Id   = 0;
        au->Start     = opos;
        au->Nb        = 0;
        au->NbDropped = 0;
        au->Pad       = 0;

        q = ds_parse_i32(q, &au->User_Id);

        while (q < line_end) {
            int32_t movie_id = 0;
            float score = 0.0f;
            int idx;

            while (q < line_end && *q != '(') {
                q++;
            }
            if (q >= line_end) {
                break;
            }
            q++;
            q = ds_parse_i32(q, &movie_id);
            while (q < line_end && *q != ',') {
                q++;
            }
            if (q < line_end) {
                q++;                     /* la virgule */
            }
            q = ds_parse_flt(q, &score);
            while (q < line_end && *q != ')') {
                q++;
            }
            if (q < line_end) {
                q++;                     /* la parenthese fermante */
            }

            idx = movies_index_of(mt, movie_id);
            if (idx < 0) {
                dropped++;
                au->NbDropped++;
                continue;
            }
            if (n >= max_movies) {
                continue;
            }
            obs[opos].MovieIndex = idx;
            obs[opos].Score      = score;
            opos++;
            n++;
        }

        au->Nb = n;
        u++;
        p = line_end + 1;
    }

    mem_free(buf, len + 1);

    c->NbUsers = u - c->UserBase;
    c->NbObs   = opos - c->ObsBase;
    (void)dropped;     /* total lu dans les en-tetes ArenaUser */
}

/* Positionne la borne `target` sur le debut de la ligne suivante. */
static long snap_to_line(const char *path, long target, long file_size)
{
    FILE *f;
    char buf[4096];
    long pos = target;

    if (target <= 0) {
        return 0;
    }
    if (target >= file_size) {
        return file_size;
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        return target;
    }
    if (fseek(f, target, SEEK_SET) != 0) {
        fclose(f);
        return target;
    }
    for (;;) {
        size_t n = fread(buf, 1, sizeof(buf), f);
        size_t i;
        if (n == 0) {
            pos = file_size;
            break;
        }
        for (i = 0; i < n; i++) {
            if (buf[i] == '\n') {
                pos = pos + (long)i + 1;
                fclose(f);
                return pos;
            }
        }
        pos += (long)n;
    }
    fclose(f);
    return file_size;
}

/* ------------------------------------------------------------------ */
/*  Construction de l'arene                                            */
/* ------------------------------------------------------------------ */

int arena_build(const char *seq_path, const char *movies_path,
                const char *movie_vectors_csv, int nb_clusters, int profile,
                const char *shm_name, int nb_server_threads,
                int max_movies, int verbose,
                size_t *out_bytes, int *out_kind, int *out_chunks)
{
    MovieTable mt;
    struct stat st;
    long file_size;
    int nb_chunks, k;
    Chunk *chunks;
    ArenaHeader *hdr = NULL;
    ArenaUser *users = NULL;
    ArenaObs *obs = NULL;
    void *base = NULL;
    int kind = 0;
    long total_users = 0, total_obs = 0;
    long used_users = 0, used_obs = 0, total_dropped = 0;
    size_t total_bytes;
    double t0, t1, t2, t3;

    if (nb_server_threads < 1) {
        nb_server_threads = 1;
    }
    omp_set_num_threads(nb_server_threads);

    t0 = omp_get_wtime();

    /* ---- 1. Table des films (une seule fois, sur le serveur) ---------- */
    if (movies_load(movies_path, nb_clusters, profile, &mt, verbose) <= 0) {
        fprintf(stderr, "arena: aucun film lu dans %s\n", movies_path);
        return -1;
    }
    if (movie_vectors_csv != NULL) {
        movies_write_vectors_csv(&mt, movie_vectors_csv);
    }

    if (stat(seq_path, &st) != 0) {
        fprintf(stderr, "arena: impossible d'acceder a %s\n", seq_path);
        movies_free(&mt);
        return -1;
    }
    file_size = (long)st.st_size;

    /* ---- 2. Decoupage en tranches alignees sur des debuts de ligne ---- */
    nb_chunks = nb_server_threads * 4;
    if (nb_chunks < 8) nb_chunks = 8;
    if (nb_chunks > 256) nb_chunks = 256;
    chunks = (Chunk *)mem_calloc((size_t)nb_chunks, sizeof(Chunk), "arena_chunks");

    {
        long *bnd = (long *)mem_alloc(sizeof(long) * (size_t)(nb_chunks + 1), "arena_bnd");
        bnd[0] = 0;
        for (k = 1; k < nb_chunks; k++) {
            long target  = (long)((double)file_size * (double)k / (double)nb_chunks);
            long snapped = snap_to_line(seq_path, target, file_size);
            if (snapped < bnd[k - 1]) {
                snapped = bnd[k - 1];
            }
            bnd[k] = snapped;
        }
        bnd[nb_chunks] = file_size;
        for (k = 0; k < nb_chunks; k++) {
            chunks[k].Start = bnd[k];
            chunks[k].End   = bnd[k + 1];
        }
        mem_free(bnd, sizeof(long) * (size_t)(nb_chunks + 1));
    }

    /* ---- 3. Passe 1 : comptage, en PARALLELE (OpenMP) ---------------- */
    t1 = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1)
    for (k = 0; k < nb_chunks; k++) {
        count_chunk(seq_path, &chunks[k]);
    }
    t2 = omp_get_wtime();

    for (k = 0; k < nb_chunks; k++) {
        chunks[k].UserBase = total_users;
        chunks[k].ObsBase  = total_obs;
        total_users += chunks[k].NbUsers;
        total_obs   += chunks[k].NbObs;
    }
    if (total_users <= 0) {
        fprintf(stderr, "arena: aucune sequence utilisateur dans %s\n", seq_path);
        mem_free(chunks, (size_t)nb_chunks * sizeof(Chunk));
        movies_free(&mt);
        return -1;
    }

    /* ---- 4. Dimensionnement + creation du segment partage ------------ */
    {
        size_t off = sizeof(ArenaHeader);
        off += (size_t)mt.NbMovies * sizeof(MovieLite);
        off = (off + 7u) & ~(size_t)7u;
        off += (size_t)total_users * sizeof(ArenaUser);
        off = (off + 7u) & ~(size_t)7u;
        off += (size_t)total_obs * sizeof(ArenaObs);
        total_bytes = (off + 4095u) & ~(size_t)4095u;
    }

    if (shm_store_create(shm_name, total_bytes, &base, &kind) != 0) {
        mem_free(chunks, (size_t)nb_chunks * sizeof(Chunk));
        movies_free(&mt);
        return -1;
    }

    hdr = (ArenaHeader *)base;
    {
        size_t off = sizeof(ArenaHeader);
        hdr->MoviesOffset = (int64_t)off;
        off += (size_t)mt.NbMovies * sizeof(MovieLite);
        off = (off + 7u) & ~(size_t)7u;
        hdr->UsersOffset = (int64_t)off;
        off += (size_t)total_users * sizeof(ArenaUser);
        off = (off + 7u) & ~(size_t)7u;
        hdr->ObsOffset = (int64_t)off;
    }

    users = (ArenaUser *)((char *)base + hdr->UsersOffset);
    obs   = (ArenaObs *)((char *)base + hdr->ObsOffset);

    memcpy((char *)base + hdr->MoviesOffset, mt.Movies,
           (size_t)mt.NbMovies * sizeof(MovieLite));

    /* ---- 5. Passe 2 : remplissage, en PARALLELE (OpenMP) ------------ */
    t3 = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1)
    for (k = 0; k < nb_chunks; k++) {
        fill_chunk(seq_path, &chunks[k], users, obs, &mt, max_movies);
    }

    for (k = 0; k < nb_chunks; k++) {
        used_users += chunks[k].NbUsers;
        used_obs   += chunks[k].NbObs;
    }
    {
        long i;
        for (i = 0; i < used_users; i++) {
            total_dropped += users[i].NbDropped;
        }
    }

    hdr->Magic         = ARENA_MAGIC;
    hdr->Version       = ARENA_VERSION;
    hdr->NbMovies      = mt.NbMovies;
    hdr->NbUsers       = (int32_t)used_users;
    hdr->ObsCount      = (int64_t)used_obs;
    hdr->TotalBytes    = (int64_t)total_bytes;
    hdr->DroppedCount  = (int64_t)total_dropped;
    hdr->ServerThreads = nb_server_threads;
    hdr->NbChunks      = nb_chunks;

    if (out_bytes != NULL) *out_bytes = total_bytes;
    if (out_kind != NULL)  *out_kind = kind;
    if (out_chunks != NULL) *out_chunks = nb_chunks;

    if (verbose) {
        printf("  [serveur OpenMP] %d threads, %d tranches de %.1f Mo\n",
               nb_server_threads, nb_chunks,
               (double)file_size / (double)nb_chunks / 1048576.0);
        printf("  [serveur] comptage  : %6.2f s\n", t2 - t1);
        printf("  [serveur] remplissage : %6.2f s\n", omp_get_wtime() - t3);
        printf("  [serveur] arene     : %ld utilisateurs, %ld observations, %s\n",
               used_users, used_obs, mem_human((double)total_bytes));
        printf("  [serveur] support   : %s\n",
               (kind == SHM_KIND_POSIX) ? "memoire partagee POSIX (shm_open)"
                                        : "fichier mappe en MAP_SHARED");
        if (total_dropped > 0) {
            printf("  [serveur] observations ecartees (films absents) : %ld\n",
                   total_dropped);
        }
        printf("  [serveur] duree totale : %.2f s\n", omp_get_wtime() - t0);
        fflush(stdout);
    }

    shm_store_detach(base, total_bytes);
    mem_free(chunks, (size_t)nb_chunks * sizeof(Chunk));
    movies_free(&mt);
    return 0;
}

int arena_attach(Arena *a, const char *shm_name, size_t bytes)
{
    void *base = NULL;

    memset(a, 0, sizeof(*a));
    if (shm_store_attach(shm_name, bytes, &base, 0) != 0) {
        return -1;
    }
    a->Base  = base;
    a->Bytes = bytes;
    a->Hdr   = (const ArenaHeader *)base;

    if (a->Hdr->Magic != ARENA_MAGIC || a->Hdr->Version != ARENA_VERSION) {
        fprintf(stderr, "arena: en-tete invalide (magic=0x%08X)\n", a->Hdr->Magic);
        shm_store_detach(base, bytes);
        memset(a, 0, sizeof(*a));
        return -1;
    }
    a->Movies = (const MovieLite *)((const char *)base + a->Hdr->MoviesOffset);
    a->Users  = (const ArenaUser *)((const char *)base + a->Hdr->UsersOffset);
    a->Obs    = (const ArenaObs  *)((const char *)base + a->Hdr->ObsOffset);
    return 0;
}

void arena_detach(Arena *a)
{
    if (a->Base != NULL) {
        shm_store_detach((void *)a->Base, a->Bytes);
    }
    memset(a, 0, sizeof(*a));
}
