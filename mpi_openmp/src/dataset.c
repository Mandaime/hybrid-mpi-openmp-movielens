#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <sys/types.h>

#include "dataset.h"
#include "mem_probe.h"

/* ================================================================== */
/*  Analyseurs rapides (le fichier fait ~100 Mo : fscanf est trop lent) */
/* ================================================================== */

static const char *skip_spaces(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\r') {
        p++;
    }
    return p;
}

const char *ds_parse_i32(const char *p, int32_t *out)
{
    int neg = 0;
    int64_t v = 0;
    int any = 0;

    p = skip_spaces(p);
    if (*p == '-') { neg = 1; p++; }
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        p++;
        any = 1;
    }
    if (!any) {
        char *end = NULL;
        v = (int64_t)strtol(p, &end, 10);
        p = (end != NULL) ? end : p;
    }
    *out = (int32_t)(neg ? -v : v);
    return p;
}

const char *ds_parse_flt(const char *p, float *out)
{
    int neg = 0;
    double v = 0.0;
    int any = 0;

    p = skip_spaces(p);
    if (*p == '-') { neg = 1; p++; }
    while (*p >= '0' && *p <= '9') {
        v = v * 10.0 + (double)(*p - '0');
        p++;
        any = 1;
    }
    if (*p == '.') {
        double scale = 0.1;
        p++;
        while (*p >= '0' && *p <= '9') {
            v += (double)(*p - '0') * scale;
            scale *= 0.1;
            p++;
            any = 1;
        }
    }
    if (!any) {
        char *end = NULL;
        v = strtod(p, &end);
        p = (end != NULL) ? end : p;
    }
    *out = (float)(neg ? -v : v);
    return p;
}

/* ================================================================== */
/*  Table des films                                                   */
/* ================================================================== */

static inline uint32_t hash_u32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static int movies_push(MovieTable *t, const MovieLite *m)
{
    if (t->NbMovies == t->Cap) {
        int32_t new_cap = (t->Cap == 0) ? 4096 : t->Cap * 2;
        MovieLite *grown = (MovieLite *)mem_alloc(sizeof(MovieLite) * (size_t)new_cap,
                                                  "Movies");
        if (t->Movies != NULL) {
            memcpy(grown, t->Movies, sizeof(MovieLite) * (size_t)t->NbMovies);
            mem_free(t->Movies, sizeof(MovieLite) * (size_t)t->Cap);
        }
        t->Movies = grown;
        t->Cap = new_cap;
    }
    t->Movies[t->NbMovies++] = *m;
    return 0;
}

/*
 * Format d'une ligne de movies.data :
 *   1,1995,3.92,49695,{2,3,4,5,9},#Toy Story#
 * Le titre est ignore (jamais utilise par le calcul) : on saute la fin de
 * ligne, ce qui rend l'analyse insensible aux '#' ou ',' dans les titres.
 */
static int parse_movie_line(char *line, MovieLite *m)
{
    const char *p = line;
    int32_t id = -1, year = 0, votes = 0;

    memset(m, 0, sizeof(*m));

    p = ds_parse_i32(p, &id);
    while (*p != '\0' && *p != ',') p++;
    if (*p == ',') p++;

    p = ds_parse_i32(p, &year);
    while (*p != '\0' && *p != ',') p++;
    if (*p == ',') p++;

    p = ds_parse_flt(p, &m->Vote_average);
    while (*p != '\0' && *p != ',') p++;
    if (*p == ',') p++;

    p = ds_parse_i32(p, &votes);
    while (*p != '\0' && *p != '{') {
        if (*p == '\n' || *p == '\r') {
            return -1;
        }
        p++;
    }
    if (*p == '{') {
        p++;
        for (;;) {
            int32_t g;
            p = ds_parse_i32(p, &g);
            if (g > 0 && g <= NB_GENRE_IDS) {
                m->GenreMask |= (1u << (g - 1));
            }
            while (*p == ' ') p++;
            if (*p == ',') { p++; continue; }
            break;
        }
    }

    m->Movie_Id     = id;
    m->Release_date = year;
    m->Vote_count   = votes;
    return 0;
}

int movies_load(const char *path, int nb_clusters, int profile, MovieTable *t, int verbose)
{
    FILE *f;
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t nb_read;
    int32_t freq[NB_GENRE_IDS];
    int i, g;

    memset(t, 0, sizeof(*t));
    for (g = 0; g < NB_GENRE_IDS; g++) {
        freq[g] = 0;
    }

    f = fopen(path, "rt");
    if (f == NULL) {
        fprintf(stderr, "Impossible d'ouvrir %s\n", path);
        return -1;
    }

    for (;;) {
        MovieLite m;
        nb_read = getline(&line, &line_cap, f);
        if (nb_read <= 0) {
            break;
        }
        if (line[0] == '\n' || line[0] == '\0') {
            continue;
        }
        if (parse_movie_line(line, &m) != 0) {
            continue;
        }
        if (movies_push(t, &m) != 0) {
            break;
        }
        for (g = 0; g < NB_GENRE_IDS; g++) {
            if (m.GenreMask & (1u << g)) {
                freq[g] += 1;
            }
        }
    }
    free(line);
    fclose(f);

    /* Precalcul des 4 symboles, une fois par film. */
    for (i = 0; i < t->NbMovies; i++) {
        MovieLite *m = &t->Movies[i];
        m->Sym[0] = (uint8_t)symbol_of_release_date(m->Release_date);
        m->Sym[1] = (uint8_t)symbol_of_vote_average(m->Vote_average);
        m->Sym[2] = (uint8_t)symbol_of_vote_count(m->Vote_count, profile);
        m->Sym[3] = (uint8_t)symbol_of_genres_mask(m->GenreMask, freq, nb_clusters, profile);
    }

    /* Table de hachage id -> index (remplace IndexOfMovie lineaire). */
    movies_build_hash(t);

    if (verbose) {
        int nb_genres = 0;
        for (g = 0; g < NB_GENRE_IDS; g++) {
            if (freq[g] > 0) nb_genres++;
        }
        printf("  %d films charges, %d genres distincts, %d octets par film\n",
               t->NbMovies, nb_genres, (int)sizeof(MovieLite));
    }
    movies_build_hash(t);
    return t->NbMovies;
}

/* Table de hachage id -> index (remplace IndexOfMovie lineaire).
 * Construite sur chaque rang apres diffusion de la table des films. */
int movies_build_hash(MovieTable *t)
{
    int32_t cap = 1024;
    int i;

    while (cap < t->NbMovies * 2) {
        cap *= 2;
    }
    t->HashCap = cap;
    t->HashKey = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)cap, "HashKey");
    t->HashVal = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)cap, "HashVal");
    for (i = 0; i < cap; i++) {
        t->HashKey[i] = -1;
        t->HashVal[i] = -1;
    }
    for (i = 0; i < t->NbMovies; i++) {
        uint32_t h = hash_u32((uint32_t)t->Movies[i].Movie_Id) & (uint32_t)(cap - 1);
        while (t->HashKey[h] != -1) {
            if (t->HashKey[h] == t->Movies[i].Movie_Id) {
                break;
            }
            h = (h + 1) & (uint32_t)(cap - 1);
        }
        t->HashKey[h] = t->Movies[i].Movie_Id;
        t->HashVal[h] = i;
    }
    return 0;
}

void movies_free(MovieTable *t)
{
    mem_free(t->Movies, sizeof(MovieLite) * (size_t)t->Cap);
    mem_free(t->HashKey, sizeof(int32_t) * (size_t)t->HashCap);
    mem_free(t->HashVal, sizeof(int32_t) * (size_t)t->HashCap);
    memset(t, 0, sizeof(*t));
}

int movies_index_of(const MovieTable *t, int32_t movie_id)
{
    uint32_t mask = (uint32_t)(t->HashCap - 1);
    uint32_t h = hash_u32((uint32_t)movie_id) & mask;

    for (;;) {
        if (t->HashKey[h] == -1) {
            return -1;
        }
        if (t->HashKey[h] == movie_id) {
            return t->HashVal[h];
        }
        h = (h + 1) & mask;
    }
}

void movies_write_vectors_csv(const MovieTable *t, const char *path)
{
    FILE *f = fopen(path, "wt");
    int i;

    if (f == NULL) {
        fprintf(stderr, "Impossible de creer %s\n", path);
        return;
    }
    for (i = 0; i < t->NbMovies; i++) {
        const MovieLite *m = &t->Movies[i];
        fprintf(f, "%d,%d,%d,%d,%d\n", (int)m->Movie_Id,
                (int)m->Sym[0], (int)m->Sym[1], (int)m->Sym[2], (int)m->Sym[3]);
    }
    fclose(f);
}

/* ================================================================== */
/*  Index de lignes                                                   */
/* ================================================================== */

#define LINE_INDEX_CHUNK 2048

int line_index_build(const char *path, long chunk, LineIndex *idx, int verbose)
{
    FILE *f;
    char *buf;
    const size_t buf_cap = 8u * 1024u * 1024u;
    long nb_lines = 0;
    long cap_chunks = 64;
    int has_content = 0;
    long line_start = 0;
    uint64_t abs = 0;
    size_t n;

    if (chunk < 1) {
        chunk = LINE_INDEX_CHUNK;
    }
    memset(idx, 0, sizeof(*idx));
    idx->Chunk = chunk;
    idx->Offsets = (long *)mem_alloc(sizeof(long) * (size_t)cap_chunks, "LineIndex");
    idx->Offsets[0] = 0;
    idx->NbChunks = 1;

    f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "Impossible d'ouvrir %s\n", path);
        line_index_free(idx);
        return -1;
    }
    buf = (char *)mem_alloc(buf_cap, "LineIndexBuf");

    while ((n = fread(buf, 1, buf_cap, f)) > 0) {
        size_t i;
        for (i = 0; i < n; i++) {
            const char c = buf[i];
            if (c == '\n') {
                if (has_content) {
                    long next_index;
                    nb_lines++;
                    line_start = (long)(abs + i + 1);
                    next_index = nb_lines;          /* index de la ligne suivante */
                    if (next_index % chunk == 0) {
                        long k = next_index / chunk;
                        if (k >= cap_chunks) {
                            long new_cap = cap_chunks * 2;
                            long *grown;
                            while (k >= new_cap) new_cap *= 2;
                            grown = (long *)mem_alloc(sizeof(long) * (size_t)new_cap,
                                                     "LineIndex");
                            memcpy(grown, idx->Offsets, sizeof(long) * (size_t)cap_chunks);
                            mem_free(idx->Offsets, sizeof(long) * (size_t)cap_chunks);
                            idx->Offsets = grown;
                            cap_chunks = new_cap;
                        }
                        idx->Offsets[k] = line_start;
                        if (k + 1 > idx->NbChunks) {
                            idx->NbChunks = k + 1;
                        }
                    }
                } else {
                    line_start = (long)(abs + i + 1);
                }
                has_content = 0;
            } else if (!isspace((unsigned char)c)) {
                has_content = 1;
            }
        }
        abs += n;
    }
    if (has_content) {
        nb_lines++;
    }
    fclose(f);
    mem_free(buf, buf_cap);

    idx->NbLines = nb_lines;
    if (verbose) {
        printf("  %ld utilisateurs indexes (%ld points de reprise)\n",
               idx->NbLines, idx->NbChunks);
    }
    return 0;
}

void line_index_free(LineIndex *idx)
{
    mem_free(idx->Offsets, sizeof(long) * (size_t)idx->NbChunks);
    memset(idx, 0, sizeof(*idx));
}

long line_index_checkpoint(const LineIndex *idx, long line)
{
    long k = line / idx->Chunk;
    if (k < 0) k = 0;
    if (k >= idx->NbChunks) k = idx->NbChunks - 1;
    return idx->Offsets[k];
}

/* ================================================================== */
/*  Lecteur sequentiel                                                */
/* ================================================================== */

static int seq_refill(SeqReader *r)
{
    size_t remaining;

    if (r->Pos > 0) {
        remaining = r->Len - r->Pos;
        if (remaining > 0) {
            memmove(r->Buf, r->Buf + r->Pos, remaining);
        }
        r->FileOffset += (long)r->Pos;
        r->Len = remaining;
        r->Pos = 0;
    }

    if (r->Eof) {
        return 1;
    }
    if (r->Len + 2 >= r->Cap) {
        /* Ligne plus longue que le tampon : on double la capacite. */
        size_t new_cap = r->Cap * 2;
        char *grown = (char *)mem_alloc(new_cap, "SeqBuf");
        memcpy(grown, r->Buf, r->Len);
        mem_free(r->Buf, r->Cap);
        r->Buf = grown;
        r->Cap = new_cap;
    }

    {
        size_t n = fread(r->Buf + r->Len, 1, r->Cap - r->Len - 1, r->fp);
        if (n == 0) {
            r->Eof = 1;
        }
        r->Len += n;
        r->Buf[r->Len] = '\0';
    }
    return 1;
}

static int line_has_content(const char *p, size_t len)
{
    size_t i;
    for (i = 0; i < len; i++) {
        if (!isspace((unsigned char)p[i])) {
            return 1;
        }
    }
    return 0;
}

/*
 * Renvoie un pointeur sur la ligne complete suivante (NUL-terminee en place)
 * ou NULL en fin de fichier. *has_content indique si la ligne est non vide.
 * Le pointeur reste valide jusqu'au prochain appel.
 */
static char *seq_next_line(SeqReader *r, size_t *len_out, int *has_content)
{
    for (;;) {
        char *base = r->Buf + r->Pos;
        char *nl;

        if (r->Pos >= r->Len) {
            if (r->Eof) {
                return NULL;
            }
            seq_refill(r);
            continue;
        }

        nl = (char *)memchr(base, '\n', r->Len - r->Pos);
        if (nl != NULL) {
            size_t len = (size_t)(nl - base);
            char *line = base;
            *nl = '\0';
            r->Pos += len + 1;
            *len_out = len;
            *has_content = line_has_content(line, len);
            r->LineNo++;
            return line;
        }
        if (r->Eof) {
            size_t len = r->Len - r->Pos;
            char *line = base;
            r->Buf[r->Len] = '\0';
            r->Pos = r->Len;
            *len_out = len;
            *has_content = line_has_content(line, len);
            r->LineNo++;
            return line;
        }
        seq_refill(r);
    }
}

int seq_reader_open(SeqReader *r, const char *path, size_t buf_size)
{
    memset(r, 0, sizeof(*r));
    if (buf_size < 4096) {
        buf_size = 4096;
    }
    r->fp = fopen(path, "rb");
    if (r->fp == NULL) {
        fprintf(stderr, "Impossible d'ouvrir %s\n", path);
        return -1;
    }
    r->Cap = buf_size;
    r->Buf = (char *)mem_alloc(r->Cap, "SeqBuf");
    r->Buf[0] = '\0';
    return 0;
}

void seq_reader_close(SeqReader *r)
{
    if (r->fp != NULL) {
        fclose(r->fp);
    }
    mem_free(r->Buf, r->Cap);
    memset(r, 0, sizeof(*r));
}

int seq_reader_seek(SeqReader *r, long byte_offset, long skip_lines)
{
    long k;
    size_t len = 0;
    int has_content = 0;

    if (fseek(r->fp, byte_offset, SEEK_SET) != 0) {
        return -1;
    }
    r->Len = 0;
    r->Pos = 0;
    r->FileOffset = byte_offset;
    r->LineNo = 0;
    r->Eof = 0;
    r->Buf[0] = '\0';

    for (k = 0; k < skip_lines; k++) {
        char *line = seq_next_line(r, &len, &has_content);
        if (line == NULL) {
            return -1;
        }
    }
    return 0;
}

int seq_reader_next(SeqReader *r, int32_t *uid,
                    int32_t *movie_ids, float *scores, int *nb,
                    int max_movies)
{
    size_t len = 0;
    int has_content = 0;
    char *line;
    const char *p;
    int count = 0;

    for (;;) {
        line = seq_next_line(r, &len, &has_content);
        if (line == NULL) {
            return 0;
        }
        if (has_content) {
            break;
        }
    }

    p = line;
    {
        int32_t id = -1;
        p = ds_parse_i32(p, &id);
        *uid = id;
    }

    while (count < max_movies) {
        while (*p != '\0' && *p != '(') {
            p++;
        }
        if (*p != '(') {
            break;
        }
        p++;
        p = ds_parse_i32(p, &movie_ids[count]);
        while (*p != '\0' && *p != ',') p++;
        if (*p == ',') p++;
        p = ds_parse_flt(p, &scores[count]);
        while (*p != '\0' && *p != ')') p++;
        if (*p == ')') p++;
        count++;
    }

    *nb = count;
    return 1;
}
