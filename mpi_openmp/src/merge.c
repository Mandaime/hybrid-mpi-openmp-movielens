#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/types.h>

#include "merge.h"
#include "mem_probe.h"

typedef struct LineReader {
    FILE *fp;
    char *buf;
    size_t cap;
} LineReader;

static int line_reader_open(LineReader *r, const char *path)
{
    memset(r, 0, sizeof(*r));
    r->fp = fopen(path, "rt");
    if (r->fp == NULL) {
        fprintf(stderr, "merge: impossible d'ouvrir %s\n", path);
        return -1;
    }
    return 0;
}

static void line_reader_close(LineReader *r)
{
    if (r->fp != NULL) {
        fclose(r->fp);
    }
    free(r->buf);
    r->buf = NULL;
    r->cap = 0;
}

/* Lit la ligne suivante (sans le '\n'). NULL en fin de fichier. */
static char *line_reader_next(LineReader *r)
{
    ssize_t n = getline(&r->buf, &r->cap, r->fp);
    if (n <= 0) {
        return NULL;
    }
    while (n > 0 && (r->buf[n - 1] == '\n' || r->buf[n - 1] == '\r')) {
        r->buf[--n] = '\0';
    }
    return r->buf;
}

/*
 * Decoupe "uid,[v1,v2,...]" ; renvoie le nombre de valeurs ecrites dans
 * `vals` (au plus dim) et l'identifiant dans *uid.
 * Renvoie -1 si la ligne est mal formee.
 */
static int parse_vector_line(const char *line, int32_t *uid, float *vals, int dim)
{
    const char *p = line;
    long id = 0;
    int count = 0;

    while (*p == ' ') p++;
    if (*p < '0' || *p > '9') {
        return -1;
    }
    while (*p >= '0' && *p <= '9') {
        id = id * 10 + (*p - '0');
        p++;
    }
    *uid = (int32_t)id;

    while (*p != '\0' && *p != '[') {
        if (*p == ',') {
            p++;
            continue;
        }
        p++;
    }
    if (*p != '[') {
        return -1;
    }
    p++;

    while (*p != '\0' && *p != ']') {
        if (*p == ',' || *p == ' ') {
            p++;
            continue;
        }
        {
            char *end = NULL;
            double v = strtod(p, &end);
            if (end == p) {
                break;
            }
            if (count < dim) {
                vals[count] = (float)v;
            }
            count++;
            p = end;
        }
    }
    return count;
}

int merge_feature_vectors(const char **dat_files, int nb_files,
                          const char *csv_out, const char *bin_out,
                          int verbose)
{
    LineReader *readers = NULL;
    int32_t *ids = NULL;
    long nb_lines = 0;
    int dim = 0;
    int f;
    int rc = 0;

    if (nb_files < 1) {
        return -1;
    }

    readers = (LineReader *)mem_calloc((size_t)nb_files, sizeof(LineReader), "LineReaders");
    for (f = 0; f < nb_files; f++) {
        if (line_reader_open(&readers[f], dat_files[f]) != 0) {
            rc = -1;
            goto cleanup;
        }
    }

    /* ---------------- Passe 1 : comptage + collecte des identifiants ------ */
    for (;;) {
        int32_t uid_ref = -1;
        int nvals_total = 0;
        int eof = 0;

        for (f = 0; f < nb_files; f++) {
            char *line = line_reader_next(&readers[f]);
            int32_t uid = 0;
            float dummy[1];
            int nvals;

            if (line == NULL) {
                eof += 1;
                continue;
            }
            nvals = parse_vector_line(line, &uid, dummy, 0);
            if (nvals < 0) {
                fprintf(stderr, "merge: ligne mal formee dans %s\n", dat_files[f]);
                rc = -1;
                goto cleanup;
            }
            nvals_total += nvals;
            if (uid_ref < 0) {
                uid_ref = uid;
            } else if (uid != uid_ref) {
                fprintf(stderr,
                        "merge: incoherence d'identifiants (%d != %d) dans %s\n",
                        uid_ref, uid, dat_files[f]);
                rc = -1;
                goto cleanup;
            }
        }

        if (eof != 0) {
            if (eof != nb_files) {
                fprintf(stderr, "merge: les fichiers n'ont pas le meme nombre de lignes\n");
                rc = -1;
                goto cleanup;
            }
            break;
        }
        if (nb_lines % 4096 == 0) {
            long new_cap = (nb_lines == 0) ? 4096 : nb_lines * 2;
            int32_t *grown = (int32_t *)mem_calloc((size_t)new_cap, sizeof(int32_t), "merge_ids");
            if (ids != NULL) {
                memcpy(grown, ids, sizeof(int32_t) * (size_t)nb_lines);
                mem_free(ids, sizeof(int32_t) * (size_t)(nb_lines));
            }
            ids = grown;
        }
        ids[nb_lines] = uid_ref;
        nb_lines++;
        if (nvals_total > dim) {
            dim = nvals_total;
        }
    }

    if (nb_lines == 0 || dim <= 0) {
        fprintf(stderr, "merge: aucun vecteur a fusionner\n");
        rc = -1;
        goto cleanup;
    }

    if (verbose) {
        printf("  fusion de %d fichiers : %ld utilisateurs x %d valeurs\n",
               nb_files, nb_lines, dim);
    }

    /* ---------------- En-tete + identifiants (binaire) -------------------- */
    if (bin_out != NULL) {
        FILE *fb = fopen(bin_out, "wb");
        int32_t header[2];
        if (fb == NULL) {
            fprintf(stderr, "merge: impossible de creer %s\n", bin_out);
            rc = -1;
            goto cleanup;
        }
        header[0] = (int32_t)nb_lines;
        header[1] = (int32_t)dim;
        if (fwrite(header, sizeof(int32_t), 2, fb) != 2 ||
            fwrite(ids, sizeof(int32_t), (size_t)nb_lines, fb) != (size_t)nb_lines) {
            fprintf(stderr, "merge: ecriture impossible dans %s\n", bin_out);
            fclose(fb);
            rc = -1;
            goto cleanup;
        }
        fclose(fb);
    }

    /* ---------------- Passe 2 : valeurs ---------------------------------- */
    for (f = 0; f < nb_files; f++) {
        line_reader_close(&readers[f]);
        if (line_reader_open(&readers[f], dat_files[f]) != 0) {
            rc = -1;
            goto cleanup;
        }
    }

    {
        FILE *fcsv = NULL;
        FILE *fbin = NULL;
        float *row = (float *)mem_calloc((size_t)dim, sizeof(float), "merge_row");
        float *chunk_x = (float *)mem_calloc((size_t)4096 * (size_t)dim, sizeof(float),
                                            "merge_chunk_x");
        long in_chunk = 0;
        long written = 0;
        long idx = 0;

        if (csv_out != NULL) {
            fcsv = fopen(csv_out, "wt");
            if (fcsv == NULL) {
                fprintf(stderr, "merge: impossible de creer %s\n", csv_out);
                rc = -1;
            }
        }
        if (bin_out != NULL) {
            fbin = fopen(bin_out, "r+b");
            if (fbin == NULL) {
                fprintf(stderr, "merge: impossible de rouvrir %s\n", bin_out);
                rc = -1;
            } else {
                /* On se place juste apres l'en-tete et les identifiants. */
                if (fseek(fbin, (long)(8 + 4 * nb_lines), SEEK_SET) != 0) {
                    rc = -1;
                }
            }
        }

        for (idx = 0; idx < nb_lines && rc == 0; idx++) {
            int32_t uid = 0;
            int pos = 0;
            int first = 1;

            memset(row, 0, sizeof(float) * (size_t)dim);

            for (f = 0; f < nb_files; f++) {
                char *line = line_reader_next(&readers[f]);
                int32_t uid_f = 0;
                int nvals;

                if (line == NULL) {
                    fprintf(stderr, "merge: fichier %s trop court\n", dat_files[f]);
                    rc = -1;
                    break;
                }
                nvals = parse_vector_line(line, &uid_f, row + pos, dim - pos);
                if (nvals < 0) {
                    rc = -1;
                    break;
                }
                if (first) {
                    uid = uid_f;
                    first = 0;
                    if (fcsv != NULL) {
                        fprintf(fcsv, "%d", (int)uid);
                    }
                }
                if (fcsv != NULL) {
                    /* Reproduit exactement merge_vectors() : valeurs texte
                     * d'origine, dans l'ordre des fichiers. */
                    const char *q = line;
                    const char *start;
                    while (*q != '\0' && *q != '[') q++;
                    if (*q == '[') {
                        q++;
                    }
                    start = q;
                    while (*q != '\0' && *q != ']') q++;
                    if (q > start) {
                        fprintf(fcsv, ",%.*s", (int)(q - start), start);
                    }
                }
                pos += nvals;
                if (pos > dim) {
                    pos = dim;
                }
            }
            if (rc != 0) {
                break;
            }
            if (fcsv != NULL) {
                fprintf(fcsv, "\n");
            }

            memcpy(chunk_x + (size_t)in_chunk * (size_t)dim, row,
                   sizeof(float) * (size_t)dim);
            in_chunk++;

            if (in_chunk == 4096 || idx == nb_lines - 1) {
                if (fbin != NULL) {
                    /* Le binaire attend ids ET X separes : on ecrit donc les
                     * ids d'abord. Ils sont deja ecrits, on ne reecrit que X. */
                    if (fwrite(chunk_x, sizeof(float),
                               (size_t)in_chunk * (size_t)dim, fbin)
                        != (size_t)in_chunk * (size_t)dim) {
                        fprintf(stderr, "merge: ecriture binaire incomplete\n");
                        rc = -1;
                    }
                }
                in_chunk = 0;
            }
            written++;
        }

        if (fcsv != NULL) fclose(fcsv);
        if (fbin != NULL) fclose(fbin);
        mem_free(row, sizeof(float) * (size_t)dim);
        mem_free(chunk_x, (size_t)4096 * (size_t)dim * sizeof(float));

        if (verbose && rc == 0) {
            printf("  %ld vecteurs ecrits (%s, %s)\n", written,
                   csv_out ? csv_out : "-", bin_out ? bin_out : "-");
        }
    }

cleanup:
    if (readers != NULL) {
        for (f = 0; f < nb_files; f++) {
            line_reader_close(&readers[f]);
        }
        mem_free(readers, (size_t)nb_files * sizeof(LineReader));
    }
    if (ids != NULL) {
        mem_free(ids, sizeof(int32_t) * (size_t)(nb_lines > 0 ? nb_lines : 1));
    }
    return rc;
}
