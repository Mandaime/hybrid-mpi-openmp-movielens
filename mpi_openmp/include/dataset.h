/*
 * dataset.h -- Couche donnees compacte et en flux
 * -----------------------------------------------
 * Trois economies par rapport a method_CF.h :
 *
 * 1. struct Movie  -> struct MovieLite
 *    Original : int id, int release, float vote_avg, int vote_count,
 *               int Genres[25], int NbGenres, char Title[100]   = 124 o
 *    Ici      : 24 o (le titre n'est jamais utilise par le calcul ; les
 *               genres deviennent un masque de bits ; les 4 symboles sont
 *               precalcules une fois pour toutes).
 *    Gain : 3,4 Mo -> 0,55 Mo, et surtout suppression de
 *    SymbolOf_Genres() dans la boucle utilisateur (qui coutait
 *    NbUsers x NbMoviesWatched appels).
 *
 * 2. IndexOfMovie() : recherche lineaire O(NbMovies) remplacee par une
 *    table de hachage ouverte O(1).
 *
 * 3. Les utilisateurs ne sont plus tous charges en RAM :
 *    l'ancienne version allouait TheUsers[138500] (~112 Mo par rang).
 *    Ici chaque rang lit UNIQUEMENT sa tranche du fichier texte, en flux,
 *    par blocs de quelques centaines d'utilisateurs (~0,8 Mo).
 */
#ifndef DATASET_H
#define DATASET_H

#include <stdio.h>
#include <stdint.h>

#include "hmm_core.h"   /* HMM_MAX_WATCHED */
#include "symbols.h"

/* 24 octets exactement, alignement 4 : diffusable tel quel en MPI_BYTE. */
typedef struct MovieLite {
    int32_t  Movie_Id;
    float    Vote_average;
    int32_t  Vote_count;
    uint32_t GenreMask;      /* bit (g-1) pour le genre g          */
    int32_t  Release_date;
    uint8_t  Sym[NB_FEATURES_MAX];   /* symboles precalcules        */
} MovieLite;

typedef struct MovieTable {
    int32_t    NbMovies;
    int32_t    Cap;
    MovieLite *Movies;
    int32_t    HashCap;
    int32_t   *HashKey;      /* -1 = case libre */
    int32_t   *HashVal;      /* index dans Movies */
} MovieTable;

/* Analyseurs rapides d'entiers et de flottants (reutilises par arena.c). */
const char *ds_parse_i32(const char *p, int32_t *out);
const char *ds_parse_flt(const char *p, float *out);

int  movies_load(const char *path, int nb_clusters, int profile, MovieTable *t, int verbose);
int  movies_build_hash(MovieTable *t);
void movies_free(MovieTable *t);
int  movies_index_of(const MovieTable *t, int32_t movie_id);   /* -1 si absent */
void movies_write_vectors_csv(const MovieTable *t, const char *path);

/* ------------------------------------------------------------------ */
/*  Index de lignes (checkpoints) d'un fichier texte                  */
/* ------------------------------------------------------------------ */
typedef struct LineIndex {
    long *Offsets;      /* Offsets[k] = offset octet de la ligne k*Chunk */
    long  NbChunks;
    long  NbLines;
    long  Chunk;
} LineIndex;

int  line_index_build(const char *path, long chunk, LineIndex *idx, int verbose);
void line_index_free(LineIndex *idx);
long line_index_checkpoint(const LineIndex *idx, long line);

/* ------------------------------------------------------------------ */
/*  Lecteur sequentiel d'utilisateurs                                 */
/* ------------------------------------------------------------------ */
typedef struct SeqReader {
    FILE  *fp;
    char  *Buf;
    size_t Cap;
    size_t Len;
    size_t Pos;
    long   FileOffset;   /* offset octet du debut de Buf */
    long   LineNo;       /* numero de la prochaine ligne attendue */
    int    Eof;
} SeqReader;

int  seq_reader_open(SeqReader *r, const char *path, size_t buf_size);
void seq_reader_close(SeqReader *r);

/* Place le lecteur juste avant la ligne `skip_lines` a partir de
 * `byte_offset` (typiquement un checkpoint de LineIndex). */
int  seq_reader_seek(SeqReader *r, long byte_offset, long skip_lines);

/* Lit l'utilisateur suivant.
 *   1  : utilisateur lu
 *   0  : fin de fichier
 *  -1  : erreur de format
 * `nb` recoit le nombre de films (borne a max_movies). */
int  seq_reader_next(SeqReader *r, int32_t *uid,
                     int32_t *movie_ids, float *scores, int *nb,
                     int max_movies);

#endif /* DATASET_H */
