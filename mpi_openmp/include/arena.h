/*
 * arena.h -- "Serveur de donnees" en memoire partagee
 * ---------------------------------------------------
 * Role tenu par OpenMP ici : plusieurs THREADS construisent en parallele une
 * structure de donnees unique, situee dans un segment de memoire PARTAGE que
 * tous les processus MPI viennent lire ensuite sans copie.
 *
 * Disposition du segment (une seule copie physique pour tous les rangs) :
 *
 *   +------------------+  offset 0
 *   | ArenaHeader      |
 *   +------------------+
 *   | MovieLite[nb_films]        (24 o : id, note, votes, masque de genres,
 *   |                             annee, 4 symboles precalcules)
 *   +------------------+
 *   | ArenaUser[nb_users]        (24 o : User_Id, Start, Nb)
 *   +------------------+
 *   | ArenaObs[total_obs]        (8 o : MovieIndex deja resolu + note)
 *   +------------------+
 *
 * Interet : les rangs MPI n'ont plus AUCUNE donnee metier en propre. Ils
 * lisent la table des films et la sequence de chaque utilisateur directement
 * dans l'arene, sans copie, sans analyse de texte, sans diffusion MPI.
 *
 * Interet memoire : l'ancienne version dupliquait TheUsers (106,7 Mo) dans
 * chaque rang (8 rangs = 854 Mo) ; ici la donnee complete tient en ~77 Mo,
 * une seule fois, quel que soit le nombre de rangs.
 */
#ifndef ARENA_H
#define ARENA_H

#include <stdint.h>
#include <stddef.h>

#include "dataset.h"     /* MovieLite */
#include "hmm_core.h"

#define ARENA_MAGIC    0x4D4C3241u    /* "ML2A" */
#define ARENA_VERSION  1u

/* Une observation : le film est DEJA resolu en indice de la table des films. */
typedef struct ArenaObs {
    int32_t MovieIndex;
    float   Score;
} ArenaObs;                            /* 8 octets */

/* Un utilisateur : sa tranche d'observations dans le tableau Obs. */
typedef struct ArenaUser {
    int64_t Start;                     /* index de la 1re observation      */
    int32_t Nb;                        /* nombre d'observations             */
    int32_t User_Id;                   /* identifiant d'origine             */
    int32_t NbDropped;                 /* films absents de movies.data      */
    int32_t Pad;
} ArenaUser;                           /* 24 octets */

typedef struct ArenaHeader {
    uint32_t Magic;
    uint32_t Version;
    int32_t  NbMovies;
    int32_t  NbUsers;
    int64_t  MoviesOffset;
    int64_t  UsersOffset;
    int64_t  ObsOffset;
    int64_t  ObsCount;
    int64_t  TotalBytes;
    int64_t  DroppedCount;
    int32_t  ServerThreads;            /* threads OpenMP du serveur          */
    int32_t  NbChunks;                 /* tranches de construction           */
} ArenaHeader;                         /* 88 octets */

/* Vue d'un processus sur l'arene (apres attachement). */
typedef struct Arena {
    const ArenaHeader *Hdr;
    const MovieLite   *Movies;
    const ArenaUser   *Users;
    const ArenaObs    *Obs;
    const void        *Base;
    size_t             Bytes;
} Arena;

/*
 * Construit l'arene (cote serveur, rang 0) :
 *   - lit movies.data -> table compacte + symboles precalcules ;
 *   - lit recent_users_seq.txt EN PARALLELE (nb_server_threads threads OpenMP) ;
 *   - ecrit le tout dans un segment partage nomme `shm_name`.
 * `movie_vectors_csv` (facultatif) recoit le fichier MovieVectors.csv.
 * Renvoie 0 en cas de succes.
 */
int  arena_build(const char *seq_path, const char *movies_path,
                 const char *movie_vectors_csv, int nb_clusters, int profile,
                 const char *shm_name, int nb_server_threads,
                 int max_movies, int verbose,
                 size_t *out_bytes, int *out_kind, int *out_chunks);

/* Attache une arene existante en lecture seule. */
int  arena_attach(Arena *a, const char *shm_name, size_t bytes);
void arena_detach(Arena *a);

/* Accesseurs */
static inline const ArenaObs *arena_obs_of(const Arena *a, const ArenaUser *u)
{
    return a->Obs + u->Start;
}

#endif /* ARENA_H */
