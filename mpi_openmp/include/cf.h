/*
 * cf.h -- Sous-systeme CF : caracterisation des FILMS par les profils
 *         sequentiels des utilisateurs qui les ont notes.
 * ---------------------------------------------------------------------
 * Reproduction fidele du sous-systeme CF de l'article (version 100K/1M,
 * method_CF.h) avec l'architecture de notre approche :
 *   - un serveur de donnees (OpenMP) construit une arene en memoire
 *     partagee : utilisateurs + sequences de films + observations ;
 *   - les rangs MPI se partagent les FILMS et entrainent quatre HMM par
 *     film (age, sexe, profession, code postal), puis projettent chaque
 *     modele en un vecteur.
 *
 * Discretisation (identique a l'article) :
 *   age          -> 7 symboles
 *   sexe         -> 2 symboles
 *   profession   -> 7 symboles (clusters de frequence)
 *   code postal  -> 4 symboles (groupes par premier caractere)
 * soit 7 + 2 + 7 + 4 = 20 valeurs par film : le fichier MovieVectors.csv.
 */
#ifndef CF_H
#define CF_H

#include <stdint.h>
#include <mpi.h>

#define CF_NB_FEATURES 4

/* Nombre de symboles par caracteristique CF (alphabet M). */
static const int CF_M[CF_NB_FEATURES] = {7, 2, 7, 4};

#define CF_MAX_USERS_WATCHING 100   /* MaxUsersWatching de method_CF.h */

/* Utilisateur (profils demographiques) */
typedef struct CfUser {
    int32_t AgeCode;        /* 1, 18, 25, 35, 45, 50, 56  */
    int32_t Occupation;     /* 0..20                      */
    char    Gender;         /* 'M' ou 'F'                 */
    char    ZipCode[8];
} CfUser;                   /* 20 octets */

/* En-tete d'un film : sa tranche d'observations */
typedef struct CfMovieHead {
    int32_t Movie_Id;
    int32_t Nb;             /* nombre d'utilisateurs retenus */
    int64_t Start;          /* index de la 1re observation */
} CfMovieHead;              /* 16 octets */

/* Une observation : un utilisateur (indice) et sa note */
typedef struct CfObs {
    int32_t UserIndex;
    float   Score;
} CfObs;                    /* 8 octets */

typedef struct CfHeader {
    uint32_t Magic;
    int32_t  NbMovies;
    int32_t  NbUsers;
    int64_t  ObsCount;
    int64_t  UsersOffset;
    int64_t  HeadsOffset;
    int64_t  ObsOffset;
    int64_t  TotalBytes;
    int32_t  ServerThreads;
    int32_t  Reserved;
} CfHeader;

typedef struct CfArena {
    const CfHeader    *Hdr;
    const CfUser      *Users;
    const CfMovieHead *Heads;
    const CfObs       *Obs;
    const void        *Base;
    size_t             Bytes;
} CfArena;

/*
 * Execution complete du sous-systeme CF (appelee par tous les rangs) :
 *   users_file            : users.data     ("id|sexe|age|profession|zip")
 *   ratings_movies_file   : ratings_movies.csv trie par (film, horodatage),
 *                           separateur ';'
 *   out_dir               : repertoire des sorties
 * Ecrit FeatureVectors_CF_1..4.dat et MovieVectors.csv (20 valeurs/film).
 * Renvoie 0 en cas de succes.
 */
int cf_run(const char *users_file, const char *ratings_movies_file,
           const char *out_dir, int max_users_watching, int max_iter,
           double epsilon, int criterion, int nb_threads, int fidelity,
           int rank, int size, MPI_Comm comm, int verbose);

#endif /* CF_H */
