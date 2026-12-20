/*
 * main_hybride.c -- Architecture hybride : SERVEUR DE DONNEES OpenMP
 *                   + CALCULS MPI
 * ---------------------------------------------------------------------
 * Repartition des roles (point cle de cette approche) :
 *
 *   OpenMP  =  SERVEUR DE DONNEES
 *              Les threads OpenMP construisent, en parallele, UNE SEULE
 *              structure de donnees placee dans un segment de memoire
 *              PARTAGEE : table des films compacte + sequences de tous les
 *              utilisateurs (films deja resolus en indices) + index.
 *              La donnee existe donc UNE fois en RAM, quelle que soit la
 *              topologie, et tous les processus la voient sans copie.
 *
 *   MPI     =  CALCULS
 *              Les rangs MPI se partagent les UTILISATEURS ; chacun lit
 *              directement dans l'arene partagee (aucune copie, aucune
 *              diffusion de donnees, aucune analyse de texte) et entraine
 *              les HMM (Baum-Welch).
 *
 * Chaque rang ecrit ses resultats dans un fichier partiel ; le rang 0
 * concatene ensuite les parties (l'ordre des rangs etant l'ordre des
 * identifiants, aucune fusion n'est necessaire), puis construit en C
 * UserVectors.csv / UserVectors.bin.
 *
 * Un mode "flux" (--data-mode stream) reste disponible : chaque rang lit
 * uniquement sa tranche du fichier texte, sans arene partagee.
 *
 * Complement : a l'interieur d'un rang, --threads N parallelise aussi les
 * calculs par OpenMP (facultatif ; par defaut 1, les calculs etant faits par
 * MPI comme prevu).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <errno.h>
#include <unistd.h>

#include <mpi.h>
#include <omp.h>

#include "mem_probe.h"
#include "hmm_core.h"
#include "symbols.h"
#include "dataset.h"
#include "arena.h"
#include "cf.h"
#include "shm_store.h"
#include "merge.h"

typedef char assert_movielite_24[(sizeof(MovieLite) == 24) ? 1 : -1];
typedef char assert_arenaobs_8[(sizeof(ArenaObs) == 8) ? 1 : -1];

#define DATA_MODE_SHARED 0     /* serveur OpenMP + calcul MPI (defaut)    */
#define DATA_MODE_STREAM 1     /* chaque rang lit sa tranche du fichier   */

#define SHM_NAME_MAX 32

typedef struct Options {
    const char *movie_file;
    const char *seq_file;
    const char *out_dir;
    int    nb_features;
    int    nb_clusters;
    int    profile;
    int    fidelity;   /* arithmetique identique a hmm.h */
    int    max_iter;
    double epsilon;
    int    max_movies;
    int    criterion;
    int    data_mode;
    int    server_threads;     /* threads OpenMP du serveur de donnees     */
    int    nb_threads;         /* threads OpenMP du calcul dans un rang    */
    int    save_mc;
    int    save_hmm;
    int    keep_parts;
    int    write_feature_files;
    int    do_merge;
    long   chunk;
    size_t reader_buf;
    char   shm_name[SHM_NAME_MAX];
    int    run_cf;                 /* mode sous-systeme CF (vecteurs de films) */
    const char *users_file;
    const char *ratings_movies_file;
    int    max_watching;
    int    verbose;
} Options;

typedef struct ThreadCtx {
    HmmWork  Work;
    long double *FidA, *FidB, *FidA2, *FidB2;   /* version fidele */
    int32_t  States[HMM_MAX_WATCHED];
    int32_t  Midx[HMM_MAX_WATCHED];
    int32_t  Obs[HMM_MAX_WATCHED];
    double   Vect[NB_FEATURES_MAX][HMM_MAX_SYMBOLS];
    HmmLite  Lambda[NB_FEATURES_MAX];
    int      NbValid;
    long     NbUsers;
    long     NbSkipped;
    long     NbTrained;
    double   SumIter;
} ThreadCtx;

/* ================================================================== */
/*  Options                                                           */
/* ================================================================== */

static void options_default(Options *o)
{
    memset(o, 0, sizeof(*o));
    o->movie_file          = "movies.data";
    o->seq_file            = "recent_users_seq.txt";
    o->out_dir             = ".";
    o->nb_features         = 4;
    o->nb_clusters         = 6;
    o->profile             = DS_PROFILE_20M;
    o->fidelity            = 0;
    o->max_iter            = 50;
    o->epsilon             = 1e-10;
    o->max_movies          = HMM_MAX_WATCHED;
    o->criterion           = HMM_CRITERION_LEGACY;
    o->data_mode           = DATA_MODE_SHARED;
    o->server_threads      = omp_get_max_threads();
    o->nb_threads          = 1;
    o->save_mc             = 0;
    o->save_hmm            = 0;
    o->keep_parts          = 0;
    o->write_feature_files = 1;
    o->do_merge            = 1;
    o->chunk               = 4096;
    o->reader_buf          = 1u << 20;
    o->verbose             = 1;
    o->run_cf              = 0;
    o->users_file          = "users.data";
    o->ratings_movies_file = "ratings_movies.csv";
    o->max_watching        = 100;
    snprintf(o->shm_name, sizeof(o->shm_name), "%s", "/dsh_ml_arena");
}

static void usage(const char *prog)
{
    printf(
"Usage :\n"
"  %s [options]\n"
"\n"
"  Architecture (defaut) : OpenMP = serveur de donnees en MEMOIRE PARTAGEE,\n"
"                          MPI    = calculs (partition par utilisateurs).\n"
"\n"
"    --data-mode <m>       shared (defaut) | stream\n"
"                          shared : une seule copie des donnees, construite en\n"
"                                   parallele par les threads OpenMP et partagee\n"
"                                   par tous les rangs MPI\n"
"                          stream : chaque rang lit sa tranche du fichier\n"
"    --server-threads <n>  threads OpenMP du serveur de donnees (defaut : tous)\n"
"    --threads <n>         threads OpenMP pour les calculs d'un rang (defaut 1)\n"
"    --shm-name <s>        nom du segment partage (defaut /dsh_ml_arena)\n"
"\n"
"  Donnees et algorithme :\n"
"    --movies <f>          fichier des films      (defaut movies.data)\n"
"    --sequences <f>       sequences utilisateurs (defaut recent_users_seq.txt)\n"
"    --outdir <d>          repertoire de sortie   (defaut .)\n"
"    --features <1-4>      nombre de caracteristiques HMM (defaut 4)\n"
"    --clusters <n>        clusters de genres     (defaut 6)\n"
"    --max-iter <n>        iterations Baum-Welch  (defaut 50)\n"
"    --epsilon <x>         seuil de convergence   (defaut 1e-10)\n"
"    --criterion <m>       legacy (defaut) | log\n"
"    --max-movies <n>      Tmax, longueur max de sequence (defaut 100)\n"
"    --chunk <n>           utilisateurs par paquet de calcul (defaut 4096)\n"
"    --save-mc <0|1>       ecrit les chaines de Markov (defaut 0)\n"
"    --save-hmm <n>        ecrit les HMM des n premiers utilisateurs\n"
"    --keep-parts <0|1>    conserve les fichiers partiels (defaut 0)\n"
"    --feature-files <0|1> ecrit FeatureVectors_CB_*.dat (defaut 1)\n"
"    --merge <0|1>         construit UserVectors.csv/.bin en C (defaut 1)\n"
"    --quiet               moins de messages\n"
"\n"
"Compatibilite avec la ligne de commande d'origine :\n"
"  %s Tmax MaxIterations SaveHMMs movies.data recent_users_seq.txt NbFeatures\n",
    prog, prog);
}

static int options_parse(int argc, char **argv, Options *o, int *exit_now)
{
    int i;
    *exit_now = 0;

    if (argc >= 2 && argv[1][0] >= '0' && argv[1][0] <= '9') {
        if (argc < 7) {
            usage(argv[0]);
            *exit_now = 1;
            return -1;
        }
        o->max_movies  = atoi(argv[1]);
        o->max_iter    = atoi(argv[2]);
        o->save_hmm    = atoi(argv[3]) ? (1 << 30) : 0;
        o->movie_file  = argv[4];
        o->seq_file    = argv[5];
        o->nb_features = atoi(argv[6]);
        if (o->max_movies < 2 || o->max_movies > HMM_MAX_WATCHED) {
            o->max_movies = HMM_MAX_WATCHED;
        }
    } else {
        for (i = 1; i < argc; i++) {
            const char *a = argv[i];
            const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define NEED() do { if (v == NULL) { fprintf(stderr, "%s attend une valeur\n", a); *exit_now = 1; return -1; } } while (0)
            if (strcmp(a, "--movies") == 0)        { NEED(); o->movie_file = v; i++; }
            else if (strcmp(a, "--sequences") == 0){ NEED(); o->seq_file = v; i++; }
            else if (strcmp(a, "--outdir") == 0)   { NEED(); o->out_dir = v; i++; }
            else if (strcmp(a, "--features") == 0) { NEED(); o->nb_features = atoi(v); i++; }
            else if (strcmp(a, "--clusters") == 0) { NEED(); o->nb_clusters = atoi(v); i++; }
            else if (strcmp(a, "--profile") == 0){
                NEED();
                if (strncmp(v, "1m", 2) == 0)      o->profile = DS_PROFILE_1M;
                else if (strncmp(v, "20m", 3) == 0) o->profile = DS_PROFILE_20M;
                else o->profile = atoi(v) ? DS_PROFILE_1M : DS_PROFILE_20M;
                i++;
            }
            else if (strcmp(a, "--max-iter") == 0) { NEED(); o->max_iter = atoi(v); i++; }
            else if (strcmp(a, "--epsilon") == 0)  { NEED(); o->epsilon = atof(v); i++; }
            else if (strcmp(a, "--max-movies") == 0){ NEED(); o->max_movies = atoi(v); i++; }
            else if (strcmp(a, "--threads") == 0)  { NEED(); o->nb_threads = atoi(v); i++; }
            else if (strcmp(a, "--server-threads") == 0){ NEED(); o->server_threads = atoi(v); i++; }
            else if (strcmp(a, "--shm-name") == 0){
                NEED();
                snprintf(o->shm_name, sizeof(o->shm_name), "%s", v);
                i++;
            }
            else if (strcmp(a, "--data-mode") == 0){
                NEED();
                if (strcmp(v, "stream") == 0)      o->data_mode = DATA_MODE_STREAM;
                else if (strcmp(v, "shared") == 0) o->data_mode = DATA_MODE_SHARED;
                else { fprintf(stderr, "--data-mode : shared ou stream\n"); *exit_now = 1; return -1; }
                i++;
            }
            else if (strcmp(a, "--chunk") == 0)    { NEED(); o->chunk = atol(v); i++; }
            else if (strcmp(a, "--save-mc") == 0)  { NEED(); o->save_mc = atoi(v); i++; }
            else if (strcmp(a, "--save-hmm") == 0) { NEED(); o->save_hmm = atoi(v); i++; }
            else if (strcmp(a, "--keep-parts") == 0){ NEED(); o->keep_parts = atoi(v); i++; }
            else if (strcmp(a, "--feature-files") == 0){ NEED(); o->write_feature_files = atoi(v); i++; }
            else if (strcmp(a, "--merge") == 0)    { NEED(); o->do_merge = atoi(v); i++; }
            else if (strcmp(a, "--criterion") == 0){
                NEED();
                if (strcmp(v, "log") == 0)         o->criterion = HMM_CRITERION_LOG;
                else if (strcmp(v, "legacy") == 0) o->criterion = HMM_CRITERION_LEGACY;
                else o->criterion = atoi(v) ? HMM_CRITERION_LEGACY : HMM_CRITERION_LOG;
                i++;
            }
            else if (strcmp(a, "--fidelity") == 0) { o->fidelity = 1; }
            else if (strcmp(a, "--cf") == 0)       { o->run_cf = 1; }
            else if (strcmp(a, "--users") == 0)    { NEED(); o->users_file = v; i++; }
            else if (strcmp(a, "--ratings-movies") == 0){ NEED(); o->ratings_movies_file = v; i++; }
            else if (strcmp(a, "--max-watching") == 0){ NEED(); o->max_watching = atoi(v); i++; }
            else if (strcmp(a, "--quiet") == 0)    { o->verbose = 0; }
            else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) { usage(argv[0]); *exit_now = 1; return -1; }
            else {
                fprintf(stderr, "Option inconnue : %s\n", a);
                usage(argv[0]);
                *exit_now = 1;
                return -1;
            }
#undef NEED
        }
    }

    if (o->nb_features < 1) o->nb_features = 1;
    if (o->nb_features > NB_FEATURES_MAX) o->nb_features = NB_FEATURES_MAX;
    if (o->max_movies < 2 || o->max_movies > HMM_MAX_WATCHED) o->max_movies = HMM_MAX_WATCHED;
    if (o->nb_threads < 1) o->nb_threads = 1;
    if (o->server_threads < 1) o->server_threads = 1;
    if (o->chunk < 1) o->chunk = 1;
    return 0;
}

/* ================================================================== */
/*  Calcul : chaine de Markov puis un HMM par caracteristique         */
/* ================================================================== */

/*
 * `movies` = table des films vue par le rang (arene partagee, ou copie locale
 * en mode flux) ; `c->Midx[t]` contient deja l'INDICE du film.
 */
static void run_features(ThreadCtx *c, const Options *o, const MovieLite *movies)
{
    int t, f;

    for (f = 0; f < o->nb_features; f++) {
        /* alphabet : genres = 2^(nb clusters) - 1, autres = 10 */
        const int M = (f == 3) ? ((1 << o->nb_clusters) - 1) : 10;

        for (t = 0; t < c->NbValid; t++) {
            int s = (int)movies[c->Midx[t]].Sym[f] - 1;
            if (s < 0) s = 0;
            if (s >= M) s = M - 1;
            c->Obs[t] = s;
        }

        hmm_init_from_sequence_m(&c->Lambda[f], M, c->States, c->Obs, c->NbValid);

        if (c->NbValid >= 2) {
            HmmLite trained;
            if (o->fidelity) {
                c->SumIter += (double)hmm_baum_welch_fidelity(
                    &c->Lambda[f], c->Obs, c->NbValid, o->epsilon, o->max_iter,
                    c->FidA, c->FidB, c->FidA2, c->FidB2, &trained);
            } else {
                c->SumIter += (double)hmm_baum_welch(&c->Lambda[f], c->Obs, c->NbValid,
                                                    o->epsilon, o->max_iter,
                                                    o->criterion,
                                                    &c->Work, &trained, NULL);
            }
            c->NbTrained++;
            hmm_copy(&c->Lambda[f], &trained);
        }
        /* Sinon : initialisation conservee (comme CopyHMM de l'original). */

        hmm_vector(&c->Lambda[f], c->Vect[f]);
    }
    c->NbUsers++;
}

/* Mode partage : les observations viennent de l'arene (indices deja resolus). */
static void prepare_from_arena(ThreadCtx *c, const Options *o,
                               const Arena *ar, const ArenaUser *au)
{
    const ArenaObs *obs = arena_obs_of(ar, au);
    int t, nvalid = 0;

    for (t = 0; t < au->Nb; t++) {
        if (nvalid >= o->max_movies) {
            break;
        }
        c->States[nvalid] = state_of(obs[t].Score) - 1;
        c->Midx[nvalid]   = obs[t].MovieIndex;
        nvalid++;
    }
    c->NbValid = nvalid;
    c->NbSkipped += au->NbDropped;
}

/* Mode flux : les observations viennent du fichier texte. */
static void prepare_from_text(ThreadCtx *c, const Options *o,
                              const MovieTable *mt,
                              const int32_t *ids, const float *scores, int nb)
{
    int t, nvalid = 0;

    for (t = 0; t < nb; t++) {
        int idx;
        if (nvalid >= o->max_movies) {
            break;
        }
        idx = movies_index_of(mt, ids[t]);
        if (idx < 0) {
            c->NbSkipped++;
            continue;
        }
        c->States[nvalid] = state_of(scores[t]) - 1;
        c->Midx[nvalid]   = idx;
        nvalid++;
    }
    c->NbValid = nvalid;
}

static void write_user(const ThreadCtx *c, const Options *o, const MovieLite *movies,
                       int32_t uid, FILE *feat_out[], FILE *mc_out[], FILE *hmm_out[])
{
    int f, k;

    for (f = 0; f < o->nb_features; f++) {
        const int M = (f == 3) ? ((1 << o->nb_clusters) - 1) : 10;

        if (feat_out[f] != NULL) {
            FILE *g = feat_out[f];
            fprintf(g, "%d,[", (int)uid);
            for (k = 0; k < M; k++) {
                if (k > 0) {
                    fputc(',', g);
                }
                fprintf(g, "%g", c->Vect[f][k]);
            }
            fputs("]\n", g);
        }

        if (mc_out[f] != NULL) {
            FILE *g = mc_out[f];
            fprintf(g, "delta(u_%d,%d):\t", (int)uid, f + 1);
            for (k = 0; k < c->NbValid; k++) {
                fprintf(g, "(%d,%d)", (int)c->States[k] + 1,
                        (int)movies[c->Midx[k]].Sym[f]);
            }
            fputc('\n', g);
        }

        if (hmm_out[f] != NULL && o->save_hmm > 0 && uid > 0 && uid <= o->save_hmm) {
            FILE *g = hmm_out[f];
            const HmmLite *l = &c->Lambda[f];
            int i, j;
            fprintf(g, "user %d feature %d : %d etats, %d symboles\n",
                    (int)uid, f + 1, l->N, l->M);
            fputs("A", g);
            for (i = 0; i < l->N; i++) {
                for (j = 0; j < l->N; j++) {
                    fprintf(g, " %g", l->A[i][j]);
                }
            }
            fputs("\nB", g);
            for (i = 0; i < l->N; i++) {
                for (j = 0; j < l->M; j++) {
                    fprintf(g, " %g", l->B[i][j]);
                }
            }
            fputs("\nPi", g);
            for (i = 0; i < l->N; i++) {
                fprintf(g, " %g", l->Pi[i]);
            }
            fputs("\nPhi", g);
            for (i = 0; i < l->N; i++) {
                fprintf(g, " %g", l->Phi[i]);
            }
            fputs("\nv", g);
            for (k = 0; k < l->M; k++) {
                fprintf(g, " %g", c->Vect[f][k]);
            }
            fputs("\n\n", g);
        }
    }
}

/* ================================================================== */
/*  Utilitaires fichiers                                              */
/* ================================================================== */

static int make_dir(const char *path)
{
    char tmp[4096];
    char *p;

    if (path == NULL || path[0] == '\0' || strcmp(path, ".") == 0) {
        return 0;
    }
    if (mkdir(path, 0777) == 0 || errno == EEXIST) {
        return 0;
    }
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (p = tmp + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0777);
            *p = '/';
        }
    }
    if (mkdir(tmp, 0777) == 0 || errno == EEXIST) {
        return 0;
    }
    fprintf(stderr, "Impossible de creer le repertoire %s\n", path);
    return -1;
}

static FILE *open_out(const char *path)
{
    FILE *f = fopen(path, "wt");
    if (f == NULL) {
        fprintf(stderr, "Impossible de creer %s\n", path);
        return NULL;
    }
    setvbuf(f, NULL, _IOFBF, 1u << 20);
    return f;
}

static int concat_files(const char **inputs, int nb_inputs, const char *output)
{
    FILE *g = fopen(output, "wb");
    char *buf;
    int i;

    if (g == NULL) {
        fprintf(stderr, "Impossible de creer %s\n", output);
        return -1;
    }
    buf = (char *)malloc(4u << 20);
    if (buf == NULL) {
        fclose(g);
        return -1;
    }
    for (i = 0; i < nb_inputs; i++) {
        FILE *f = fopen(inputs[i], "rb");
        size_t n;
        if (f == NULL) {
            fprintf(stderr, "Partie manquante : %s\n", inputs[i]);
            free(buf);
            fclose(g);
            return -1;
        }
        while ((n = fread(buf, 1, 4u << 20, f)) > 0) {
            if (fwrite(buf, 1, n, g) != n) {
                fprintf(stderr, "Ecriture impossible dans %s\n", output);
                fclose(f);
                free(buf);
                fclose(g);
                return -1;
            }
        }
        fclose(f);
    }
    free(buf);
    fclose(g);
    return 0;
}

/* ================================================================== */
/*  Programme principal                                               */
/* ================================================================== */

int main(int argc, char **argv)
{
    int rank, size, provided;
    Options o;
    MovieTable mt;
    Arena ar;
    ThreadCtx *ctx = NULL;
    int nb_calc_threads = 1;
    int i, f;
    int exit_now = 0;
    int use_arena = 0;
    long total_users = 0, my_start = 0, my_end = 0;
    long stream_offset = 0, stream_skip = 0;
    long local_users = 0, local_skipped = 0, local_trained = 0;
    double local_iters = 0.0;
    double t_prog_start, t_phase;
    double t_serveur = 0.0, t_attach = 0.0, t_compute = 0.0, t_merge = 0.0;
    double rss_compute_peak = 0.0;
    size_t arena_bytes = 0;
    int arena_kind = 0, arena_chunks = 0;
    char path[4096];
    char parts_dir[4096];
    FILE *feat_out[NB_FEATURES_MAX];
    FILE *mc_out[NB_FEATURES_MAX];
    FILE *hmm_out[NB_FEATURES_MAX];

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    mem_tracker_init();

    options_default(&o);
    if (options_parse(argc, argv, &o, &exit_now) != 0) {
        MPI_Finalize();
        return exit_now ? 0 : 2;
    }

    nb_calc_threads = o.nb_threads;
    memset(&mt, 0, sizeof(mt));
    memset(&ar, 0, sizeof(ar));
    for (f = 0; f < NB_FEATURES_MAX; f++) {
        feat_out[f] = NULL;
        mc_out[f] = NULL;
        hmm_out[f] = NULL;
    }

    t_prog_start = MPI_Wtime();

    if (rank == 0 && o.verbose) {
        printf("================================================================\n");
        printf(" Pipeline hybride : serveur de donnees OpenMP + calculs MPI\n");
        printf("================================================================\n");
        printf("  rangs MPI (calculs)        : %d\n", size);
        printf("  threads par rang (calcul)  : %d\n", nb_calc_threads);
        if (o.data_mode == DATA_MODE_SHARED) {
            printf("  serveur de donnees         : OpenMP, %d threads, memoire partagee\n",
                   o.server_threads);
        } else {
            printf("  serveur de donnees         : aucun (mode flux, lecture par tranche)\n");
        }
        printf("  caracteristiques           : %d\n", o.nb_features);
        printf("  Tmax                       : %d films\n", o.max_movies);
        printf("  Baum-Welch                 : %d iterations max, epsilon = %g, critere = %s\n",
               o.max_iter, o.epsilon,
               (o.criterion == HMM_CRITERION_LEGACY) ? "legacy (variation absolue P)"
                                                     : "log-vraisemblance");
        printf("  films                      : %s\n", o.movie_file);
        printf("  sequences                  : %s\n", o.seq_file);
        printf("  sortie                     : %s\n", o.out_dir);
        fflush(stdout);
    }

    make_dir(o.out_dir);

    /* ================================================================ */
    /*  MODE CF : caracterisation des FILMS par profils d'utilisateurs   */
    /* ================================================================ */
    if (o.run_cf) {
        int rc;
        if (rank == 0 && o.verbose) {
            printf("\n=== Sous-systeme CF : vecteurs de films ===\n");
            printf("  utilisateurs : %s\n  notes        : %s\n  sortie       : %s\n",
                   o.users_file, o.ratings_movies_file, o.out_dir);
            fflush(stdout);
        }
        rc = cf_run(o.users_file, o.ratings_movies_file, o.out_dir,
                    o.max_watching, o.max_iter, o.epsilon, o.criterion,
                    o.server_threads, o.fidelity, rank, size, MPI_COMM_WORLD,
                    o.verbose);
        MPI_Finalize();
        return (rc == 0) ? 0 : 12;
    }

    /* ================================================================ */
    /*  PHASE 1 : SERVEUR DE DONNEES (OpenMP) ou index de flux           */
    /* ================================================================ */
    t_phase = MPI_Wtime();

    if (o.data_mode == DATA_MODE_SHARED) {
        use_arena = 1;

        if (rank == 0) {
            char mvcsv[4096];
            int rc;
            if (o.verbose) {
                printf("\n[1/5] Serveur de donnees : construction PARALLELE (OpenMP)\n");
                printf("      d'une arene unique en memoire partagee\n");
            }
            snprintf(mvcsv, sizeof(mvcsv), "%s/MovieVectors.csv", o.out_dir);
            rc = arena_build(o.seq_file, o.movie_file, mvcsv, o.nb_clusters, o.profile,
                             o.shm_name, o.server_threads, o.max_movies, o.verbose,
                             &arena_bytes, &arena_kind, &arena_chunks);
            if (rc != 0) {
                fprintf(stderr, "Echec de la construction du serveur de donnees\n");
                MPI_Abort(MPI_COMM_WORLD, 10);
                return 10;
            }
        }

        {
            long long bytes_ll = (long long)arena_bytes;
            MPI_Bcast(&bytes_ll, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
            MPI_Bcast(&arena_kind, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(o.shm_name, SHM_NAME_MAX, MPI_CHAR, 0, MPI_COMM_WORLD);
            arena_bytes = (size_t)bytes_ll;
        }
        t_serveur = MPI_Wtime() - t_phase;

        /* Chaque rang (y compris le 0) attache l'arene en LECTURE SEULE */
        t_phase = MPI_Wtime();
        if (arena_attach(&ar, o.shm_name, arena_bytes) != 0) {
            fprintf(stderr, "rang %d : attachement de l'arene impossible\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 11);
            return 11;
        }
        t_attach = MPI_Wtime() - t_phase;

        total_users = (long)ar.Hdr->NbUsers;
        my_start = (long)rank * total_users / (long)size;
        my_end   = (long)(rank + 1) * total_users / (long)size;
    } else {
        /* ---------------- Mode flux (sans arene partagee) ------------ */
        if (rank == 0) {
            if (o.verbose) {
                printf("\n[1/5] Table des films (mode flux, sans arene partagee)\n");
            }
            if (movies_load(o.movie_file, o.nb_clusters, o.profile, &mt, o.verbose) <= 0) {
                fprintf(stderr, "Aucun film lu dans %s\n", o.movie_file);
                MPI_Abort(MPI_COMM_WORLD, 3);
                return 3;
            }
            snprintf(path, sizeof(path), "%s/MovieVectors.csv", o.out_dir);
            movies_write_vectors_csv(&mt, path);
        }
        {
            int32_t nb_movies = (rank == 0) ? mt.NbMovies : 0;
            size_t movie_bytes;
            MPI_Bcast(&nb_movies, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (nb_movies <= 0) {
                MPI_Abort(MPI_COMM_WORLD, 3);
                return 3;
            }
            movie_bytes = sizeof(MovieLite) * (size_t)nb_movies;
            if (rank != 0) {
                mt.NbMovies = nb_movies;
                mt.Cap = nb_movies;
                mt.Movies = (MovieLite *)mem_alloc(movie_bytes, "Movies");
            }
            MPI_Bcast(mt.Movies, (int)movie_bytes, MPI_BYTE, 0, MPI_COMM_WORLD);
            if (rank != 0) {
                movies_build_hash(&mt);
            }
        }
        t_serveur = MPI_Wtime() - t_phase;

        t_phase = MPI_Wtime();
        {
            LineIndex idx;
            long *offsets = NULL, *skips = NULL;
            if (rank == 0) {
                if (line_index_build(o.seq_file, 2048, &idx, o.verbose) != 0) {
                    MPI_Abort(MPI_COMM_WORLD, 4);
                    return 4;
                }
                total_users = idx.NbLines;
                offsets = (long *)malloc(sizeof(long) * (size_t)size);
                skips   = (long *)malloc(sizeof(long) * (size_t)size);
                for (i = 0; i < size; i++) {
                    long s = (long)i * total_users / (long)size;
                    long cp = s / idx.Chunk;
                    if (cp >= idx.NbChunks) {
                        cp = idx.NbChunks - 1;
                    }
                    offsets[i] = idx.Offsets[cp];
                    skips[i]   = s - cp * idx.Chunk;
                }
                line_index_free(&idx);
            }
            MPI_Bcast(&total_users, 1, MPI_LONG, 0, MPI_COMM_WORLD);
            if (rank != 0) {
                offsets = (long *)malloc(sizeof(long) * (size_t)size);
                skips   = (long *)malloc(sizeof(long) * (size_t)size);
            }
            MPI_Bcast(offsets, size, MPI_LONG, 0, MPI_COMM_WORLD);
            MPI_Bcast(skips, size, MPI_LONG, 0, MPI_COMM_WORLD);

            my_start = (long)rank * total_users / (long)size;
            my_end   = (long)(rank + 1) * total_users / (long)size;
            stream_offset = offsets[rank];
            stream_skip   = skips[rank];
            free(offsets);
            free(skips);
        }
        t_attach = MPI_Wtime() - t_phase;
    }

    if (rank == 0 && o.verbose) {
        printf("\n[2/5] Repartition MPI des calculs (%ld utilisateurs au total)\n",
               total_users);
    }
    if (o.verbose) {
        printf("  rang %2d/%2d : utilisateurs %ld a %ld  (%ld a traiter)\n",
               rank, size, my_start + 1, my_end, my_end - my_start);
        fflush(stdout);
    }

    /* ================================================================ */
    /*  PHASE 2 : CALCULS (MPI)                                          */
    /* ================================================================ */
    t_phase = MPI_Wtime();

    snprintf(parts_dir, sizeof(parts_dir), "%s/parts", o.out_dir);
    if (make_dir(parts_dir) != 0) {
        MPI_Abort(MPI_COMM_WORLD, 6);
        return 6;
    }

    for (f = 0; f < o.nb_features; f++) {
        if (o.write_feature_files) {
            snprintf(path, sizeof(path), "%s/FeatureVectors_CB_%d.part%d.dat",
                     parts_dir, f + 1, rank);
            feat_out[f] = open_out(path);
        }
        if (o.save_mc) {
            snprintf(path, sizeof(path), "%s/MCsFile_CB_%d.part%d.txt",
                     parts_dir, f + 1, rank);
            mc_out[f] = open_out(path);
        }
        if (o.save_hmm > 0) {
            snprintf(path, sizeof(path), "%s/HMM_user_feature%d.part%d.dat",
                     parts_dir, f + 1, rank);
            hmm_out[f] = open_out(path);
        }
    }

    ctx = (ThreadCtx *)mem_calloc((size_t)nb_calc_threads, sizeof(ThreadCtx), "ThreadCtx");
    for (i = 0; i < nb_calc_threads; i++) {
        hmm_work_init(&ctx[i].Work, o.max_movies);
        if (o.fidelity) {
            size_t sz = sizeof(long double) * (size_t)o.max_movies * HMM_MAX_STATES;
            ctx[i].FidA  = (long double *)mem_alloc(sz, "FidA");
            ctx[i].FidB  = (long double *)mem_alloc(sz, "FidB");
            ctx[i].FidA2 = (long double *)mem_alloc(sz, "FidA2");
            ctx[i].FidB2 = (long double *)mem_alloc(sz, "FidB2");
        }
    }

    if (rank == 0 && o.verbose) {
        printf("\n[3/5] Apprentissage des HMM par les rangs MPI\n");
    }
    fflush(stdout);

    if (use_arena) {
        /* ---- calculs sur les donnees de l'arene partagee ------------- */
        const MovieLite *movies = ar.Movies;
        long base;

        for (base = my_start; base < my_end; base += o.chunk) {
            long hi = base + o.chunk;
            long u;

            if (hi > my_end) {
                hi = my_end;
            }
#pragma omp parallel for ordered schedule(dynamic, 4) num_threads(nb_calc_threads)
            for (u = base; u < hi; u++) {
                ThreadCtx *c = &ctx[omp_get_thread_num()];
                const ArenaUser *au = &ar.Users[u];

                prepare_from_arena(c, &o, &ar, au);
                run_features(c, &o, movies);
#pragma omp ordered
                {
                    write_user(c, &o, movies, au->User_Id, feat_out, mc_out, hmm_out);
                }
            }
        }
    } else {
        /* ---- calculs en flux depuis le fichier texte ----------------- */
        long cap = (o.chunk < (my_end - my_start)) ? o.chunk : (my_end - my_start);
        int32_t *b_uid = NULL, *b_nb = NULL, *b_ids = NULL;
        float *b_scores = NULL;
        SeqReader reader;
        long done = 0;

        if (cap < 1) {
            cap = 1;
        }
        b_uid    = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)cap, "BufUid");
        b_nb     = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)cap, "BufNb");
        b_ids    = (int32_t *)mem_alloc(sizeof(int32_t) * (size_t)cap * (size_t)o.max_movies, "BufIds");
        b_scores = (float *)mem_alloc(sizeof(float) * (size_t)cap * (size_t)o.max_movies, "BufScores");

        if (seq_reader_open(&reader, o.seq_file, o.reader_buf) != 0 ||
            seq_reader_seek(&reader, stream_offset, stream_skip) != 0) {
            fprintf(stderr, "rang %d : lecture impossible de %s\n", rank, o.seq_file);
            MPI_Abort(MPI_COMM_WORLD, 8);
            return 8;
        }

        while (done < (my_end - my_start)) {
            long want = (my_end - my_start) - done;
            int to_read = (int)((want < cap) ? want : cap);
            int nread = 0;

            while (nread < to_read) {
                int nb = 0;
                int status = seq_reader_next(&reader,
                                             &b_uid[nread],
                                             b_ids + (size_t)nread * (size_t)o.max_movies,
                                             b_scores + (size_t)nread * (size_t)o.max_movies,
                                             &nb, o.max_movies);
                if (status <= 0) {
                    break;
                }
                b_nb[nread] = nb;
                nread++;
            }
            if (nread == 0) {
                break;
            }
            {
                int idx;
#pragma omp parallel for ordered schedule(dynamic, 4) num_threads(nb_calc_threads)
                for (idx = 0; idx < nread; idx++) {
                    ThreadCtx *c = &ctx[omp_get_thread_num()];
                    prepare_from_text(c, &o, &mt,
                                      b_ids + (size_t)idx * (size_t)o.max_movies,
                                      b_scores + (size_t)idx * (size_t)o.max_movies,
                                      b_nb[idx]);
                    run_features(c, &o, mt.Movies);
#pragma omp ordered
                    {
                        write_user(c, &o, mt.Movies, b_uid[idx], feat_out, mc_out, hmm_out);
                    }
                }
            }
            done += nread;
        }

        seq_reader_close(&reader);
        mem_free(b_uid, sizeof(int32_t) * (size_t)cap);
        mem_free(b_nb, sizeof(int32_t) * (size_t)cap);
        mem_free(b_ids, sizeof(int32_t) * (size_t)cap * (size_t)o.max_movies);
        mem_free(b_scores, sizeof(float) * (size_t)cap * (size_t)o.max_movies);
    }

    for (f = 0; f < o.nb_features; f++) {
        if (feat_out[f] != NULL) fclose(feat_out[f]);
        if (mc_out[f] != NULL) fclose(mc_out[f]);
        if (hmm_out[f] != NULL) fclose(hmm_out[f]);
    }

    for (i = 0; i < nb_calc_threads; i++) {
        local_users   += ctx[i].NbUsers;
        local_skipped += ctx[i].NbSkipped;
        local_trained += ctx[i].NbTrained;
        local_iters   += ctx[i].SumIter;
        hmm_work_free(&ctx[i].Work);
        if (ctx[i].FidA) {
            size_t sz = sizeof(long double) * (size_t)o.max_movies * HMM_MAX_STATES;
            mem_free(ctx[i].FidA, sz);  mem_free(ctx[i].FidB, sz);
            mem_free(ctx[i].FidA2, sz); mem_free(ctx[i].FidB2, sz);
        }
    }
    mem_free(ctx, (size_t)nb_calc_threads * sizeof(ThreadCtx));
    t_compute = MPI_Wtime() - t_phase;

    /* ================================================================ */
    /*  PHASE 3 : bilan et empreinte memoire                            */
    /* ================================================================ */
    {
        long g_users = 0, g_skipped = 0, g_trained = 0;
        double g_iters = 0.0;
        double local_rss = (double)mem_rss_peak();
        double local_heap = (double)mem_heap_peak();
        double max_rss = 0.0, max_heap = 0.0, sum_rss = 0.0;
        double *all_rss = NULL;
        double *all_heap = NULL;

        rss_compute_peak = local_rss;

        MPI_Reduce(&local_users, &g_users, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_skipped, &g_skipped, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_trained, &g_trained, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_iters, &g_iters, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_rss, &max_rss, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_heap, &max_heap, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_rss, &sum_rss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            all_rss = (double *)malloc(sizeof(double) * (size_t)size);
            all_heap = (double *)malloc(sizeof(double) * (size_t)size);
        }
        MPI_Gather(&local_rss, 1, MPI_DOUBLE, all_rss, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&local_heap, 1, MPI_DOUBLE, all_heap, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0 && o.verbose) {
            printf("\n[4/5] Bilan du calcul\n");
            printf("  utilisateurs traites   : %ld\n", g_users);
            printf("  observations ecartees  : %ld (films absents)\n", g_skipped);
            printf("  HMM entraines          : %ld\n", g_trained);
            if (g_trained > 0) {
                printf("  iterations moyennes    : %.2f par HMM\n", g_iters / (double)g_trained);
            }
            printf("  temps serveur (OpenMP) : %6.2f s\n", t_serveur);
            printf("  temps attachement      : %6.2f s\n", t_attach);
            printf("  temps calcul (MPI)     : %6.2f s\n", t_compute);
            printf("  temps total hors fusion: %6.2f s\n", MPI_Wtime() - t_prog_start);
            printf("\n  Empreinte memoire :\n");
            if (use_arena) {
                printf("    arene partagee       : %10s  (UNE seule copie pour les %d rangs,\n",
                       mem_human((double)arena_bytes), size);
                printf("                                        %s, %d tranches de construction)\n",
                       (arena_kind == SHM_KIND_POSIX) ? "shm_open" : "fichier mappe",
                       arena_chunks);
            }
            for (i = 0; i < size; i++) {
                printf("    rang %2d : RSS pic %10s   tas prive %10s\n",
                       i, mem_human(all_rss[i]), mem_human(all_heap[i]));
            }
            printf("  --------------------------------------------------\n");
            printf("    max RSS par rang     : %10s   %10s\n",
                   mem_human(max_rss), mem_human(max_heap));
            printf("    somme des RSS        : %10s\n", mem_human(sum_rss));
            if (use_arena) {
                printf("    occcupation physique : %s (arene, 1 copie)\n",
                       mem_human((double)arena_bytes));
                printf("    + memoire privee     : %s (tas mesure, par rang)\n",
                       mem_human(max_heap));
                printf("    NB : les pages de l'arene apparaissent dans le RSS de CHAQUE\n");
                printf("         rang -> la somme des RSS les compte %d fois.\n", size);
            }
            fflush(stdout);
        }

        if (rank == 0) {
            snprintf(path, sizeof(path), "%s/memoire_hybride.csv", o.out_dir);
            {
                FILE *fcsv = fopen(path, "wt");
                if (fcsv != NULL) {
                    fprintf(fcsv, "rang;threads_calcul;rss_pic_octets;tas_prive_octets;"
                                  "arene_octets;mode\n");
                    for (i = 0; i < size; i++) {
                        fprintf(fcsv, "%d;%d;%.0f;%.0f;%.0f;%s\n",
                                i, nb_calc_threads, all_rss[i], all_heap[i],
                                (double)arena_bytes,
                                use_arena ? "shared" : "stream");
                    }
                    fclose(fcsv);
                }
            }
        }

        free(all_rss);
        free(all_heap);
    }

    /* ================================================================ */
    /*  PHASE 4 : fusion des parties (rang 0)                           */
    /* ================================================================ */
    MPI_Barrier(MPI_COMM_WORLD);
    t_phase = MPI_Wtime();

    if (rank == 0) {
        for (f = 0; f < o.nb_features; f++) {
            int r;
            const char **list;

            if (o.write_feature_files) {
                list = (const char **)malloc(sizeof(char *) * (size_t)size);
                for (r = 0; r < size; r++) {
                    snprintf(path, sizeof(path), "%s/FeatureVectors_CB_%d.part%d.dat",
                             parts_dir, f + 1, r);
                    list[r] = strdup(path);
                }
                snprintf(path, sizeof(path), "%s/FeatureVectors_CB_%d.dat", o.out_dir, f + 1);
                if (o.verbose) {
                    printf("\n[5/5] Fusion -> %s\n", path);
                }
                concat_files(list, size, path);
                for (r = 0; r < size; r++) free((void *)list[r]);
                free((void *)list);
            }
            if (o.save_mc) {
                list = (const char **)malloc(sizeof(char *) * (size_t)size);
                for (r = 0; r < size; r++) {
                    snprintf(path, sizeof(path), "%s/MCsFile_CB_%d.part%d.txt",
                             parts_dir, f + 1, r);
                    list[r] = strdup(path);
                }
                snprintf(path, sizeof(path), "%s/MCsFile_CB_%d.txt", o.out_dir, f + 1);
                concat_files(list, size, path);
                for (r = 0; r < size; r++) free((void *)list[r]);
                free((void *)list);
            }
            if (o.save_hmm > 0) {
                list = (const char **)malloc(sizeof(char *) * (size_t)size);
                for (r = 0; r < size; r++) {
                    snprintf(path, sizeof(path), "%s/HMM_user_feature%d.part%d.dat",
                             parts_dir, f + 1, r);
                    list[r] = strdup(path);
                }
                snprintf(path, sizeof(path), "%s/HMM_user_feature%d.dat", o.out_dir, f + 1);
                concat_files(list, size, path);
                for (r = 0; r < size; r++) free((void *)list[r]);
                free((void *)list);
            }
        }

        if (o.do_merge && o.write_feature_files) {
            const char *dats[NB_FEATURES_MAX];
            char *dat_storage[NB_FEATURES_MAX];
            int ok = 1;
            for (f = 0; f < o.nb_features; f++) {
                snprintf(path, sizeof(path), "%s/FeatureVectors_CB_%d.dat", o.out_dir, f + 1);
                dat_storage[f] = strdup(path);
                dats[f] = dat_storage[f];
                if (dat_storage[f] == NULL) ok = 0;
            }
            if (ok) {
                char csv[4096], bin[4096];
                snprintf(csv, sizeof(csv), "%s/UserVectors.csv", o.out_dir);
                snprintf(bin, sizeof(bin), "%s/UserVectors.bin", o.out_dir);
                if (o.verbose) {
                    printf("\n  Fusion des caracteristiques -> UserVectors.csv / .bin\n");
                }
                if (merge_feature_vectors(dats, o.nb_features, csv, bin, o.verbose) != 0) {
                    fprintf(stderr, "Echec de la fusion des vecteurs\n");
                }
            }
            for (f = 0; f < o.nb_features; f++) free(dat_storage[f]);
        }

        if (!o.keep_parts) {
            for (f = 0; f < o.nb_features; f++) {
                int r;
                for (r = 0; r < size; r++) {
                    snprintf(path, sizeof(path), "%s/FeatureVectors_CB_%d.part%d.dat",
                             parts_dir, f + 1, r);
                    remove(path);
                    snprintf(path, sizeof(path), "%s/MCsFile_CB_%d.part%d.txt",
                             parts_dir, f + 1, r);
                    remove(path);
                    snprintf(path, sizeof(path), "%s/HMM_user_feature%d.part%d.dat",
                             parts_dir, f + 1, r);
                    remove(path);
                }
            }
            rmdir(parts_dir);
        }

        t_merge = MPI_Wtime() - t_phase;
        if (o.verbose) {
            printf("  duree de la fusion     : %6.2f s\n", t_merge);
            printf("\n================================================================\n");
            printf(" Termine en %.2f s\n", MPI_Wtime() - t_prog_start);
            printf("================================================================\n");
            mem_report("rang 0 (apres fusion)", stdout);
        }
    }

    /* Liberation */
    if (use_arena) {
        arena_detach(&ar);
    }
    if (mt.Movies != NULL) {
        movies_free(&mt);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0 && use_arena) {
        shm_store_unlink(o.shm_name);
    }

    /* Ligne machine-lisible (meme format que l'instrumentation de l'ancienne
     * version) : champ 3 = pic RSS de la phase de calcul, champ 4 = pic final. */
    printf("[MEMRANK] %d %ld %ld\n", rank,
           (long)rss_compute_peak, (long)mem_rss_peak());
    fflush(stdout);

    MPI_Finalize();
    return 0;
}
