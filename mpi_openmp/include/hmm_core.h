/*
 * hmm_core.h -- Noyau HMM econome en memoire (Baum-Welch)
 * ------------------------------------------------------
 * Comparaison avec l'implementation d'origine (hmm.h) :
 *
 *   Original                                        Nouveau
 *   --------                                        -------
 *   long double Alpha[MaxLenMC][MaxStates]           double *Alpha  (T x N)
 *   long double Beta [MaxLenMC][MaxStates]           double *Beta   (T x N)
 *   long double Alpha_bar[MaxLenMC][MaxStates]       (supprime : double tampon)
 *   long double Beta_bar [MaxLenMC][MaxStates]       (supprime : double tampon)
 *   long double Gamma[MaxLenMC][MaxStates]           (supprime : accumule a la volee)
 *   long double Xi[MaxLenMC][MaxStates][MaxStates]   (supprime : accumule dans N x N)
 *
 *   MaxLenMC = 138500 alors que T = NbWatchedMovies <= 100 !
 *
 * Espace de pile d'un appel a Baum_Welch_Mono dans l'original :
 *   2 x (138500 x 5) x 16 o [Alpha, Beta]
 * + 2 x (138500 x 5) x 16 o [Alpha_bar, Beta_bar]
 * +     (138500 x 5) x 16 o [Gamma]
 * +     (138500 x 25) x 16 o [Xi]
 * = 11,1 + 11,1 + 11,1 + 22,2 + 11,1 + 55,4 = 122 Mo  (d'ou la pile de 512 Mo)
 *
 * Ici : 2 x T x N x 8 o + N x N x 8 o + N x M x 8 o + N x 8 o
 *     = 2 x 100 x 5 x 8 + 200 + 2520 + 40 = 10,8 Ko, alloue une seule fois
 *       par thread et reutilise pour tous les utilisateurs.
 *
 * Deux garanties numeriques :
 *   - Forward/Backward sont MIS A L'ECHELLE (facteurs c_t, algorithme de
 *     Rabiner) : pas de sous-depassement, donc `double` suffit la ou
 *     l'original avait besoin de `long double` ;
 *   - Xi et Gamma ne sont jamais stockes : les sommes nécessaires a la mise
 *     a jour de A et B sont accumulees au fil de l'eau (normalisation par
 *     observation), ce qui donne exactement les memes equations EM.
 */
#ifndef HMM_CORE_H
#define HMM_CORE_H

#include <stdint.h>

#define HMM_MAX_STATES    5     /* MaxStates de hmm.h                   */
#define HMM_MAX_SYMBOLS  64     /* MaxSymbols de hmm.h                  */
#define HMM_MAX_WATCHED 100     /* MaxWatchedMovies de hmm.h            */
#define HMM_MIN_DOUBLE  1e-150  /* MinDouble de hmm.h                   */
#define HMM_MIN_FLOAT   1e-7    /* MinFloat de hmm.h                    */
#define HMM_EPSI        1.0     /* Epsi de hmm.h                        */

/* Un HMM discret (equivalent de struct HMM, en memoire statique). */
typedef struct HmmLite {
    int    N;                                /* nombre d'etats            */
    int    M;                                /* nombre de symboles        */
    double A[HMM_MAX_STATES][HMM_MAX_STATES];
    double B[HMM_MAX_STATES][HMM_MAX_SYMBOLS];
    double Pi[HMM_MAX_STATES];
    double Phi[HMM_MAX_STATES];              /* distribution stationnaire */
} HmmLite;

/* Espace de travail prive d'un thread OpenMP (alloue une seule fois). */
typedef struct HmmWork {
    int     MaxT;        /* capacite des tampons Alpha/Beta            */
    int     N, M;        /* dimensions courantes                       */
    double *Alpha;       /* MaxT x N                                   */
    double *Beta;        /* MaxT x N                                   */
    double *Alpha2;      /* MaxT x N  (double tampon)                  */
    double *Beta2;       /* MaxT x N  (double tampon)                  */
    double *C;           /* MaxT  facteurs d'echelle                   */
    double *ANum;        /* N x N  accumulateur de Xi                  */
    double *BNum;        /* N x M  accumulateur de Gamma par symbole   */
    double *GSum;        /* N      somme des Gamma par etat (t=1..T)   */
    double *ASum;        /* N      somme des Gamma par etat (t=1..T-1) */
    double *Row;         /* N      ligne de travail (gamma)            */
    int    *Seq;         /* MaxT   sequence d'observations             */
    long    FwCalls;     /* statistiques                               */
} HmmWork;

/* Alloue / libere l'espace de travail d'un thread. */
int  hmm_work_init(HmmWork *w, int max_t);
void hmm_work_free(HmmWork *w);

/* Initialisation d'un HMM a partir de la chaine de Markov d'un utilisateur.
 * Equivalent de InitialHMMofUser() de method_CB.h (memes equations de
 * comptage et memes readjustements). Renvoie M. */
int hmm_init_from_sequence(HmmLite *lambda, int feature_index,
                           const int *states, const int *symbols, int nb_couples);

/* Idem, avec alphabet M explicite (utilise par le sous-systeme CF). */
int hmm_init_from_sequence_m(HmmLite *lambda, int M,
                             const int *states, const int *symbols, int nb_couples);

/* Apprentissage EM (Baum-Welch) avec mise a l'echelle.
 *   - obs[t] dans [0, M-1]        (t = 0 .. T-1)
 *   - s'arrete quand log P(O|lambda) ne progresse plus de plus de epsilon,
 *     ou apres max_iter iterations.
 * Renvoie le nombre d'iterations effectuees ; logP_final recoit la
 * log-vraisemblance du modele retenu (NULL autorise). */
/* `criterion` : 0 = log-vraisemblance (robuste, converge vraiment)
 *               1 = regle d'origine : variation ABSOLUE de la vraisemblance
 *                   P(O|lambda) < epsilon (reproduit l'original a
 *                   l'identique, s'arrete plus tot) */
#define HMM_CRITERION_LOG     0
#define HMM_CRITERION_LEGACY  1

int hmm_baum_welch(const HmmLite *init, const int *obs, int T,
                   double epsilon, int max_iter, int criterion, HmmWork *w,
                   HmmLite *out, double *logP_final);

/*
 * Variante FIDELE : reproduit exactement l'arithmetique de hmm.h
 * (long double, sans mise a l'echelle, critere sur la variation absolue de la
 * vraisemblance) tout en restant econome en memoire (4 tableaux T x N).
 * Les 4 tampons doivent avoir une capacite de max_T x N long double.
 */
int hmm_baum_welch_fidelity(const HmmLite *init, const int *obs, int T,
                            double epsilon, int max_iter,
                            long double *alpha, long double *beta,
                            long double *alpha2, long double *beta2,
                            HmmLite *out);

/* Distribution stationnaire Phi = ligne 0 de A^(nb_iter+1) (meme calcul que
 * StationaryDistribution() de hmm.h). */
void hmm_stationary(const HmmLite *in, int nb_iter, HmmLite *out);

/* Vecteur associe au HMM : v[k] = somme_i Phi[i] * B[i][k] (VectorHMM()). */
void hmm_vector(const HmmLite *lambda, double *v);

/* Copie (CopyHMM()). */
void hmm_copy(HmmLite *dst, const HmmLite *src);

#endif /* HMM_CORE_H */
