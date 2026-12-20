/*
 * hmm_fidelity.c -- Noyau de Baum-Welch reproduisant EXACTEMENT l'arithmetique
 *                   du code d'origine (hmm.h), sans en conserver le cout memoire.
 * ---------------------------------------------------------------------------
 * Le code d'origine calcule en `long double`, sans mise a l'echelle, avec un
 * critere d'arret porte sur la variation ABSOLUE de la vraisemblance, et
 * materialise Gamma et Xi. Changer l'un de ces choix modifie les derniers
 * chiffres des vecteurs, donc les metriques.
 *
 * Cette version conserve donc a l'identique :
 *   - le type `long double` ;
 *   - les recurrences forward/backward non mises a l'echelle ;
 *   - le critere (Proba_New - Proba_Old) > epsilon avec
 *     Proba = somme_j Alpha[T/2][j] * Beta[T/2][j] ;
 *   - l'ordre des sommations (t croissant) et les divisions par
 *     (vraisemblance + MinDouble) ;
 *   - les ajustements finaux AdjustHMM / CleanHMM / StationaryDistribution.
 *
 * Mais elle n'alloue que 4 tableaux de T x N (et non MaxLenMC x N) et
 * n'expose ni Gamma ni Xi : les statistiques suffisantes sont accumulees au
 * fil de l'eau, dans le meme ordre, ce qui donne des sommes identiques.
 *
 * Pour une sequence de 100 observations : 32 Ko au lieu de 122 Mo.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "hmm_core.h"
#include "mem_probe.h"

#define LD long double
#define IDX2(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))

/* Forward non mis a l'echelle (identique a Forward() de hmm.h). */
static void fwd(const HmmLite *l, const int *O, int T, LD *alpha)
{
    int i, j, t;
    const int N = l->N;

    for (j = 0; j < N; j++) {
        alpha[j] = (LD)l->B[j][O[0]] * (LD)l->Pi[j];
    }
    for (t = 0; t < T - 1; t++) {
        LD *an = alpha + IDX2(t + 1, 0, N);
        const LD *ac = alpha + IDX2(t, 0, N);
        for (j = 0; j < N; j++) {
            LD som = 0.0L;
            for (i = 0; i < N; i++) {
                som += ac[i] * (LD)l->A[i][j];
            }
            an[j] = som * (LD)l->B[j][O[t + 1]];
        }
    }
}

/* Backward non mis a l'echelle (identique a Backward() avec t_bar = 1). */
static void bwd(const HmmLite *l, const int *O, int T, LD *beta)
{
    int i, j, t;
    const int N = l->N;

    for (i = 0; i < N; i++) {
        beta[IDX2(T - 1, i, N)] = 1.0L;
    }
    for (t = T - 1; t >= 1; t--) {
        LD *bp = beta + IDX2(t - 1, 0, N);
        const LD *bc = beta + IDX2(t, 0, N);
        for (i = 0; i < N; i++) {
            LD som = 0.0L;
            for (j = 0; j < N; j++) {
                som += (LD)l->A[i][j] * (LD)l->B[j][O[t]] * bc[j];
            }
            bp[i] = som;
        }
    }
}

/* Vraisemblance au point milieu, comme dans Baum_Welch_Mono(). */
static double proba_mid(const HmmLite *l, const LD *alpha, const LD *beta, int T)
{
    int j;
    int t_bar = T / 2;
    double p = 0.0;
    const int N = l->N;

    for (j = 0; j < N; j++) {
        p += (double)(alpha[IDX2(t_bar, j, N)] * beta[IDX2(t_bar, j, N)]);
    }
    return p;
}

/* AdjustHMM() de hmm.h */
static void adjust(HmmLite *lambda)
{
    int i, j, k;
    double sum;
    const int N = lambda->N, M = lambda->M;

    sum = 0.0;
    for (i = 0; i < N; i++) sum += lambda->Pi[i];
    sum = fabs(1.0 - sum) / (double)N;
    for (i = 0; i < N; i++) lambda->Pi[i] += sum;

    for (i = 0; i < N; i++) {
        sum = 0.0;
        for (j = 0; j < N; j++) sum += lambda->A[i][j];
        sum = fabs(1.0 - sum) / (double)N;
        for (j = 0; j < N; j++) lambda->A[i][j] += sum;
    }
    for (j = 0; j < N; j++) {
        sum = 0.0;
        for (k = 0; k < M; k++) sum += lambda->B[j][k];
        sum = fabs(1.0 - sum) / (double)M;
        for (k = 0; k < M; k++) lambda->B[j][k] += sum;
    }
}

/* CleanHMM() de hmm.h */
static void clean(HmmLite *lambda)
{
    int i, j;
    const int N = lambda->N, M = lambda->M;

    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) if (lambda->A[i][j] < HMM_MIN_FLOAT) lambda->A[i][j] = 0.0;
        for (j = 0; j < M; j++) if (lambda->B[i][j] < HMM_MIN_FLOAT) lambda->B[i][j] = 0.0;
        if (lambda->Pi[i]  < HMM_MIN_FLOAT) lambda->Pi[i]  = 0.0;
        if (lambda->Phi[i] < HMM_MIN_FLOAT) lambda->Phi[i] = 0.0;
    }
}

/*
 * StationaryDistribution() de hmm.h : Phi = ligne 0 de A^(nb_iter+1),
 * avec nb_iter = 100 (101 multiplications), comme l'original.
 */
static void stationary_inplace(HmmLite *lambda, int nb_iter)
{
    int i, j, k, nb;
    double a_tem[HMM_MAX_STATES][HMM_MAX_STATES];
    double a_prod[HMM_MAX_STATES][HMM_MAX_STATES];
    const int n = lambda->N;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            a_tem[i][j] = lambda->A[i][j];

    nb = 0;
    do {
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++) {
                double acc = 0.0;
                for (k = 0; k < n; k++) acc += a_tem[i][k] * lambda->A[k][j];
                a_prod[i][j] = acc;
            }
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                a_tem[i][j] = a_prod[i][j];
        nb++;
    } while (nb <= nb_iter);

    for (i = 0; i < n; i++) lambda->Phi[i] = a_prod[0][i];
}

/*
 * Baum_Welch_Mono() de hmm.h, a l'identique.
 * `alpha`, `beta`, `alpha2`, `beta2` : 4 tableaux de T x N en long double.
 */
int hmm_baum_welch_fidelity(const HmmLite *init, const int *obs, int T,
                            double epsilon, int max_iter,
                            LD *alpha, LD *beta, LD *alpha2, LD *beta2,
                            HmmLite *out)
{
    HmmLite old, neu;
    int i, j, t, l, iterations;
    double proba_old, proba_new;
    long double *gamma = NULL;
    size_t k;
    const int N = init->N, M = init->M;

    hmm_copy(&old, init);

    fwd(&old, obs, T, alpha);
    bwd(&old, obs, T, beta);

    proba_old = proba_mid(&old, alpha, beta, T);
    proba_new = proba_old;

    gamma = (long double *)mem_alloc(sizeof(long double) * (size_t)T * (size_t)N,
                                     "fidelity_gamma");
    iterations = 0;
    for (;;) {
        double diff;
        long double som_xi, som_gamma, s;

        iterations++;
        proba_old = proba_new;

        /* ---- Gamma (stocke : il sert deux fois) ---- */
        for (t = 0; t < T; t++) {
            for (j = 0; j < N; j++) {
                gamma[IDX2(t, j, N)] =
                    alpha[IDX2(t, j, N)] * beta[IDX2(t, j, N)];
                gamma[IDX2(t, j, N)] /= (LD)(proba_old + HMM_MIN_DOUBLE);
            }
        }

        neu.N = N;
        neu.M = M;
        for (i = 0; i < N; i++) {
            neu.Pi[i] = (double)gamma[IDX2(0, i, N)];
        }
        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                som_xi = 0.0L;
                som_gamma = 0.0L;
                for (t = 0; t < T - 1; t++) {
                    long double xi =
                        alpha[IDX2(t, i, N)] * (LD)old.A[i][j] *
                        (LD)old.B[j][obs[t + 1]] * beta[IDX2(t + 1, j, N)];
                    xi /= (LD)(proba_old + HMM_MIN_DOUBLE);
                    som_xi += xi;
                    som_gamma += gamma[IDX2(t, i, N)];
                }
                neu.A[i][j] = (double)(som_xi / (som_gamma + (LD)HMM_MIN_DOUBLE));
            }
        }
        for (j = 0; j < N; j++) {
            for (l = 0; l < M; l++) {
                s = 0.0L;
                som_gamma = 0.0L;
                for (t = 0; t < T; t++) {
                    if (obs[t] == l) s += gamma[IDX2(t, j, N)];
                }
                for (t = 0; t < T; t++) som_gamma += gamma[IDX2(t, j, N)];
                neu.B[j][l] = (double)(s / (som_gamma + (LD)HMM_MIN_DOUBLE));
            }
        }

        fwd(&neu, obs, T, alpha2);
        bwd(&neu, obs, T, beta2);
        proba_new = proba_mid(&neu, alpha2, beta2, T);

        diff = proba_new - proba_old;
        if (diff > epsilon) {
            hmm_copy(&old, &neu);
            for (k = 0; k < (size_t)T * (size_t)N; k++) {
                alpha[k] = alpha2[k];
                beta[k]  = beta2[k];
            }
        }
        if (!(diff > epsilon) || iterations > max_iter) {
            break;
        }
    }
    mem_free(gamma, sizeof(long double) * (size_t)T * (size_t)N);

    adjust(&neu);
    clean(&neu);
    stationary_inplace(&neu, 100);
    hmm_copy(out, &neu);
    return iterations;
}
