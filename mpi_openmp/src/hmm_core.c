#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "hmm_core.h"
#include "symbols.h"
#include "mem_probe.h"

#define IDX2(i, j, n)  ((size_t)(i) * (size_t)(n) + (size_t)(j))

/* ------------------------------------------------------------------ */
/*  Espace de travail                                                 */
/* ------------------------------------------------------------------ */

int hmm_work_init(HmmWork *w, int max_t)
{
    if (max_t < 1) {
        max_t = 1;
    }
    memset(w, 0, sizeof(*w));
    w->MaxT = max_t;

    w->Alpha  = (double *)mem_alloc(sizeof(double) * (size_t)max_t * HMM_MAX_STATES, "Alpha");
    w->Beta   = (double *)mem_alloc(sizeof(double) * (size_t)max_t * HMM_MAX_STATES, "Beta");
    w->Alpha2 = (double *)mem_alloc(sizeof(double) * (size_t)max_t * HMM_MAX_STATES, "Alpha2");
    w->Beta2  = (double *)mem_alloc(sizeof(double) * (size_t)max_t * HMM_MAX_STATES, "Beta2");
    w->C      = (double *)mem_alloc(sizeof(double) * (size_t)max_t, "C");
    w->ANum   = (double *)mem_alloc(sizeof(double) * HMM_MAX_STATES * HMM_MAX_STATES, "ANum");
    w->BNum   = (double *)mem_alloc(sizeof(double) * HMM_MAX_STATES * HMM_MAX_SYMBOLS, "BNum");
    w->GSum   = (double *)mem_alloc(sizeof(double) * HMM_MAX_STATES, "GSum");
    w->ASum   = (double *)mem_alloc(sizeof(double) * HMM_MAX_STATES, "ASum");
    w->Row    = (double *)mem_alloc(sizeof(double) * HMM_MAX_STATES, "Row");
    w->Seq    = (int *)   mem_alloc(sizeof(int)    * (size_t)max_t, "Seq");
    w->FwCalls = 0;
    return 0;
}

void hmm_work_free(HmmWork *w)
{
    const size_t dt = sizeof(double);
    const size_t it = sizeof(int);

    mem_free(w->Alpha,  dt * (size_t)w->MaxT * HMM_MAX_STATES);
    mem_free(w->Beta,   dt * (size_t)w->MaxT * HMM_MAX_STATES);
    mem_free(w->Alpha2, dt * (size_t)w->MaxT * HMM_MAX_STATES);
    mem_free(w->Beta2,  dt * (size_t)w->MaxT * HMM_MAX_STATES);
    mem_free(w->C,      dt * (size_t)w->MaxT);
    mem_free(w->ANum,   dt * HMM_MAX_STATES * HMM_MAX_STATES);
    mem_free(w->BNum,   dt * HMM_MAX_STATES * HMM_MAX_SYMBOLS);
    mem_free(w->GSum,   dt * HMM_MAX_STATES);
    mem_free(w->ASum,   dt * HMM_MAX_STATES);
    mem_free(w->Row,    dt * HMM_MAX_STATES);
    mem_free(w->Seq,    it * (size_t)w->MaxT);
    memset(w, 0, sizeof(*w));
}

/* ------------------------------------------------------------------ */
/*  Utilitaires (equivalents des fonctions de hmm.h)                  */
/* ------------------------------------------------------------------ */

void hmm_copy(HmmLite *dst, const HmmLite *src)
{
    int i, j;

    dst->N = src->N;
    dst->M = src->M;
    for (i = 0; i < src->N; i++) {
        dst->Pi[i]  = src->Pi[i];
        dst->Phi[i] = src->Phi[i];
        for (j = 0; j < src->N; j++) {
            dst->A[i][j] = src->A[i][j];
        }
        for (j = 0; j < src->M; j++) {
            dst->B[i][j] = src->B[i][j];
        }
    }
    for (j = src->M; j < HMM_MAX_SYMBOLS; j++) {
        for (i = 0; i < src->N; i++) {
            dst->B[i][j] = 0.0;
        }
    }
}

/* AdjustHMM() de hmm.h : force les lignes stochastiques a sommer a 1. */
static void hmm_adjust(HmmLite *lambda)
{
    int i, j, k;
    double sum;
    const int N = lambda->N, M = lambda->M;

    sum = 0.0;
    for (i = 0; i < N; i++) {
        sum += lambda->Pi[i];
    }
    sum = fabs(1.0 - sum) / (double)N;
    for (i = 0; i < N; i++) {
        lambda->Pi[i] += sum;
    }

    for (i = 0; i < N; i++) {
        sum = 0.0;
        for (j = 0; j < N; j++) {
            sum += lambda->A[i][j];
        }
        sum = fabs(1.0 - sum) / (double)N;
        for (j = 0; j < N; j++) {
            lambda->A[i][j] += sum;
        }
    }

    for (j = 0; j < N; j++) {
        sum = 0.0;
        for (k = 0; k < M; k++) {
            sum += lambda->B[j][k];
        }
        sum = fabs(1.0 - sum) / (double)M;
        for (k = 0; k < M; k++) {
            lambda->B[j][k] += sum;
        }
    }
}

/* CleanHMM() de hmm.h : annule les probabilites < MinFloat. */
static void hmm_clean(HmmLite *lambda)
{
    int i, j;
    const int N = lambda->N, M = lambda->M;

    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            if (lambda->A[i][j] < HMM_MIN_FLOAT) lambda->A[i][j] = 0.0;
        }
        for (j = 0; j < M; j++) {
            if (lambda->B[i][j] < HMM_MIN_FLOAT) lambda->B[i][j] = 0.0;
        }
        if (lambda->Pi[i] < HMM_MIN_FLOAT)  lambda->Pi[i]  = 0.0;
        if (lambda->Phi[i] < HMM_MIN_FLOAT) lambda->Phi[i] = 0.0;
    }
}

/*
 * StationaryDistribution() de hmm.h : Phi = ligne 0 de A^(nb_mult+1).
 * La boucle d'origine effectue 101 multiplications matricielles ; on la
 * reproduit a l'identique pour que Phi reste comparable.
 */
void hmm_stationary(const HmmLite *in, int nb_iter, HmmLite *out)
{
    int i, j, k, nb;
    double a_tem[HMM_MAX_STATES][HMM_MAX_STATES];
    double a_prod[HMM_MAX_STATES][HMM_MAX_STATES];
    const int n = in->N;

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            a_tem[i][j] = in->A[i][j];
        }
    }

    nb = 0;
    do {
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                double acc = 0.0;
                for (k = 0; k < n; k++) {
                    acc += a_tem[i][k] * in->A[k][j];
                }
                a_prod[i][j] = acc;
            }
        }
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                a_tem[i][j] = a_prod[i][j];
            }
        }
        nb++;
    } while (nb <= nb_iter);

    for (i = 0; i < n; i++) {
        out->Phi[i] = a_prod[0][i];
    }
}

/* VectorHMM() de hmm.h */
void hmm_vector(const HmmLite *lambda, double *v)
{
    int i, k;
    const int N = lambda->N, M = lambda->M;

    for (k = 0; k < M; k++) {
        double e = 0.0;
        for (i = 0; i < N; i++) {
            e += lambda->Phi[i] * lambda->B[i][k];
        }
        v[k] = (e < HMM_MIN_FLOAT) ? 0.0 : e;
    }
    for (k = M; k < HMM_MAX_SYMBOLS; k++) {
        v[k] = 0.0;
    }
}

/* ------------------------------------------------------------------ */
/*  Initialisation depuis la chaine de Markov d'un utilisateur        */
/* ------------------------------------------------------------------ */

/*
 * Traduction fidele de InitialHMMofUser() de method_CB.h.
 * `states[t]` = StateOf(rating) - 1, `symbols[t]` = symbol - 1.
 * Le dernier ajustement (StationaryDistribution) est inclus, comme dans
 * l'original.
 */
int hmm_init_from_sequence_m(HmmLite *lambda, int M,
                             const int *states, const int *symbols, int nb_couples)
{
    int i, j, k, state, next_state, symbol;
    int from[HMM_MAX_STATES];
    int use_of_state[HMM_MAX_STATES];

    memset(lambda, 0, sizeof(*lambda));
    lambda->N = HMM_MAX_STATES;
    lambda->M = M;

    for (i = 0; i < HMM_MAX_STATES; i++) {
        from[i]        = 0;
        use_of_state[i] = 0;
    }

    if (nb_couples == 1) {
        state  = states[0];
        symbol = symbols[0];
        if (state >= 0 && state < lambda->N && symbol >= 0 && symbol < lambda->M) {
            use_of_state[state] += 1;
            lambda->Pi[state] += 1.0;
            lambda->B[state][symbol] += 1.0;
        }
    } else if (nb_couples >= 2) {
        for (j = 0; j < nb_couples; j++) {
            if (j != nb_couples - 1) {
                state      = states[j];
                next_state = states[j + 1];
                symbol     = symbols[j];
                if (state < 0 || state >= lambda->N ||
                    next_state < 0 || next_state >= lambda->N ||
                    symbol < 0 || symbol >= lambda->M) {
                    continue;
                }
                from[state]           += 1;
                use_of_state[state]   += 1;
                lambda->A[state][next_state] += 1.0;
                lambda->B[state][symbol]     += 1.0;
                if (j == 0) {
                    lambda->Pi[state] += 1.0;
                }
            } else {
                state  = states[j];
                symbol = symbols[j];
                if (state < 0 || state >= lambda->N || symbol < 0 || symbol >= lambda->M) {
                    continue;
                }
                use_of_state[state] += 1;
                lambda->B[state][symbol] += 1.0;
            }
        }
    }

    for (i = 0; i < lambda->N; i++) {
        lambda->Pi[i] /= (1.0 + HMM_EPSI);
        for (j = 0; j < lambda->N; j++) {
            lambda->A[i][j] /= ((double)from[i] + HMM_EPSI);
        }
    }
    for (j = 0; j < lambda->N; j++) {
        for (k = 0; k < lambda->M; k++) {
            lambda->B[j][k] /= ((double)use_of_state[j] + HMM_EPSI);
        }
    }

    hmm_adjust(lambda);
    hmm_stationary(lambda, 100, lambda);

    return lambda->M;
}

/* Enveloppe : alphabet deduit de l'indice de caracteristique (CB). */
int hmm_init_from_sequence(HmmLite *lambda, int feature_index,
                           const int *states, const int *symbols, int nb_couples)
{
    const int M = (feature_index == 3) ? 63 : 10;
    return hmm_init_from_sequence_m(lambda, M, states, symbols, nb_couples);
}

/* ------------------------------------------------------------------ */
/*  Forward / Backward mis a l'echelle                                */
/* ------------------------------------------------------------------ */

/*
 * Forward mis a l'echelle. Remplit `alpha` (T x N) et `c` (T).
 * Retourne log P(O | lambda) = somme_t log(facteur d'echelle_t).
 */
static double hmm_forward(const HmmLite *l, const int *obs, int T,
                          double *alpha, double *c)
{
    int i, j, t;
    const int N = l->N;
    double log_p = 0.0;
    double sum;

    /* t = 0 */
    sum = 0.0;
    for (j = 0; j < N; j++) {
        double v = l->B[j][obs[0]] * l->Pi[j];
        if (v < 0.0) v = 0.0;
        alpha[j] = v;
        sum += v;
    }
    c[0] = sum;
    if (sum > 0.0) {
        const double scale = 1.0 / sum;
        log_p += log(sum);          /* P(O) = produit des facteurs d'echelle */
        for (j = 0; j < N; j++) {
            alpha[j] *= scale;
        }
    }

    /* t = 1 .. T-1 : mise a l'echelle a chaque pas (Rabiner eq. 91) */
    for (t = 1; t < T; t++) {
        const int o = obs[t];
        double *at = alpha + IDX2(t, 0, N);
        const double *ap = alpha + IDX2(t - 1, 0, N);

        sum = 0.0;
        for (j = 0; j < N; j++) {
            double s = 0.0;
            for (i = 0; i < N; i++) {
                s += ap[i] * l->A[i][j];
            }
            s *= l->B[j][o];
            if (s < 0.0) s = 0.0;
            at[j] = s;
            sum += s;
        }
        c[t] = sum;
        if (sum > 0.0) {
            const double scale = 1.0 / sum;
            log_p += log(sum);
            for (j = 0; j < N; j++) {
                at[j] *= scale;
            }
        }
    }

    return log_p;
}

/* Backward mis a l'echelle : beta (T x N), en utilisant les memes c_t. */
static void hmm_backward(const HmmLite *l, const int *obs, int T,
                         double *beta, const double *c)
{
    int i, j, t;
    const int N = l->N;

    for (i = 0; i < N; i++) {
        beta[IDX2(T - 1, i, N)] = 1.0;
    }

    for (t = T - 2; t >= 0; t--) {
        const int o = obs[t + 1];
        const double ct = c[t + 1];
        double *bt = beta + IDX2(t, 0, N);
        const double *bn = beta + IDX2(t + 1, 0, N);

        for (i = 0; i < N; i++) {
            double s = 0.0;
            const double *ai = l->A[i];
            for (j = 0; j < N; j++) {
                s += ai[j] * l->B[j][o] * bn[j];
            }
            bt[i] = (ct > 0.0) ? (s / ct) : 0.0;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Baum-Welch                                                        */
/* ------------------------------------------------------------------ */

/*
 * Une etape EM : accumule les statistiques suffisantes a partir de
 * (alpha, beta) du modele courant, puis ecrit le modele candidat.
 * C'est ici que Xi et Gamma disparaissent : au lieu de stocker
 * T x N x N et T x N valeurs, on accumule N x N et N sommes.
 */
static void hmm_em_step(const HmmLite *cur, const int *obs, int T,
                        const double *alpha, const double *beta,
                        HmmWork *w, HmmLite *cand)
{
    const int N = cur->N;
    const int M = cur->M;
    int i, j, t;
    size_t k;

    for (k = 0; k < (size_t)N * (size_t)N; k++) w->ANum[k] = 0.0;
    for (k = 0; k < (size_t)N * (size_t)M; k++) w->BNum[k] = 0.0;
    for (i = 0; i < N; i++) { w->GSum[i] = 0.0; w->ASum[i] = 0.0; }

    /* --- Gamma : accumulation directe de la mise a jour de B --- */
    for (t = 0; t < T; t++) {
        const double *at = alpha + IDX2(t, 0, N);
        const double *bt = beta  + IDX2(t, 0, N);
        double gt = 0.0;
        double inv;
        const int o = obs[t];

        for (i = 0; i < N; i++) {
            w->Row[i] = at[i] * bt[i];
            gt += w->Row[i];
        }
        inv = (gt > 0.0) ? (1.0 / gt) : 0.0;

        for (i = 0; i < N; i++) {
            const double g = w->Row[i] * inv;
            w->GSum[i] += g;
            if (t < T - 1) w->ASum[i] += g;   /* denominateur de A : t = 1..T-1 */
            w->BNum[IDX2(i, o, M)] += g;
            if (t == 0) {
                cand->Pi[i] = g;
            }
        }
    }

    /* --- Xi : accumulation de la mise a jour de A, sans stockage --- */
    for (t = 0; t < T - 1; t++) {
        const int o = obs[t + 1];
        const double *at = alpha + IDX2(t, 0, N);
        const double *bn = beta  + IDX2(t + 1, 0, N);
        double x[HMM_MAX_STATES][HMM_MAX_STATES];
        double s = 0.0;
        double inv;

        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                double v = at[i] * cur->A[i][j] * cur->B[j][o] * bn[j];
                x[i][j] = v;
                s += v;
            }
        }
        inv = (s > 0.0) ? (1.0 / s) : 0.0;
        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                w->ANum[IDX2(i, j, N)] += x[i][j] * inv;
            }
        }
    }

    /* --- Normalisation (rabbiner, eq. 40 et 43) --- */
    cand->N = N;
    cand->M = M;
    for (i = 0; i < N; i++) {
        const double denom = w->GSum[i] + HMM_MIN_DOUBLE;
        const double denomA = w->ASum[i] + HMM_MIN_DOUBLE;
        for (j = 0; j < N; j++) {
            cand->A[i][j] = w->ANum[IDX2(i, j, N)] / denomA;
        }
        for (j = 0; j < M; j++) {
            cand->B[i][j] = w->BNum[IDX2(i, j, M)] / denom;
        }
        for (j = M; j < HMM_MAX_SYMBOLS; j++) {
            cand->B[i][j] = 0.0;
        }
    }
    for (i = 0; i < HMM_MAX_STATES; i++) {
        cand->Phi[i] = 0.0;
    }
}

int hmm_baum_welch(const HmmLite *init, const int *obs, int T,
                   double epsilon, int max_iter, int criterion, HmmWork *w,
                   HmmLite *out, double *logP_final)
{
    HmmLite cur, cand, last;
    double *alpha = w->Alpha, *beta = w->Beta;
    double *alpha2 = w->Alpha2, *beta2 = w->Beta2;
    double *tmp;
    double log_p, log_p_new;
    int iter;

    if (T < 1) {
        hmm_copy(out, init);
        if (logP_final) *logP_final = 0.0;
        return 0;
    }
    if (T > w->MaxT) {
        T = w->MaxT;
    }

    hmm_copy(&cur, init);
    log_p = hmm_forward(&cur, obs, T, alpha, w->C);
    hmm_backward(&cur, obs, T, beta, w->C);
    w->FwCalls += 2;
    hmm_copy(&last, &cur);

    for (iter = 0; iter < max_iter; iter++) {
        /* E + M */
        hmm_em_step(&cur, obs, T, alpha, beta, w, &cand);

        /* Vraisemblance du modele candidat */
        log_p_new = hmm_forward(&cand, obs, T, alpha2, w->C);
        hmm_backward(&cand, obs, T, beta2, w->C);
        w->FwCalls += 2;

        hmm_copy(&last, &cand);

        {
            int better;
            if (criterion == HMM_CRITERION_LEGACY) {
                /* Reproduit (Proba_New - Proba_Old) > epsilon de l'original. */
                better = (exp(log_p_new) - exp(log_p)) > epsilon;
            } else {
                better = (log_p_new - log_p) > epsilon;
            }
            if (!better) {
                break;
            }
        }
        {
            hmm_copy(&cur, &cand);
            log_p = log_p_new;
            tmp = alpha; alpha = alpha2; alpha2 = tmp;
            tmp = beta;  beta  = beta2;  beta2  = tmp;
        }
    }

    /* Ajustements finaux, comme l'original (une seule fois, apres la boucle) */
    hmm_adjust(&last);
    hmm_clean(&last);
    hmm_stationary(&last, 100, &last);

    hmm_copy(out, &last);
    if (logP_final) {
        *logP_final = log_p;
    }
    return iter;
}
