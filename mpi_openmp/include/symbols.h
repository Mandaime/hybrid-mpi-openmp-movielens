/*
 * symbols.h -- Quantification des caracteristiques en symboles discrets
 * ---------------------------------------------------------------------
 * Reimplementation STRICTEMENT EQUIVALENTE des fonctions SymbolOf_* de
 * method_CB.h (version d'origine). Les seuils sont identiques pour que les
 * vecteurs produits par la nouvelle implementation restent comparables a
 * ceux du pipeline existant.
 *
 * Nouveaute : les symboles sont precalcules UNE SEULE FOIS par film
 * (et non a chaque couple utilisateur x film), ce qui supprime le cout
 * dominant de l'ancienne version (IndexOfMovie + SymbolOf_Genres etaient
 * appeles NbUsers x NbMoviesWatched fois).
 */
#ifndef SYMBOLS_H
#define SYMBOLS_H

#include <stdint.h>

#define NB_GENRE_IDS        32    /* ids de genres observes : 1..19          */
#define NB_CLUSTER_GENRES    6    /* MaxClustersGenres de method_CB.h        */
#define NB_FEATURES_MAX      4    /* release, vote_avg, vote_count, genres   */

/* Nombre de symboles (M) de la chaine de Markov associee a chaque feature. */
static const int FEATURE_NB_SYMBOLS[NB_FEATURES_MAX] = {10, 10, 10, 63};
/*                                                         ^ 2^6 - 1 pour les genres */

static inline const char *feature_name(int f)
{
    static const char *names[NB_FEATURES_MAX] = {
        "release_date", "vote_average", "vote_count", "genres"
    };
    return (f >= 0 && f < NB_FEATURES_MAX) ? names[f] : "?";
}

/*
 * Sampling de la note utilisateur (etat de la chaine de Markov).
 * Identique a StateOf() de method_CF.h.
 */
static inline int state_of(float score)
{
    if (score >= 0.0f && score <= 1.0f) return 1;
    if (score > 1.0f && score <= 2.0f) return 2;
    if (score > 2.0f && score <= 3.0f) return 3;
    if (score > 3.0f && score <= 4.0f) return 4;
    return 5;                                  /* score > 4 */
}

/* SymbolOf_Release_date() */
static inline int symbol_of_release_date(int release_date)
{
    if (release_date <= 1979) return 1;
    if (release_date <= 1985) return 2;
    if (release_date <= 1990) return 3;
    if (release_date <= 1995) return 4;
    if (release_date <= 2000) return 5;
    if (release_date <= 2005) return 6;
    if (release_date <= 2010) return 7;
    if (release_date <= 2015) return 8;
    if (release_date <= 2020) return 9;
    return 10;
}

/* SymbolOf_Vote_average() */
static inline int symbol_of_vote_average(float vote_average)
{
    if (vote_average <= 0.5f) return 1;
    if (vote_average <= 1.0f) return 2;
    if (vote_average <= 1.5f) return 3;
    if (vote_average <= 2.0f) return 4;
    if (vote_average <= 2.5f) return 5;
    if (vote_average <= 3.0f) return 6;
    if (vote_average <= 3.5f) return 7;
    if (vote_average <= 4.0f) return 8;
    if (vote_average <= 4.5f) return 9;
    return 10;
}

/*
 * Profils de discretisation : l'article n'utilise pas les memes seuils pour
 * MovieLens-20M et pour MovieLens-1M/100K.
 *   0 = profil 20M  (seuils 2500..50000, 6 clusters de genres)
 *   1 = profil 1M   (seuils 10..2500, 5 clusters de genres)
 */
#define DS_PROFILE_20M 0
#define DS_PROFILE_1M  1

/* SymbolOf_Vote_count() */
static inline int symbol_of_vote_count(int vote_count, int profile)
{
    if (profile == DS_PROFILE_1M) {
        if (vote_count <= 10)   return 1;
        if (vote_count <= 50)   return 2;
        if (vote_count <= 100)  return 3;
        if (vote_count <= 250)  return 4;
        if (vote_count <= 500)  return 5;
        if (vote_count <= 1000) return 6;
        if (vote_count <= 1500) return 7;
        if (vote_count <= 2000) return 8;
        if (vote_count <= 2500) return 9;
        return 10;
    }
    if (vote_count <= 2500)  return 1;
    if (vote_count <= 5000)  return 2;
    if (vote_count <= 10000) return 3;
    if (vote_count <= 15000) return 4;
    if (vote_count <= 20000) return 5;
    if (vote_count <= 25000) return 6;
    if (vote_count <= 30000) return 7;
    if (vote_count <= 40000) return 8;
    if (vote_count <= 50000) return 9;
    return 10;
}

/*
 * SymbolOf_Genres() -- identique a la version d'origine :
 *   1. chaque genre est ranger dans un des 6 clusters selon sa frequence ;
 *   2. le film est represente par un mot binaire de 6 bits (un bit par
 *      cluster present), lu du cluster 1 (poids fort) au cluster 6 (poids
 *      faible) ;
 *   3. le symbole est la valeur entiere de ce mot (1..63).
 *
 * `genre_mask` est le masque binaire des ids de genres du film (bit g-1 pour
 * le genre g) ; c'est strictement equivalent a la liste int Genres[] de la
 * version d'origine, pour des ids < 32.
 */
static inline int symbol_of_genres_mask(uint32_t genre_mask,
                                        const int *frequency_of_genre,
                                        int nb_clusters, int profile)
{
    int bits[NB_CLUSTER_GENRES];
    int j, symbol, cluster;

    for (j = 0; j < nb_clusters; j++) {
        bits[j] = 0;
    }

    for (j = 0; j < NB_GENRE_IDS; j++) {
        if ((genre_mask & (1u << j)) == 0u) {
            continue;
        }
        {
            int f = frequency_of_genre[j];
            if (profile == DS_PROFILE_1M) {
                if (f >= 700)      cluster = 1;
                else if (f >= 400) cluster = 2;
                else if (f >= 200) cluster = 3;
                else if (f >= 100) cluster = 4;
                else               cluster = 5;
            } else {
                if (f >= 7000)      cluster = 1;
                else if (f >= 3000) cluster = 2;
                else if (f >= 2000) cluster = 3;
                else if (f >= 1300) cluster = 4;
                else if (f >= 1000) cluster = 5;
                else                cluster = 6;
            }
        }
        if (cluster >= 1 && cluster <= nb_clusters) {
            bits[cluster - 1] = 1;
        }
    }

    symbol = bits[0];
    for (j = 1; j < nb_clusters; j++) {
        symbol = 2 * symbol + bits[j];
    }
    return symbol;
}

#endif /* SYMBOLS_H */
