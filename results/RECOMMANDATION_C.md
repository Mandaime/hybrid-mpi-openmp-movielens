# Étape de recommandation portée en C (remplace Python)

Programme : `MPI_OpenMP/src/reco_c.c` (MPI + OpenMP), binaire `MPI_OpenMP/reco_c`
(`make reco`). Il reproduit le script `movie_recommandation_para.py` :
k-NN exact L1 (K=20), recommandations initiales, importance, score prédit,
métriques.

## Validation (mêmes données, même K, même N)

| Jeu | Métrique | Python | C |
|---|---:|---:|---:|
| 1M | PREC | 0,230 | **0,230** |
| 1M | REC | 0,036 | **0,036** |
| 1M | F1 | 0,062 | **0,062** |
| 1M | RMSE | 0,734 | **0,734** |
| 1M | MAE | 0,561 | **0,561** |
| 1M | NDCG | 0,939 | **0,939** |
| 20M | PREC | 0,513 | **0,513** |
| 20M | REC | 0,113 | **0,113** |
| 20M | F1 | 0,186 | **0,186** |
| 20M | RMSE | 0,456 | **0,456** |
| 20M | MAE | 0,257 | **0,257** |
| 20M | NDCG | 0,915 | **0,915** |

Recommandations : 138 491 lignes identiques sur 138 493 (2 utilisateurs
départagés différemment à importance égale) ; 6 039 sur 6 040 en 1M.

## Temps (MovieLens-20M, Tmax=100, K=20, N=10, 8 rangs)

| Étape | Python | C | Gain |
|---|---:|---:|---:|
| construction du fichier de vecteurs | 10,7 s | — (déjà en C : fusion) | |
| **k-NN** | **1 514 s** | **148 s** | **×10,2** |
| **recommandation + scores + métriques** | **425 s** (344 + 81) | **13 s** | **×33** |
| **total** | **1 950 s** | **165 s** | **×11,8** |

1M : 27 s (Python) → 1,3 s de calcul (C), total 4 s processus lancé.

## Chaîne complète sur 20M (Tmax=100, N=10)

| Étape | C + MPI initial | Python | Hybride + C |
|---|---:|---:|---:|
| vecteurs (HMM) | 103 s | (6 s hybride) | 6 s |
| k-NN + recommandation + métriques | 1 950 s | 1 950 s | 165 s |
| **total** | **2 061 s** | — | **171 s** |

Soit **×12** par rapport à l'implémentation MPI initiale et **×11,4** par rapport à
l'hybride avec recommandation Python. Les métriques restent identiques.

## Limites

- L'écart de 2 utilisateurs (20M) vient de l'ordre des films à importance
  égale (tri par identifiant dans le script Python, même règle en C, mais
  les sommes flottantes diffèrent au dernier bit).
- Le k-NN du C est en force brute optimisée (blocs de requêtes, AVX, MPI +
  OpenMP) : 10× plus rapide que cKDTree sur 93 dimensions.
