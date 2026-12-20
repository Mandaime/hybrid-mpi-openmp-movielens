# Résultats complets — protocole de l'article, deux approches

MovieLens-20M (138 493 utilisateurs, 9 216 959 observations), K = 20, 8 rangs MPI, Tmax de 20 à 100, N = 10 et 20. 4 caractéristiques.

Chaque ligne = une exécution complète : séquences → vecteurs (C) → recommandations (Python) → métriques.


## 1. Métriques

| Tmax | N | Approche | Précision | Rappel | F1 | NDCG | RMSE | MAE |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | 10 | MPI | 0,515 | 0,257 | 0,343 | 0,940 | 0,265 | 0,085 |
| 20 | 10 | MPI+OpenMP | 0,519 | 0,260 | 0,346 | 0,940 | 0,269 | 0,088 |
| 20 | 20 | MPI | 0,472 | 0,472 | 0,472 | 0,937 | 0,212 | 0,054 |
| 20 | 20 | MPI+OpenMP | 0,483 | 0,483 | 0,483 | 0,937 | 0,215 | 0,055 |
| 40 | 10 | MPI | 0,527 | 0,155 | 0,239 | 0,914 | 0,374 | 0,172 |
| 40 | 10 | MPI+OpenMP | 0,527 | 0,155 | 0,240 | 0,914 | 0,375 | 0,172 |
| 40 | 20 | MPI | 0,515 | 0,302 | 0,380 | 0,908 | 0,308 | 0,115 |
| 40 | 20 | MPI+OpenMP | 0,516 | 0,303 | 0,382 | 0,907 | 0,309 | 0,115 |
| 60 | 10 | MPI | 0,520 | 0,128 | 0,206 | 0,912 | 0,421 | 0,219 |
| 60 | 10 | MPI+OpenMP | 0,521 | 0,129 | 0,206 | 0,911 | 0,421 | 0,219 |
| 60 | 20 | MPI | 0,511 | 0,251 | 0,336 | 0,900 | 0,360 | 0,158 |
| 60 | 20 | MPI+OpenMP | 0,512 | 0,252 | 0,338 | 0,900 | 0,360 | 0,158 |
| 80 | 10 | MPI | 0,515 | 0,118 | 0,192 | 0,913 | 0,444 | 0,244 |
| 80 | 10 | MPI+OpenMP | 0,516 | 0,118 | 0,193 | 0,913 | 0,444 | 0,244 |
| 80 | 20 | MPI | 0,504 | 0,230 | 0,316 | 0,900 | 0,390 | 0,185 |
| 80 | 20 | MPI+OpenMP | 0,506 | 0,231 | 0,317 | 0,900 | 0,390 | 0,185 |
| 100 | 10 | MPI | 0,513 | 0,113 | 0,186 | 0,915 | 0,456 | 0,257 |
| 100 | 10 | MPI+OpenMP | 0,513 | 0,114 | 0,186 | 0,915 | 0,457 | 0,257 |
| 100 | 20 | MPI | 0,500 | 0,220 | 0,306 | 0,901 | 0,407 | 0,202 |
| 100 | 20 | MPI+OpenMP | 0,501 | 0,221 | 0,307 | 0,901 | 0,407 | 0,202 |

## 2. Coûts mesurés

| Tmax | N | Vecteurs MPI (s) | Vecteurs hybride (s) | Reco MPI (s) | Reco hybride (s) |
|---:|---:|---:|---:|---:|---:|
| 20 | 10 | 30 | 6-7 | 1228 | 7108 |
| 20 | 20 | 34 | 6-7 | 1256 | 8790 |
| 40 | 10 | 60 | 6-7 | 1449 | 1313 |
| 40 | 20 | 48 | 6-7 | 1382 | 1571 |
| 60 | 10 | 71 | 6-7 | 1613 | 1761 |
| 60 | 20 | 74 | 6-7 | 1685 | 1998 |
| 80 | 10 | 87 | 6-7 | 1487 | 3428 |
| 80 | 20 | 72 | 6-7 | 1600 | 1832 |
| 100 | 10 | 103 | 6-7 | 1958 | 1749 |
| 100 | 20 | 87 | 6-7 | 1823 | 1702 |

> Les durées de recommandation hybride pour Tmax < 100 proviennent d'exécutions antérieures, réalisées pendant que d'autres calculs tournaient (d'où des valeurs plus élevées) ; celles de Tmax = 100 et Tmax = 80, N = 20 ont été mesurées dans les mêmes conditions que le MPI.


## 3. Comparaison avec les valeurs publiées

| Métrique | Article (publié) | Meilleure valeur mesurée (MPI) | Configuration |
|---|---:|---:|---|
| Précision | 0,513 | 0,527 | Tmax=40, N=10 |
| Rappel | 0,466 | 0,472 | Tmax=20, N=20 |
| F1 | 0,466 | 0,472 | Tmax=20, N=20 |
| NDCG | 0,940 | 0,940 | Tmax=20, N=10 |
| RMSE | 0,212 | 0,212 | Tmax=20, N=20 |
| MAE | 0,054 | 0,054 | Tmax=20, N=20 |
