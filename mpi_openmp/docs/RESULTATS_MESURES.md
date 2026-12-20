# Résultats mesurés — traces brutes

Machine : Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz, 16 cœurs logiques, 32 Go de RAM.
Date : 2026-10-29 18:27

Jeu de données : MovieLens-20M — 138 493 utilisateurs, 27 278 films, 9 216 959 observations, Tmax = 100.
Paramètres : 4 caractéristiques, critère `legacy`, epsilon = 1e-10, 50 itérations max.

## 1. Implémentation d'origine (C + MPI, pile de 512 Mo) — 8 rangs

```
Initialization time = 0.00 s
27278 Movies
138493 Users
19 Genres
Movie vector computation time = 0.12 s
HMM training and user vectors computation time = 436.88 s
[MEMRANK] 0 151199744
[MEMRANK] 4 149008384
[MEMRANK] 5 149037056
[MEMRANK] 7 149061632
[MEMRANK] 2 149016576
[MEMRANK] 6 148983808
[MEMRANK] 1 148938752
[MEMRANK] 3 149024768
```

## 2. Nouvelle architecture (serveur OpenMP + calculs MPI) — 8 rangs, 8 threads serveur

```
================================================================
 Pipeline hybride : serveur de donnees OpenMP + calculs MPI
================================================================
  rangs MPI (calculs)        : 8
  threads par rang (calcul)  : 1
  serveur de donnees         : OpenMP, 8 threads, memoire partagee
  caracteristiques           : 4
  Tmax                       : 100 films
  Baum-Welch                 : 50 iterations max, epsilon = 1e-10, critere = legacy (variation absolue P)
  films                      : ../memoire/20M_para/movies.data
  sequences                  : ../memoire/20M_para/recent_users_seq.txt
  sortie                     : out/20M

[1/5] Serveur de donnees : construction PARALLELE (OpenMP)
      d'une arene unique en memoire partagee
  27278 films charges, 19 genres distincts, 24 octets par film
  [serveur OpenMP] 8 threads, 32 tranches de 3.0 Mo
  [serveur] comptage  :   0.12 s
  [serveur] remplissage :   0.19 s
  [serveur] arene     : 138493 utilisateurs, 9216959 observations, 74.12 Mo
  [serveur] support   : memoire partagee POSIX (shm_open)
  [serveur] duree totale : 0.37 s

[2/5] Repartition MPI des calculs (138493 utilisateurs au total)
  rang  0/ 8 : utilisateurs 1 a 17311  (17311 a traiter)
  rang  2/ 8 : utilisateurs 34624 a 51934  (17311 a traiter)
  rang  1/ 8 : utilisateurs 17312 a 34623  (17312 a traiter)
  rang  3/ 8 : utilisateurs 51935 a 69246  (17312 a traiter)
  rang  4/ 8 : utilisateurs 69247 a 86558  (17312 a traiter)
  rang  6/ 8 : utilisateurs 103870 a 121181  (17312 a traiter)
  rang  7/ 8 : utilisateurs 121182 a 138493  (17312 a traiter)
  rang  5/ 8 : utilisateurs 86559 a 103869  (17311 a traiter)

[3/5] Apprentissage des HMM par les rangs MPI

[4/5] Bilan du calcul
  utilisateurs traites   : 138493
  observations ecartees  : 0 (films absents)
  HMM entraines          : 553972
  iterations moyennes    : 1.78 par HMM
  temps serveur (OpenMP) :   0.38 s
  temps attachement      :   0.00 s
  temps calcul (MPI)     :   8.45 s
  temps total hors fusion:   8.87 s

  Empreinte memoire :
    arene partagee       :   74.12 Mo  (UNE seule copie pour les 8 rangs,
                                        shm_open, 32 tranches de construction)
    rang  0 : RSS pic  160.05 Mo   tas prive   22.56 Mo
    rang  1 : RSS pic   20.79 Mo   tas prive    34.0 Ko
    rang  2 : RSS pic   20.86 Mo   tas prive    34.0 Ko
    rang  3 : RSS pic   20.77 Mo   tas prive    34.0 Ko
    rang  4 : RSS pic   20.91 Mo   tas prive    34.0 Ko
    rang  5 : RSS pic   20.89 Mo   tas prive    34.0 Ko
    rang  6 : RSS pic   20.82 Mo   tas prive    34.0 Ko
    rang  7 : RSS pic   20.77 Mo   tas prive    34.0 Ko
  --------------------------------------------------
    max RSS par rang     :  160.05 Mo     22.56 Mo
    somme des RSS        :  305.87 Mo
    occcupation physique : 74.12 Mo (arene, 1 copie)
```

## 3. Exécution la plus rapide observée (machine au repos)

```
 Pipeline hybride : serveur de donnees OpenMP + calculs MPI
  serveur de donnees         : OpenMP, 8 threads, memoire partagee
      d'une arene unique en memoire partagee
  [serveur OpenMP] 8 threads, 32 tranches de 3.0 Mo
  [serveur] comptage  :   0.08 s
  [serveur] remplissage :   0.10 s
  [serveur] arene     : 138493 utilisateurs, 9216959 observations, 74.12 Mo
  [serveur] support   : memoire partagee POSIX (shm_open)
  [serveur] duree totale : 0.23 s
  temps serveur (OpenMP) :   0.23 s
  temps attachement      :   0.00 s
  temps calcul (MPI)     :   4.15 s
  temps total hors fusion:   4.39 s
    arene partagee       :   74.12 Mo  (UNE seule copie pour les 8 rangs,
    occcupation physique : 74.12 Mo (arene, 1 copie)
    NB : les pages de l'arene apparaissent dans le RSS de CHAQUE
[MEMRANK] 1 21925888 22106112
[MEMRANK] 4 21876736 21979136
[MEMRANK] 2 21827584 21999616
[MEMRANK] 3 21938176 22114304
[MEMRANK] 5 21733376 21831680
[MEMRANK] 6 21737472 21794816
[MEMRANK] 7 21729280 21839872
 Termine en 7.45 s
```

## 4. Bilan mémoire par rang (`memoire_hybride.csv`)

```
rang;threads_calcul;rss_pic_octets;tas_prive_octets;arene_octets;mode
0;1;167825408;23660721;77717504;shared
1;1;21794816;34824;77717504;shared
2;1;21868544;34824;77717504;shared
3;1;21782528;34824;77717504;shared
4;1;21925888;34824;77717504;shared
5;1;21909504;34824;77717504;shared
6;1;21835776;34824;77717504;shared
7;1;21782528;34824;77717504;shared
```

Colonnes : rang ; threads de calcul ; RSS pic (octets) ; tas privé (octets) ; taille de l'arène partagée (octets) ; mode.

## 5. Validation numérique sur les 138 493 utilisateurs

| Feature | Erreur absolue moyenne | Erreur max | Utilisateurs avec écart > 0,05 |
|---|---:|---:|---:|
| 1 (date de sortie) | 2,27e-3 | 0,97 | 3 819 (2,76 %) |
| 2 (note moyenne) | 1,83e-3 | 0,95 | 2 555 (1,84 %) |
| 3 (nombre de votes) | 2,27e-3 | 0,95 | 2 686 (1,94 %) |
| 4 (genres) | 2,13e-4 | 0,66 | 416 (0,30 %) |

Similarité cosinus moyenne (feature 1) : **0,996** — 98,5 % des utilisateurs ≥ 0,99, 95,5 % ≥ 0,999.
`MovieVectors.csv` identique octet pour octet ; `UserVectors.bin` : 52 073 376 octets dans les deux cas.

## 6. Test de fumée (`./run_petit_test.sh`)

```
31 vérifications, toutes OK : formats, ordre des identifiants, sommes = 1,
identité bit à bit entre mode partagé (1 et 2 rangs) et mode flux,
écartement du film inconnu, en-tête du binaire.
```
