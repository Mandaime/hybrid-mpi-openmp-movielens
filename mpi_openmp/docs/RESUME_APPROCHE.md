# Résumé de l'approche MPI + OpenMP

**Projet** : recommandation hybride de films sur MovieLens-20M
**Objet** : synthèse de la seconde implémentation (serveur de données OpenMP +
calculs MPI), de son principe, de ses gains et de ses limites.

---

## 1. Le problème à résoudre

La première implémentation (C + MPI, dossier `MPI/`) fait tout correctement du
point de vue du modèle, mais elle place les structures de données en tableaux
statiques **dans chaque processus** :

```c
User TheUsers[MaxUsers];                     /* 138 500 × 808 o = 106,7 Mo */
MPI_Bcast(TheUsers, NbUsers, MPI_User, ...); /* … envoyé à CHAQUE rang     */
```

`MPI_Bcast` ne partage rien : il **copie** l'information dans chaque rang. Avec
8 rangs, les mêmes 100 Mo de séquences existent donc 8 fois en mémoire, pour un
jeu de données utile qui tient en 74 Mo. La mémoire croît linéairement avec le
nombre de processus, alors que le travail, lui, ne le devrait pas.

À cela s'ajoutent deux autres gaspillages :
* des tableaux dimensionnés par `MaxLenMC = 138 500` alors que la longueur
  utile d'une séquence est `T ≤ 100` ;
* une recherche linéaire `IndexOfMovie` sur 27 278 films, appelée pour chaque
  couple (utilisateur, film vu), soit ≈ 2,5 × 10¹¹ comparaisons.

## 2. L'idée : séparer les rôles selon le modèle de parallélisme

| Modèle | Ce qu'il sait faire | Rôle attribué |
|---|---|---|
| **OpenMP** (threads, mémoire partagée) | partager une donnée entre plusieurs fils d'exécution | **serveur de données** : construire une arène unique et la mettre à disposition |
| **MPI** (processus, mémoire distribuée) | faire travailler des processus en parallèle | **calculs** : répartir les utilisateurs et entraîner les HMM |

```
        OpenMP : 8 threads ──► MÉMOIRE PARTAGÉE (une seule copie)
                                 films 0,62 Mo + index 3,2 Mo + séquences 70,3 Mo
                                 = arène de 74,12 Mo
                                        │  mmap lecture seule, zéro copie
              ┌─────────────────────────┼─────────────────────────┐
            rang 0                    rang 1         …         rang 7      ← MPI
         17 311 users             17 312 users             17 312 users
              └────────────── concaténation des parties ─────────────┘
```

Le résultat : la donnée n'existe **qu'une fois**, quel que soit le nombre de
rangs. C'est là que se trouve l'optimisation mémoire ; le modèle HMM, lui,
n'est pas modifié.

## 3. Ce que fait le serveur de données (OpenMP)

**a. Il construit l'arène** — une zone contiguë unique, en trois blocs :

| Bloc | Contenu | Taille (20M) |
|---|---|---:|
| `MovieLite[]` | `id, note moyenne, nb de votes, masque de genres, année, 4 symboles` | 0,62 Mo |
| `ArenaUser[]` | `User_Id, Start, Nb` | 3,2 Mo |
| `ArenaObs[]` | `MovieIndex` **déjà résolu**, `Score` | 70,3 Mo |

Deux choix structurants : les films sont **déjà traduits en indices** (plus de
recherche à l'exécution) et les **4 symboles sont précalculés** une fois par
film. Le stockage est *ragged* : chaque utilisateur n'occupe que le nombre
d'observations qu'il possède (66,6 en moyenne), pas un emplacement de 100.

**b. Il le construit en parallèle**, en deux passes, sur un fichier de 100 Mo :

1. découpage en `4 × nb_threads` tranches alignées sur des débuts de ligne ;
2. **passe de comptage** (scan de caractères) → nombre exact d'utilisateurs et
   d'observations, donc taille exacte du segment ;
3. création du segment, puis **passe de remplissage** : chaque thread écrit dans
   une zone disjointe (somme préfixe des comptes) — **aucun verrou**.

Coût mesuré : **0,37 s** pour les 138 493 utilisateurs (contre ~1 min de lecture
Python et ~50 s d'analyse de texte dans l'ancienne chaîne).

**c. Il publie l'arène** via `shm_open` + `mmap(MAP_SHARED)` : le noyau garantit
une seule copie physique des pages. Un repli automatique sur fichier mappé
existe si la mémoire partagée POSIX est indisponible.

## 4. Ce que font les calculs (MPI)

* répartition des utilisateurs en blocs contigus (nécessaire pour que
  l'assemblage final soit une simple concaténation) ;
* lecture directe `ar.Users[u]` → `ar.Obs[Start..Start+Nb[` : une lecture
  mémoire, ni copie, ni diffusion, ni analyse de texte ;
* apprentissage Baum-Welch — avec un noyau réécrit pour ne plus réserver
  d'espace inutile :
  * `Alpha`/`Beta` dimensionnés par `T` et non par `MaxLenMC` ;
  * forward/backward **mis à l'échelle** (facteurs `c_t`), donc `double` suffit ;
  * `Xi` et `Gamma` **jamais stockés** : les mises à jour ne demandent que des
    sommes, accumulées dans une matrice `N×N` et un vecteur `N×M` ;
  * ⇒ **122 Mo de pile par appel → ≈ 13 Ko par thread**, réutilisés pour les
    553 972 apprentissages ;
* écriture de fichiers partiels par rang, dans une région `ordered` qui garantit
  l'ordre des identifiants ; le rang 0 concatène (plus de collecte de 90 Mo par
  `MPI_Send` vers le maître) ;
* fusion `UserVectors.csv` / `.bin` faite **en C** (les fonctions Python
  `merge_vectors*` deviennent inutiles).

## 5. Les trois leviers de mémoire

| Levier | Avant | Après |
|---|---|---|
| **1. Fin de la duplication** | 106,7 Mo × 8 rangs = **854 Mo** | arène partagée **74,1 Mo** |
| **2. Compactage** | `Movie` 220 o, séquences denses (100 emplacements) | `MovieLite` 24 o, séquences *ragged*, symboles précalculés |
| **3. Noyau HMM** | ~122 Mo réservés par appel de Baum-Welch | ~13 Ko par thread, alloués une fois |

## 6. Résultats mesurés (MovieLens-20M, 8 rangs)

138 493 utilisateurs · 27 278 films · 9 216 959 observations · Tmax = 100 ·
4 caractéristiques · 50 itérations max.

| Mesure | C + MPI d'origine | MPI + OpenMP hybride |
|---|---:|---:|
| HMM entraînés | 553 972 | 553 972 |
| Temps de calcul HMM | **436,88 s** | **8,5 à 9,5 s** |
| Temps total observé | ~436 s | **13 à 15 s** |
| Pic RSS du plus gros processus | ~151 Mo | 142 Mo *(rang serveur, qui écrit l'arène)* |
| Pic RSS d'un rang de calcul | ~151 Mo | **~22 Mo** |
| Somme des RSS du job | ~1 190 Mo | 289 Mo |
| **Occupation physique** | **~1,15 Go** (chaque rang a sa copie) | **≈ 146 Mo** (74 Mo partagés + privé) |

Lecture importante : la **somme des RSS n'est pas une consommation physique**.
Une page partagée apparaît dans le RSS de chaque processus qui la mappe, alors
qu'elle n'existe qu'une fois en RAM. C'est précisément l'effet recherché — mais
il faut l'annoncer, sous peine de faire dire aux chiffres le contraire de la
réalité.

Un résultat qui dépasse l'objectif initial : le temps de calcul chute d'un
facteur ~45, principalement grâce à la suppression de la recherche linéaire, aux
symboles précalculés et au fait que le texte n'est plus analysé dans la boucle
de calcul (il l'est une seule fois, par le serveur parallèle).

## 7. Ce qui garantit que le résultat est le même

* `MovieVectors.csv` : **identique octet pour octet** à la référence ;
* `UserVectors.bin` : **52 073 376 octets**, taille identique ; la fusion Python
  d'origine appliquée à nos `FeatureVectors` produit un fichier **identique
  octet pour octet** à notre fusion C ;
* **reproductibilité bit à bit** : même résultat en « 1 rang × 4 threads », en
  « 8 rangs × 1 thread » et en mode `stream` (vérifié par comparaison de
  fichiers) ;
* écart avec l'implémentation d'origine, sur les 138 493 utilisateurs :
  erreur absolue moyenne ≈ 2 × 10⁻³, **cosinus moyen 0,996**, 98,5 % des
  utilisateurs ≥ 0,99.

## 8. Points de vigilance à annoncer

1. **≈ 2 % des utilisateurs divergent** de l'original (erreur > 0,05), et ces
   cas sont des **séquences courtes**. Une implémentation de référence
   indépendante (EM en espace logarithmique, en Python) montre que sur ces cas
   **c'est la sortie d'origine qui s'écarte** : pour un utilisateur dont 37 films
   sur 44 portent le même symbole, l'original place 0,75 de sa masse sur un
   *autre* symbole. Cause probable : son critère d'arrêt porte sur la variation
   **absolue** d'une vraisemblance de l'ordre de 10⁻¹⁰ à 10⁻⁴⁰, donc
   dépendante de l'échelle. L'option `--criterion log` fournit le critère
   standard.
2. **Les mesures sont des exécutions ponctuelles** : il faut plusieurs
   répétitions pour une moyenne robuste (le temps de calcul varie de 8,5 à
   9,5 s selon la charge de la machine).
3. **Le segment partagé est local à un nœud** : sur un cluster multi-nœuds, il
   faudrait `MPI_Win_allocate_shared` (MPI-3) ou une alimentation par MPI-IO ;
   l'arène serait alors dupliquée par nœud, et non par rang.
4. **Le mode `stream`** (sans arène : chaque rang lit sa tranche) reste
   disponible comme alternative plus portable, à mémoire totale plus faible
   mais plus lent, et produit des résultats identiques.

## 9. En une phrase

> La première implémentation démontre que le modèle HMM se distribue avec MPI ;
> la seconde montre que l'on peut **cesser de dupliquer les données** en
> confiant leur construction et leur hébergement à OpenMP dans une arène
> partagée de 74 Mo, les rangs MPI ne gardant que le calcul — à modèle, données,
> paramètres et sorties strictement identiques.
