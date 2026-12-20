# Serveur de données OpenMP + calculs MPI

> Optimisation de l'utilisation de la mémoire à l'exécution du calcul des
> vecteurs de caractéristiques des utilisateurs (MovieLens-20M, Baum-Welch).
>
> Dossier `20M_hybride_omp/` — autonome, ne modifie ni `memoire/20M_para/`
> ni `20M_para/`.

---

## 1. Architecture : qui fait quoi

L'idée directrice est la suivante :

* **OpenMP = serveur de données.** Plusieurs *threads* partagent la même
  mémoire : ils construisent, en parallèle, **une structure de données unique**
  placée dans un segment de **mémoire partagée**. Cette structure contient tout
  le jeu de données (table des films + séquences de tous les utilisateurs).
  Elle n'existe **qu'une seule fois** en RAM.
* **MPI = calculs.** Les *processus* MPI se partagent les utilisateurs. Chacun
  lit directement dans l'arène partagée — sans copie, sans diffusion, sans
  analyse de texte — et entraîne ses HMM (Baum-Welch).

```
                 ┌──────────────────────────────────────────────┐
   OpenMP        │  MÉMOIRE PARTAGÉE : une seule copie          │
   (serveur)     │  ┌────────────┐ ┌────────────────────────┐   │
   8 threads ───►│  │ table des  │ │ séquences de 138 493   │   │
   construisent  │  │ films      │ │ utilisateurs résolues  │   │
   en parallèle  │  │ 0,65 Mo    │ │ 73,7 Mo                │   │
                 │  └────────────┘ └────────────────────────┘   │
                 └───────▲──────────────▲──────────▲────────────┘
                         │ mmap lecture seule (0 copie)        │
                 ┌───────┴──┐   ┌───────┴──┐   ┌───┴──────┐
   MPI           │  rang 0  │   │  rang 1  │ … │  rang 7  │
   (calculs)     │ users    │   │ users    │   │ users    │
                 │ 1..17311 │   │ 17312..  │   │ …138493  │
                 └────┬─────┘   └────┬─────┘   └────┬─────┘
                      │ part0.dat    │ part1.dat    │ part7.dat
                      └──────────────┴──────────────┘
                          concaténation (ordre des ids)
```

### Pourquoi cette séparation économise de la mémoire

C'est le cœur de l'argument. Dans l'implémentation d'origine, **chaque rang
MPI détient sa propre copie privée du jeu de données** :

```c
User TheUsers[MaxUsers];                    /* 138 500 × 808 o = 106,7 Mo */
MPI_Bcast(TheUsers, NbUsers, MPI_User, ...); /* …envoyé à CHAQUE rang     */
```

Avec 8 rangs : **854 Mo de données dupliquées**, alors que le jeu de données
utile tient en 74 Mo. Avec le serveur de données partagé, la même donnée est
écrite une fois et tous les processus la lisent : **74 Mo, une seule fois**,
quel que soit le nombre de rangs. Le poste « données » est divisé par 11,5
sur 8 rangs (et le serait par 46 sur 32 rangs, alors que la version d'origine
continuerait à croître linéairement).

---

## 2. Le serveur de données (OpenMP)

Code : `src/arena.c` (`arena_build`), `src/shm_store.c`.

### 2.1 Ce qu'il construit : l'arène

Une seule zone contiguë, décrite par un en-tête :

| Zone | Contenu | Taille (MovieLens-20M) |
|---|---|---:|
| `ArenaHeader` | magic, versions, dimensions, offsets, statistiques | 88 o |
| `MovieLite[nb_films]` | `id, vote_avg, vote_count, genre_mask, release_date, Sym[4]` | 27 278 × 24 o = **0,65 Mo** |
| `ArenaUser[nb_users]` | `User_Id, Start, Nb, NbDropped` | 138 493 × 24 o = **3,3 Mo** |
| `ArenaObs[total_obs]` | `MovieIndex, Score` | 9 216 959 × 8 o = **73,7 Mo** |
| | **total** | **74,12 Mo** |

Deux points importants :

1. **Les films sont déjà résolus en indices.** Le serveur traduit une fois pour
   toutes `movie_id → index` ; les rangs de calcul n'ont donc plus ni table de
   hachage ni recherche.
2. **Les 4 symboles sont précalculés** (`Sym[4]`) : date de sortie, note
   moyenne, nombre de votes, genres. Le calcul ne fait plus qu'une lecture.
3. **Stockage compact (ragged)** : chaque utilisateur n'occupe que le nombre
   d'observations qu'il possède réellement (66,6 en moyenne), au lieu d'un
   emplacement de 100 réservé. D'où 74 Mo au lieu de 111 Mo pour la même
   information.

### 2.2 Construction en parallèle : deux passes OpenMP

Le fichier texte fait 100 Mo ; il serait absurde de le laisser analyser par un
seul thread. La construction est donc elle-même parallèle :

**Passe 0 — découpage.** Le fichier est découpé en `4 × nb_threads` tranches
(32 tranches de 3 Mo pour 8 threads), chaque borne étant alignée sur un début
de ligne.

**Passe 1 — comptage（scan de caractères, sans analyse de nombres).**
Chaque thread compte, dans sa tranche, le nombre de lignes non vides (= d'
utilisateurs) et de `(`(= d'observations). Une simple somme donne le nombre
d'utilisateurs et d'observations, donc **la taille exacte du segment à créer**.
Aucune structure intermédiaire n'est nécessaire.

**Passe 2 — remplissage.** Chaque thread ré-analyse sa tranche et écrit
directement dans l'arène, à la place qui lui est réservée par la somme
préfixe des comptes : `Users[u]` et `Obs[obs_base..[`. Les threads écrivent
dans des zones **disjointes** de la mémoire partagée : aucun verrou, aucune
réduction.

Coût mesuré sur MovieLens-20M complet (8 threads) :

```
[serveur OpenMP] 8 threads, 32 tranches de 3.0 Mo
[serveur] comptage    : 0.12 s
[serveur] remplissage : 0.19 s
[serveur] arene       : 138493 utilisateurs, 9216959 observations, 74.12 Mo
[serveur] support     : memoire partagee POSIX (shm_open)
[serveur] duree totale: 0.37 s
```

### 2.3 Le support partagé

`shm_open` + `ftruncate` + `mmap(MAP_SHARED)` : le noyau garantit **une seule
copie physique** des pages, quel que soit le nombre de processus qui les
mappent. Le serveur écrit, se détache, et les rangs se contentent d'attacher
le segment en `PROT_READ` (impossible de corrompre la donnée par accident).

Un **repli automatique** existe si `shm_open` est indisponible (conteneur
restrictif) : un fichier temporaire mappé en `MAP_SHARED`, partagé par le
cache de pages du noyau — même résultat sur une même machine.

**Portée.** La mémoire partagée POSIX est strictement **locale à un nœud**
(mono-machine ici). Sur un vrai cluster multi-nœuds, il faudrait :

* soit un segment partagé **par nœud** (`MPI_Win_allocate_shared`, MPI-3),
  chaque nœud construisant ou recevant sa copie — l'arène étant alors dupliquée
  `nombre_de_nœuds` fois au lieu de `nombre_de_rangs` fois ;
* soit un service de données par nœud alimenté par MPI-IO.

Le gain de principe (ne plus dupliquer par processus) est le même.

---

## 3. Les calculs (MPI)

Code : `src/main_hybride.c`, `src/hmm_core.c`.

### 3.1 Partition et accès

Les `NbUsers` utilisateurs sont répartis en blocs contigus
(`[r·N/P, (r+1)·N/P)`) : c'est ce qui permet ensuite d'assembler les résultats
par simple concaténation. Chaque rang lit `ar.Users[u]` puis
`ar.Obs[Start .. Start+Nb[` — une lecture mémoire, pas une entrée/sortie.

### 3.2 Baum-Welch en O(T·N + N² + N·M)

Trois transformations, à résultat mathématique identique.

**(a) Dimensionner par `T`, pas par `MaxLenMC`.** L'original déclarait
`long double Alpha[MaxLenMC][MaxStates]` avec `MaxLenMC = 138500`, alors que
`T = nombre de films vus ≤ 100` : **99,93 % de ces tableaux ne servait jamais**.
Ici `Alpha`/`Beta` sont `double[T][5]`, alloués une fois par thread.

**(b) Forward/Backward mis à l'échelle** (Rabiner, éq. 91) : `α̂_t` est divisé
par sa somme `c_t` à chaque pas, et `log P(O|λ) = Σ_t log c_t`. Plus de
sous-dépassement, donc `double` (8 o) suffit là où l'original utilisait
`long double` (16 o).

**(c) Ne jamais stocker `Xi` ni `Gamma`.** Les mises à jour ne demandent que
des sommes :

$$\hat a_{ij}=\frac{\sum_{t<T-1}\xi_t(i,j)}{\sum_{t<T}\gamma_t(i)}
\qquad
\hat b_j(k)=\frac{\sum_{t:\,o_t=k}\gamma_t(j)}{\sum_{t<T}\gamma_t(j)}
\qquad
\hat\pi_i=\gamma_1(i)$$

avec $\gamma_t(i)=\hat\alpha_t(i)\hat\beta_t(i)$ et
$\xi_t(i,j)\propto\hat\alpha_t(i)a_{ij}b_j(o_{t+1})\hat\beta_{t+1}(j)$
(chacun normalisé par observation). On accumule donc dans une matrice `N×N`
(200 o) et un vecteur `N×M` (2,5 Ko) au fil de l'eau.

| Tableau | Original | Nouveau |
|---|---|---|
| Forward | `long double [138500][5]` (11,1 Mo) | `double [T][5]` (4,0 Ko) |
| Backward | `long double [138500][5]` (11,1 Mo) | `double [T][5]` (4,0 Ko) |
| Tampons F/B | `long double [138500][5]` × 2 (22,2 Mo) | `double [T][5]` × 2 (8,0 Ko) |
| Gamma | `long double [138500][5]` (11,1 Mo) | supprimé (accumulé) |
| Xi | `long double [138500][5][5]` (**55,4 Mo**) | supprimé (`N×N` = 200 o) |
| **par appel de Baum-Welch** | **≈ 122 Mo** | **≈ 13 Ko** |

Cet espace est alloué **une fois par thread** et réutilisé pour les
**553 972** apprentissages de l'exécution complète.

### 3.3 Écriture sans goulot d'étranglement

Chaque rang écrit ses propres fichiers partiels
(`parts/FeatureVectors_CB_f.part<rang>.dat`) dans une région `ordered` (qui
garantit l'ordre des identifiants). Comme les tranches sont contiguës et
ordonnées par rang, l'assemblage est une **concaténation** : ni tri, ni
`MPI_Gather` de 90 Mo vers le maître, ni écriture sérialisée par le rang 0.

La fusion `UserVectors.csv` / `UserVectors.bin` (auparavant en Python, en
chargeant les 4 fichiers en listes) est faite **en C** (`src/merge.c`) en deux
passages linéaires, avec pour seule mémoire les 138 493 identifiants (0,55 Mo).

---

## 4. Choix numériques

### 4.1 Critère de convergence

L'original arrête l'EM quand la **variation absolue** de $P(O\mid\lambda)$
passe sous `epsilon = 1e-10`. Ce critère dépend de l'échelle : comme
$P(O\mid\lambda)$ vaut $10^{-10}$ à $10^{-40}$ selon la longueur de la
séquence, le test ne mesure pas la même chose selon les utilisateurs.

| Mode | Condition d'arrêt | Itérations moyennes (20M) | Usage |
|---|---|---:|---|
| `--criterion legacy` (défaut) | `exp(logP_new) − exp(logP_old) > epsilon` | **1,78** | même travail effectif que l'original → comparaison équitable |
| `--criterion log` | `logP_new − logP_old > epsilon` | **≈ 46** | convergence réelle de l'EM |

### 4.2 Observations non résolues

Si un film noté est absent de `movies.data`, l'original laisse l'observation
**non initialisée** (état écrit, symbole non) puis passe à Baum-Welch une
séquence de longueur incluant cette valeur résiduelle. Ici, l'observation est
**écartée** (état et symbole ensemble) au moment de la construction de l'arène,
et le nombre d'écarts est publié (`ArenaHeader.DroppedCount`). Sur
MovieLens-20M filtré : **0**.

### 4.3 `double` + mise à l'échelle

Sûr grâce au point (b) ci-dessus ; divise aussi par deux la taille des tableaux
et permet la vectorisation.

---

## 5. Validation

### 5.1 Sorties structurellement identiques

| Fichier | Résultat |
|---|---|
| `MovieVectors.csv` | **identique octet pour octet** à la référence (27 278 films) |
| `FeatureVectors_CB_{1..4}.dat` | 138 493 lignes, mêmes identifiants, même ordre, même format `%g` |
| `UserVectors.bin` | **52 073 376 octets**, taille identique à la référence |
| `MCsFile_CB_1.txt` | chaînes de Markov identiques (états et symboles vérifiés utilisateur par utilisateur) |

### 5.2 Reproductibilité

Résultat **bit à bit identique** quelle que soit la répartition :

* mode partagé (8 rangs × 1 thread) ≡ mode flux (2 rangs) ≡ 1 rang × 4 threads ;
* les quatre fichiers de caractéristiques sont identiques entre
  « 1 rang × 4 threads » et « 4 rangs × 2 threads ».

Chaque utilisateur est traité intégralement par un seul thread : aucune somme
partielle répartie, donc aucune variabilité de réduction flottante.

### 5.3 Écart avec l'implémentation d'origine — 138 493 utilisateurs

| Feature | Erreur absolue moyenne | Erreur max | Utilisateurs avec écart > 0,05 |
|---|---:|---:|---:|
| 1 (date de sortie) | 2,27 × 10⁻³ | 0,97 | 3 819 (2,76 %) |
| 2 (note moyenne) | 1,83 × 10⁻³ | 0,95 | 2 555 (1,84 %) |
| 3 (nombre de votes) | 2,27 × 10⁻³ | 0,95 | 2 686 (1,94 %) |
| 4 (genres) | 2,13 × 10⁻⁴ | 0,66 | 416 (0,30 %) |

Similarité cosinus (feature 1) : **0,996** en moyenne ; **98,5 %** des
utilisateurs ≥ 0,99 et **95,5 %** ≥ 0,999.

Les écarts se concentrent sur les **séquences courtes**. Une implémentation de
référence indépendante (EM en espace logarithmique, écrite en Python pour ce
contrôle) montre que sur ces utilisateurs **c'est la sortie d'origine qui
s'écarte** :

| Utilisateur | T | Référence Python | Nouvelle implémentation | Original |
|---|---:|---|---|---|
| 481 | 44 | dominante 0,841 (symbole 4) | 0,790 (symbole 4) | 0,750 sur un **autre** symbole ✗ |
| 362 | 20 | dominante 0,527 (symbole 5) | 0,447 (symbole 5) | symbole 5 **absent** ✗ |
| 1 | 100 | 0,184 / 0,203 / 0,202 | 0,189 / 0,200 / 0,200 | 0,190 / 0,200 / 0,200 ✓ |

Pour l'utilisateur 481, dont 37 films sur 44 portent le même symbole, la sortie
d'origine ne peut pas être le résultat de l'EM sur cette séquence.

> **Conséquence** : le remplacement est sans effet visible sur les
> utilisateurs à historique long (66,6 films en moyenne), mais les métriques de
> recommandation peuvent varier pour les utilisateurs à historique court. À
> mentionner dans le mémoire ; le mode `--criterion log` (critère standard) est
> l'option la plus défendable si l'on veut aligner sur la référence
> indépendante.

---

## 6. Résultats mesurés

Machine : 16 cœurs logiques, 32 Go de RAM. MovieLens-20M complet
(138 493 utilisateurs, 27 278 films, 9 216 959 observations),
`Tmax = 100`, 4 caractéristiques, 50 itérations max, `epsilon = 1e-10`,
critère `legacy`, 8 rangs MPI, 8 threads serveur.

### 6.1 Temps

| Phase | Ancienne (C + MPI) | Nouvelle |
|---|---:|---:|
| Lecture des films + `MovieVectors.csv` | 0,12 s | inclus serveur |
| Construction du serveur de données (OpenMP) | — | **0,37 s** |
| Apprentissage des HMM | **436,88 s** | **8,45 s** (calcul MPI) |
| Fusion → `UserVectors.csv` / `.bin` | (en Python, hors mesure) | 3,1 s |
| **Total** | **436,9 s** | **7,5 à 13 s** |

L'accélération (~30× à 50×) vient de trois facteurs cumulés : suppression de la
recherche linéaire `IndexOfMovie` (≈ 2,5 × 10¹¹ comparaisons), symboles
précalculés une fois par film, et suppression de l'analyse de texte dans la
boucle de calcul (le texte n'est lu qu'une fois, par le serveur parallèle).

### 6.2 Mémoire

| Poste | Ancienne | Nouvelle |
|---|---:|---:|
| Données détenues par rang | **106,7 Mo** (copie privée de `TheUsers`) | **0** (accès direct à l'arène) |
| Données dupliquées sur 8 rangs | **854 Mo** | **74,1 Mo** (une seule copie) |
| Tableaux de Baum-Welch | 122 Mo réservés par appel | 13 Ko par thread, réutilisés |
| Tas privé mesuré par rang | ~135 Mo (statique) | **34 Ko** (rangs de calcul) |
| Pic RSS par processus | **144,2 Mo** (chaque rang) | 21,9 Mo (rangs de calcul) — 167 Mo (rang serveur, qui écrit l'arène) |
| Somme des RSS du job | 1 138,9 Mo | 303 Mo *(compte les pages partagées 8 fois)* |
| **Occupation physique du job** | **1,13 Go** | **≈ 146 Mo** |

Lecture des deux dernières lignes : la somme des RSS n'est **pas** une
consommation physique, car une page partagée apparaît dans le RSS de chaque
processus qui la mappe. Physiquement, l'arène n'existe qu'une fois (74,1 Mo) ;
il faut y ajouter la mémoire privée de chaque rang (~9 Mo de bibliothèques MPI
et de tas), soit ≈ 146 Mo au total — **environ 8× moins que l'original**, avec
un écart qui augmente linéairement avec le nombre de rangs.

Le pic de 167 Mo du **rang serveur** n'est pas une duplication : c'est
l'écriture de l'arène partagée elle-même (74 Mo) au moment de sa construction,
plus la fusion finale. Les rangs de calcul, eux, ne dépassent pas 22 Mo.

---

## 7. Le mode flux (`--data-mode stream`) : l'alternative

Le programme conserve un second mode, sans mémoire partagée : chaque rang lit
**uniquement sa tranche** du fichier texte (index de points de reprise, tampon
de quelques centaines d'utilisateurs). Résultats **bit à bit identiques**.

| | `shared` (défaut) | `stream` |
|---|---|---|
| Rôle d'OpenMP | serveur de données (construction parallèle) | aucun |
| Données en RAM | 74 Mo partagés (1 copie) | ~1 Mo de tampon par rang |
| Analyse du texte | 1 fois, en parallèle | par chaque rang, sur sa tranche |
| Calcul (8 rangs) | 8,45 s | 12,5 s |
| Portée | un nœud (mémoire partagée) | multi-nœuds sans changement |

Le mode `stream` consomme moins de mémoire *totale* ; le mode `shared` est plus
rapide et c'est l'architecture demandée. Les deux sont fournis pour permettre
la comparaison dans le mémoire.

---

## 8. Limites et prolongements

1. **Portée mono-nœud du segment partagé.** Sur un cluster, remplacer
   `shm_open` par `MPI_Win_allocate_shared` (MPI-3) pour obtenir un segment
   partagé par nœud, ou alimenter chaque nœud par MPI-IO.
2. **Le rang serveur paie la construction.** Il porte le pic d'écriture de
   l'arène. Une variante serait un processus serveur distinct (le segment
   survit à la mort de son créateur), ou une construction répartie sur tous les
   rangs dans le segment partagé.
3. **L'étape Python de recommandation n'est pas portée.** La fusion des
   vecteurs l'est désormais (`--merge 1`), mais le k-NN et les métriques
   restent en Python/`mpi4py` (avec `mmap` des 50 Mo de `UserVectors.bin`).
   Un portage en C supprimerait les pics mémoire de `cKDTree`.
4. **Grain de parallélisme statique.** Le découpage par tranches contiguës est
   nécessaire à l'ordre des sorties ; un vol de travail dynamique
   (`MPI_Win_lock` / `fetch_and_add` sur un compteur) équilibrerait mieux les
   rangs si la charge par utilisateur devenait très hétérogène.
5. **Parallélisme intra-HMM.** Avec `Xi` accumulé en `N×N`, le forward/backward
   reste séquentiel en temps ; des bandes de temps parallèles deviendraient
   utiles pour des séquences très longues.
