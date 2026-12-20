# Approche MPI — version portable macOS / Linux

Cette version est implementee en C avec MPI. Le rang principal lit les donnees
et les diffuse aux autres rangs ; chaque rang traite ensuite une partie des
utilisateurs et apprend leurs HMM. Les donnees sont donc presentes dans chaque
processus MPI.

Le fichier `method_hybrid_para.c` de ce dossier est la variante portable
utilisee sur macOS : il n'inclut pas les en-tetes Windows et se compile avec
`mpicc` (Open MPI ou MPICH). La variante macOS originale se trouve dans
`memoire/20M_para/`.

## Sources

- `method_hybrid_para.c` : orchestration MPI et repartition des utilisateurs ;
- `method_CB.h` : discretisation des caracteristiques, chaines utilisateur et
  initialisation des HMM ;
- `method_CF.h` : structures utilisateur/film et lecture des donnees ;
- `hmm.h` : operations et apprentissage HMM ;
- `mpi_data_types.h` : types MPI personnalises ;
- `OtherFiles/freq_genres.txt` : frequences auxiliaires des genres.

Les fichiers de donnees MovieLens et les scripts Python ne sont pas copies.
Utiliser ceux du projet d'origine dans `../memoire/20M_para/`.

## Compilation

Installer une implementation MPI (Open MPI ou MPICH), puis compiler depuis ce
dossier :

```sh
make            # ou : mpicc -O2 -o method_hybrid_para method_hybrid_para.c
```

Sur macOS uniquement, ajouter la pile de 512 Mo (le `Makefile` le fait tout
seul) : `mpicc -O2 -Wl,-stack_size,0x20000000 -o method_hybrid_para ...`.
Sur macOS, si `mpicc` s'appuie sur Apple clang (sans OpenMP), utiliser
`OMPI_CC=gcc-16` (GCC Homebrew).

Le parametre de pile de 512 Mo est necessaire aux tableaux statiques de cette
version. L'executable est lance avec `mpiexec` :

```sh
mpiexec -n 8 ./method_hybrid_para 100 50 0 \
  ../memoire/20M_para/movies.data \
  ../memoire/20M_para/recent_users_seq.txt 4
```

Les arguments correspondent a la longueur maximale de sequence, au nombre
d'iterations, au drapeau de sauvegarde des HMM, au fichier des films, au fichier
des sequences et au nombre de caracteristiques.

La source conserve egalement une commande de compilation Windows en commentaire.
Cette implementation sert de reference pour la comparaison avec l'approche
hybride MPI + OpenMP.
