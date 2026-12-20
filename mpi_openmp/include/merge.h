/*
 * merge.h -- Reconstruction des vecteurs utilisateurs finaux, en C
 * ----------------------------------------------------------------
 * Remplace les fonctions Python merge_vectors() / merge_vectors_bin()
 * (movie_recommandation_para.py) :
 *   - 4 fichiers FeatureVectors_CB_f.dat  ("uid,[v,v,...]")
 *     -> UserVectors.csv   ("uid,v,v,..." toutes features a la suite)
 *     -> UserVectors.bin   ([n int32][dim int32][ids int32 x n][X float32 n x dim])
 *
 * Traitement en DEUX passages lineaires : la memoire necessaire est celle
 * des identifiants (n x 4 octets) et de deux lignes de texte, au lieu du
 * chargement integral des 4 fichiers en listes Python.
 */
#ifndef MERGE_H
#define MERGE_H

int merge_feature_vectors(const char **dat_files, int nb_files,
                          const char *csv_out, const char *bin_out,
                          int verbose);

#endif /* MERGE_H */
