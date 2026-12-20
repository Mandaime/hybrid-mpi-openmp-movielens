# Attribution

- `mpi_initial/`, `mpi_openmp/` and the C recommendation (`mpi_openmp/src/reco_c.c`)
  are implementations developed in this research: an initial C + MPI version,
  then the MPI + OpenMP version. They are released under the MIT licence.
- The recommendation method (characterising movies and users by hidden Markov
  models trained on their recent sequences, then a hybrid content/collaborative
  k-NN recommender) is described in:

  J. Chiasseup Keudjeu, O. Kengni Ngangmo, S. Iloga, T. Bouetou Bouetou,
  "Hybrid Movie Recommendation Based on Recent User Sequential Preferences and
  Sequential Profiles Using HMMs", IEEE Access 13 (2025) 192330–192357,
  DOI 10.1109/ACCESS.2025.3630634.

  Cite this paper for the method.
- `python_reference/` contains the Python scripts for the recommendation stage
  (sequence extraction, k-NN and metrics), included for reproducibility.
- MovieLens-20M data: F. M. Harper, J. A. Konstan, "The MovieLens Datasets:
  History and Context", ACM TiiS 5(4), 2015.
