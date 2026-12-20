# Hybrid MovieLens HMM: MPI (reference) vs MPI + OpenMP

<https://github.com/Mandaime/hybrid-mpi-openmp-movielens>

Two C implementations of an HMM-based hybrid movie recommender, developed in
this research (the method itself is described in

> J. Chiasseup Keudjeu, O. Kengni Ngangmo, S. Iloga, T. Bouetou Bouetou,
> *Hybrid Movie Recommendation Based on Recent User Sequential Preferences and
> Sequential Profiles Using HMMs*, IEEE Access, vol. 13, pp. 192330–192357, 2025.
> DOI: [10.1109/ACCESS.2025.3630634](https://doi.org/10.1109/ACCESS.2025.3630634)).

- `mpi_initial/`: the initial C + MPI implementation developed in this research
  (baseline for the comparison).
- `mpi_openmp/`: our MPI + OpenMP implementation (shared-memory arena, rewritten
  Baum-Welch kernel, parallel data server) + the recommendation step ported to C.

## Contents

| path | what |
|---|---|
| `data/prepare_data.py` | converts raw MovieLens (20M or 1M) to the expected files |
| `python_reference/` | Python scripts for the recommendation stage |
| `mpi_initial/` | initial C + MPI implementation (this research) |
| `mpi_openmp/` | MPI + OpenMP implementation (`src/`, `include/`, `Makefile`, `docs/`) |
| `scripts/` | build and run scripts |
| `results/` | measured results (metrics, time, memory) |
| `mpi_openmp/run_petit_test.sh` | smoke test on synthetic data (`make test`, no download) |
| `.github/workflows/build.yml` | CI: build and smoke test on Linux and macOS |

## Platforms and requirements

Works on Linux and macOS, with Open MPI or MPICH:

- C compiler with OpenMP support (gcc or clang) and an MPI implementation
- Python 3 with numpy and scipy, for the reference recommendation script
- On macOS, clang has no OpenMP: `mpi_openmp/Makefile` automatically picks
  Homebrew's GCC (install `open-mpi` and `gcc` with `brew`)
- The initial MPI code needs a 512 MB stack on macOS
  (`-Wl,-stack_size,0x20000000`); the build script adds this flag only on
  Darwin. Everything else is portable POSIX C + OpenMP + MPI.

Installation examples:

```sh
# Debian / Ubuntu
sudo apt install build-essential openmpi-bin libopenmpi-dev python3-numpy python3-scipy
# Fedora
sudo dnf install gcc openmpi openmpi-devel python3-numpy python3-scipy && module load mpi
# macOS
brew install open-mpi gcc && python3 -m pip install numpy scipy
```

The scripts detect the platform and the `mpirun` implementation (the
`--oversubscribe` option is only passed when the local `mpirun` accepts it; set
`MPIRUN=...` to force another launcher, or `PYTHON=...` for the interpreter).

## Quick start (MovieLens-20M)

```sh
# 1. download and prepare the data (MovieLens-20M, about 199 MB)
mkdir -p data/ml-20m && cd data/ml-20m
curl -LO https://files.grouplens.org/datasets/movielens/ml-20m.zip
unzip ml-20m.zip && cd ../..
python3 data/prepare_data.py --dataset ml-20m --raw data/ml-20m/ml-20m --out data/ml-20m

# 2. build both implementations
scripts/build.sh

# 3. run the two approaches end to end (vectors + C recommendation)
scripts/run_all.sh data/ml-20m 100 20 10 8
```

`run_all.sh` writes, for each approach, the vectors and prints the metrics.
The recommendation step can also be run with the Python script:

```sh
scripts/run_reco_python.sh out/mpi_openmp 20 10 8
```

## Results (MovieLens-20M, Tmax = 100, K = 20, 8 ranks)

| step | C + MPI (initial) | MPI + OpenMP |
|---|---:|---:|
| vector computation | 87–103 s | 6–7 s |
| recommendation + metrics (C) | 165 s | 165 s |
| **total** | **≈ 270 s** | **≈ 172 s** |
| shared-memory data | 854 MB duplicated | 74.12 MB (one arena) |
| peak RSS per rank | 144.2 MB | 154.1 MB (server), 21.0 MB (compute ranks) |

Metrics are identical for both implementations (precision 0.513, recall 0.113,
F1 0.186, NDCG 0.915, RMSE 0.456, MAE 0.257); only 2 of 138 493 user
recommendation lists differ (ties between equal importances).
The recommendation step alone goes from 1,950 s (Python) to 165 s (C), and the
complete chain from 2,061 s to 171 s. See `results/` for the full tables (all
Tmax) and the C-recommendation study.

These results are described in the mémoire of MANA TCHINDEBE Étienne
(Université de Maroua, 2024–2025), section 4.3 of which links back to this
repository.

## Data

MovieLens-20M is distributed by GroupLens:

- dataset page: <https://grouplens.org/datasets/movielens/20m/>
- direct download: <https://files.grouplens.org/datasets/movielens/ml-20m.zip>
  (about 199 MB)

For the 1M variant: <https://files.grouplens.org/datasets/movielens/ml-1m.zip>.
The data is not included here.
`data/prepare_data.py` builds `movies.data`, `ratings_users.csv` and the recent
user sequences in the exact formats read by both implementations.

## Attribution and licence

The two implementations (`mpi_initial/` and `mpi_openmp/`), the C recommendation,
the scripts and `data/prepare_data.py` were developed in this research and are
released under the MIT licence (see `LICENSE`). The recommendation method itself
(HMM-based hybrid recommender) is described in the paper above; cite it if you
use the method. The Python scripts in `python_reference/` are included for
reproducibility. See `NOTICE.md`.

## Repository

Published at <https://github.com/Mandaime/hybrid-mpi-openmp-movielens>.

```sh
git clone https://github.com/Mandaime/hybrid-mpi-openmp-movielens.git
```
