# =====================================================================
#  Approche hybride MPI + OpenMP -- MovieLens HMM
# =====================================================================
#  Particularite : il faut a la fois MPI et OpenMP.
#   - Linux / HPC  : mpicc -fopenmp  (gcc ou icc derriere mpicc)
#   - macOS        : le mpicc d'Open MPI est un wrapper sur Apple clang,
#                    qui ne connait pas -fopenmp. On force donc le compilateur
#                    sous-jacent a un gcc Homebrew via OMPI_CC.
#                    Installer : brew install gcc open-mpi
# =====================================================================

SRC_DIR    := src
INC_DIR    := include
OBJ_DIR    := build
BIN        := vectors_hybride

CFLAGS     := -std=c11 -O3 -g -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-format-truncation
CPPFLAGS   := -I$(INC_DIR)
LDFLAGS    := -fopenmp -lm

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  # gcc Homebrew : gcc-16, gcc-15, gcc-14 ... au premier trouve
  GCC_OMP ?= $(shell for v in 16 15 14 13 12; do \
                if command -v gcc-$$v >/dev/null 2>&1; then echo gcc-$$v; break; fi; \
              done)
  ifeq ($(GCC_OMP),)
    $(error Aucun gcc Homebrew trouve. Faites : brew install gcc)
  endif
  MPICC   := OMPI_CC=$(GCC_OMP) mpicc
  # Pas de pile geante necessaire (tout est sur le tas), mais on garde une
  # marge confortable pour les blocs HMM empiles : 64 Mo.
  LDFLAGS += -Wl,-stack_size,0x4000000
else
  MPICC   := mpicc
endif

SRCS := $(SRC_DIR)/main_hybride.c \
        $(SRC_DIR)/arena.c        \
        $(SRC_DIR)/cf.c           \
        $(SRC_DIR)/shm_store.c    \
        $(SRC_DIR)/hmm_core.c     \
        $(SRC_DIR)/hmm_fidelity.c \
        $(SRC_DIR)/dataset.c      \
        $(SRC_DIR)/merge.c        \
        $(SRC_DIR)/mem_probe.c
OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SRCS))

.PHONY: all clean info run test reco

all: $(BIN)

reco: reco_c

reco_c: $(SRC_DIR)/reco_c.c
	@echo "  [LD] $@"
	@$(MPICC) $(CFLAGS) -march=native -I$(INC_DIR) -o $@ $(SRC_DIR)/reco_c.c $(LDFLAGS)

$(BIN): $(OBJS)
	@echo "  [LD] $@"
	@$(MPICC) $(OBJS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	@echo "  [CC] $<"
	@$(MPICC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

info:
	@echo "Compilateur    : $(MPICC)"
	@echo "CFLAGS         : $(CFLAGS)"
	@echo "LDFLAGS        : $(LDFLAGS)"
	@echo "Sources        : $(SRCS)"

clean:
	@rm -rf $(OBJ_DIR) $(BIN)

# Petit test de coherence (donnees synthetiques, 1 rang, 1 thread)
test: $(BIN)
	@./run_petit_test.sh
