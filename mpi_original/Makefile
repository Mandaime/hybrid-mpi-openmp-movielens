# Compilation portable de l'implementation d'origine (C + MPI)
#   macOS : mpicc (Open MPI) + pile de 512 Mo
#   Linux : mpicc (Open MPI ou MPICH), options standard
CC      ?= mpicc
CFLAGS  ?= -O2
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LDFLAGS += -Wl,-stack_size,0x20000000
endif

BIN     := method_hybrid_para

.PHONY: all clean
all: $(BIN)

$(BIN): method_hybrid_para.c hmm.h method_CB.h method_CF.h mpi_data_types.h
	$(CC) $(CFLAGS) -o $@ method_hybrid_para.c $(LDFLAGS)

clean:
	rm -f $(BIN)
