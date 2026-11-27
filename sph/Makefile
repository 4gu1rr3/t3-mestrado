# SPH em fases paralelas: serial, MPI puro e MPI + OpenMP (ver README.md).
# Nunca -ffast-math: o hibrido precisa dar as mesmas posicoes que o MPI puro.
#
# sph_serial  gcc, sem MPI nem OpenMP
# sph_fp      mpicc, MPI puro (os #pragma omp sao ignorados)
# sph_fp_omp  mpicc -fopenmp, hibrido (mesmo fonte que o sph_fp)
# original    o codigo do Bindel sem alteracoes (O(n^2)), para conferir a fisica
#
# sph_fisica.c e sph_base.c sao compilados duas vezes: sem OpenMP (serial e MPI
# puro) e com OpenMP (hibrido).
CC     = gcc
MPICC  = mpicc
# -Wno-unknown-pragmas: sem -fopenmp os #pragma omp sao ignorados de proposito
CFLAGS = -O3 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Wno-unknown-pragmas
OMP    = -fopenmp
LDLIBS = -lm

SRC = src
HEADERS = $(wildcard $(SRC)/*.h)

all: serial mpi hibrido

serial: sph_serial
mpi: sph_fp
hibrido: sph_fp_omp

sph_serial: $(SRC)/sph_serial.o $(SRC)/sph_fisica.o $(SRC)/sph_base.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

sph_fp: $(SRC)/sph_fp.o $(SRC)/sph_tempos.o $(SRC)/sph_fisica.o $(SRC)/sph_base.o
	$(MPICC) $(CFLAGS) -o $@ $^ $(LDLIBS)

sph_fp_omp: $(SRC)/sph_fp_omp.o $(SRC)/sph_tempos.o $(SRC)/sph_fisica_omp.o $(SRC)/sph_base_omp.o
	$(MPICC) $(CFLAGS) $(OMP) -o $@ $^ $(LDLIBS)

# Objetos com MPI
$(SRC)/sph_fp.o $(SRC)/sph_tempos.o: $(SRC)/%.o: $(SRC)/%.c $(HEADERS)
	$(MPICC) $(CFLAGS) -c -o $@ $<

# Objetos com OpenMP (hibrido)
$(SRC)/sph_fp_omp.o: $(SRC)/sph_fp.c $(HEADERS)
	$(MPICC) $(CFLAGS) $(OMP) -c -o $@ $<

$(SRC)/%_omp.o: $(SRC)/%.c $(HEADERS)
	$(CC) $(CFLAGS) $(OMP) -c -o $@ $<

# Objetos C puros
$(SRC)/%.o: $(SRC)/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

# Codigo original (gnu99, como no Makefile dele); so o executavel, sem os PDFs
original: original/sph.x
original/sph.x: $(wildcard original/*.c original/*.h)
	cd original && $(CC) -std=gnu99 -O3 "-Dinline=static inline" -fopenmp -w -o sph.x \
		sph.c params.c state.c binhash.c interact.c leapfrog.c io_txt.c -lm

clean:
	rm -f $(SRC)/*.o sph_serial sph_fp sph_fp_omp original/sph.x

.PHONY: all serial mpi hibrido original clean
