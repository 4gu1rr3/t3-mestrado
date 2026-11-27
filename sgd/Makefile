# SGD descentralizado (gossip) em MPI e MPI + OpenMP (ver README.md).
# Nunca -ffast-math: o hibrido precisa dar os mesmos pesos que o MPI puro.
#
# sgd_serial      gcc, sem MPI nem OpenMP
# sgd_gossip      mpicc, MPI puro (os #pragma omp sao ignorados)
# sgd_gossip_omp  mpicc -fopenmp, hibrido (mesmo fonte que o sgd_gossip)
# teste_gradiente gcc, confere a backpropagation por diferencas finitas (make teste)
#
# sgd_modelo.c e compilado duas vezes: sem OpenMP (serial e MPI puro) e com
# OpenMP (hibrido). Os objetos sem MPI usam gcc; mpicc chama o mesmo gcc.
CC     = gcc
MPICC  = mpicc
# -Wno-unknown-pragmas: sem -fopenmp os #pragma omp sao ignorados de proposito
CFLAGS = -O3 -std=c11 -Wall -Wextra -Wno-unknown-pragmas
OMP    = -fopenmp
LDLIBS = -lm

SRC = src
COMUM  = $(SRC)/sgd_base.o $(SRC)/dataset.o
HEADERS = $(wildcard $(SRC)/*.h)

all: serial mpi hibrido

serial: sgd_serial
mpi: sgd_gossip
hibrido: sgd_gossip_omp

sgd_serial: $(SRC)/sgd_serial.o $(SRC)/sgd_modelo.o $(COMUM)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

teste: teste_gradiente
	./teste_gradiente

teste_gradiente: $(SRC)/teste_gradiente.o $(SRC)/sgd_modelo.o $(SRC)/sgd_base.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

sgd_gossip: $(SRC)/sgd_gossip.o $(SRC)/sgd_tempos.o $(SRC)/sgd_modelo.o $(COMUM)
	$(MPICC) $(CFLAGS) -o $@ $^ $(LDLIBS)

sgd_gossip_omp: $(SRC)/sgd_gossip_omp.o $(SRC)/sgd_tempos.o $(SRC)/sgd_modelo_omp.o $(COMUM)
	$(MPICC) $(CFLAGS) $(OMP) -o $@ $^ $(LDLIBS)

# Objetos com MPI
$(SRC)/sgd_gossip.o $(SRC)/sgd_tempos.o: $(SRC)/%.o: $(SRC)/%.c $(HEADERS)
	$(MPICC) $(CFLAGS) -c -o $@ $<

# Objetos com OpenMP (hibrido)
$(SRC)/sgd_gossip_omp.o: $(SRC)/sgd_gossip.c $(HEADERS)
	$(MPICC) $(CFLAGS) $(OMP) -c -o $@ $<

$(SRC)/sgd_modelo_omp.o: $(SRC)/sgd_modelo.c $(HEADERS)
	$(CC) $(CFLAGS) $(OMP) -c -o $@ $<

# Objetos C puros
$(SRC)/%.o: $(SRC)/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(SRC)/*.o sgd_serial sgd_gossip sgd_gossip_omp teste_gradiente

.PHONY: all serial mpi hibrido teste clean
