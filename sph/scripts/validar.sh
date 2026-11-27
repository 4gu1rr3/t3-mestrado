#!/bin/bash
# Validacao local das tres versoes do SPH (README, secao "Validacao"):
#   1. sph_fp com P = 1, 2, 3, 4, 8 e 16 grava as mesmas posicoes que a
#      sph_serial (cmp); P = 16 tem faixas mais finas que as fantasmas, entao a
#      troca vai alem do vizinho imediato (alcance 2);
#   2. sph_fp_omp com P = 3 e T = 1, 2 e 4 grava as mesmas posicoes;
#   3. dam break (cena caixa), com muita migracao entre faixas, P = 5;
#   4. canal (L = 3) ate parar pelo eps, hibrido P = 6, T = 2: mesmos passos e
#      mesmas posicoes que a serial;
#   5. fisica igual a do original do Bindel: depois de 1 passo, diferenca no
#      nivel da precisao do arquivo de texto do original (precisa de python3 com
#      numpy; pulado se nao houver).
# Rodar dentro de sph/. Termina com codigo 1 se algum caso falhar.
set -u
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
falhas=0

confere() {   # confere <descricao> <arquivo1> <arquivo2>
    if cmp -s "$2" "$3"; then echo "ok    $1"; else echo "FALHA $1"; falhas=$((falhas + 1)); fi
}

make -s || exit 1

# 1. MPI puro igual a serial
A="--max-passos 300 --eps 0"
./sph_serial $A --saida "$TMP/serial.bin" > /dev/null
for p in 1 2 3 4 8 16; do
    $MPIRUN -np "$p" ./sph_fp $A --saida "$TMP/mpi$p.bin" > /dev/null
    confere "mpi P=$p == serial" "$TMP/serial.bin" "$TMP/mpi$p.bin"
done

# 2. Hibrido igual (--bind-to none: sem ele o Open MPI prende as T threads de
# cada processo num nucleo so; o resultado nao muda, mas fica lento)
for t in 1 2 4; do
    OMP_NUM_THREADS=$t $MPIRUN -np 3 --bind-to none ./sph_fp_omp $A \
        --saida "$TMP/hib$t.bin" > /dev/null
    confere "hibrido P=3 T=$t == serial" "$TMP/serial.bin" "$TMP/hib$t.bin"
done

# 3. Dam break
A="--cena caixa --max-passos 1000 --eps 0"
./sph_serial $A --saida "$TMP/caixa_s.bin" > /dev/null
$MPIRUN -np 5 ./sph_fp $A --saida "$TMP/caixa_p.bin" > /dev/null
confere "caixa (dam break) mpi P=5 == serial" "$TMP/caixa_s.bin" "$TMP/caixa_p.bin"

# 4. Ate parar pelo eps, com o mesmo numero de passos
A="-L 3 -s 0.08 --eps 0.08"
ps=$(./sph_serial $A --saida "$TMP/canal_s.bin" | awk '/^passos/ { print $2, $4 }')
pp=$(OMP_NUM_THREADS=2 $MPIRUN -np 6 --bind-to none ./sph_fp_omp $A --saida "$TMP/canal_p.bin" \
     | awk '/^passos/ { print $2, $4 }')
if [ "$ps" == "$pp" ] && [ "${ps#* }" == "1" ]; then
    echo "ok    canal L=3: mesmos passos ($ps) e convergiu"
else
    echo "FALHA canal L=3: serial '$ps' x hibrido '$pp' (passos convergiu)"; falhas=$((falhas + 1))
fi
confere "canal L=3 hibrido P=6 T=2 == serial" "$TMP/canal_s.bin" "$TMP/canal_p.bin"

# 5. Fisica igual a do original (1 passo; o original grava texto com 7 digitos)
if python3 -c "import numpy" 2> /dev/null; then
    make -s original
    (cd original && ./sph.x -t 1e-3 -F 2 -f 0 -o "$TMP/orig.out" > /dev/null)
    ./sph_serial --cena caixa --max-passos 1 --eps 0 --saida "$TMP/um.bin" > /dev/null
    if python3 - "$TMP/orig.out" "$TMP/um.bin" <<'EOF'
import sys, numpy as np
linhas = open(sys.argv[1]).read().split('\n')
n = int(linhas[0].split()[1])
orig = np.array([list(map(float, l.split())) for l in linhas[1 + n:1 + 2 * n]])
nosso = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, 3)
dif = np.abs(orig - nosso).max() if orig.shape == nosso.shape else np.inf
print("      diferenca maxima depois de 1 passo: %.1e" % dif)
sys.exit(0 if dif < 1e-6 else 1)
EOF
    then echo "ok    fisica == original (1 passo)"
    else echo "FALHA fisica == original (1 passo)"; falhas=$((falhas + 1)); fi
else
    echo "--    fisica == original: pulado (sem numpy)"
fi

echo "falhas: $falhas"
[ "$falhas" -eq 0 ]
