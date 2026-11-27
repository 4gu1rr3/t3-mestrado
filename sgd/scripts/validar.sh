#!/bin/bash
# Validacao local das tres versoes (README, secao "Validacao"):
#   1. sgd_gossip P = 1 (com e sem --estratificar) e sgd_serial gravam os
#      mesmos pesos (cmp);
#   2. sgd_gossip_omp P = 4 com T = 1, 2 e 8 grava os mesmos pesos que o
#      sgd_gossip P = 4;
#   3. sgd_gossip P = 2, 3, 4 e 8 (gossip e global) atinge o alvo e o --eps;
#      P = 8 gossip tambem com --estratificar.
# Usa poucas epocas e um alvo baixo para rodar rapido. Termina com codigo 1 se
# algum caso falhar.
set -u
DATA=${DATA:-./data/fashion-mnist}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ARGS="--data $DATA --max-epocas 2 --alvo 0.70"
falhas=0

confere() {   # confere <descricao> <arquivo1> <arquivo2>
    if cmp -s "$2" "$3"; then echo "ok    $1"; else echo "FALHA $1"; falhas=$((falhas + 1)); fi
}

make -s || exit 1

# 1. P = 1 igual a serial
./sgd_serial $ARGS --saida "$TMP/serial.bin" > /dev/null
mpirun -np 1 ./sgd_gossip $ARGS --saida "$TMP/p1.bin" > /dev/null
confere "gossip P=1 == serial" "$TMP/serial.bin" "$TMP/p1.bin"
mpirun -np 1 ./sgd_gossip $ARGS --estratificar --saida "$TMP/p1e.bin" > /dev/null
confere "gossip P=1 estratificado == serial" "$TMP/serial.bin" "$TMP/p1e.bin"

# 2. Hibrido igual ao MPI puro com o mesmo P
mpirun -np 4 --oversubscribe ./sgd_gossip $ARGS --saida "$TMP/mpi4.bin" > /dev/null
for t in 1 2 8; do
    # --bind-to none: sem ele o Open MPI prende as T threads de cada processo num
    # nucleo so (o resultado nao muda, mas fica muito lento)
    OMP_NUM_THREADS=$t mpirun -np 4 --oversubscribe --bind-to none ./sgd_gossip_omp $ARGS \
        --saida "$TMP/hib4_$t.bin" > /dev/null
    confere "hibrido P=4 T=$t == mpi P=4" "$TMP/mpi4.bin" "$TMP/hib4_$t.bin"
done

# 3. Converge com varios P (convergiu = 1 no CSV); b = 480 e multiplo de 2, 3, 4 e 8
for p in 2 3 4 8; do
    for troca in gossip global; do
        mpirun -np "$p" --oversubscribe ./sgd_gossip $ARGS -b 480 --troca "$troca" \
            --csv "$TMP/conv.csv" > /dev/null || { echo "FALHA P=$p $troca (erro)"; falhas=$((falhas + 1)); }
    done
done
mpirun -np 8 --oversubscribe ./sgd_gossip $ARGS -b 480 --estratificar \
    --csv "$TMP/conv.csv" > /dev/null || { echo "FALHA P=8 estratificado (erro)"; falhas=$((falhas + 1)); }
# Uma linha por execucao; acha as colunas "convergiu" e "estratificado" pelo nome
resumo=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) { if ($i == "convergiu") c = i
                                                  if ($i == "estratificado") e = i }; next }
                  { printf "%s %s P=%s estrat=%s epocas=%s div=%s\n", ($c == 1 ? "ok   " : "FALHA"),
                           $2, $3, $e, $14, $18 }' \
         "$TMP/conv.csv")
echo "$resumo"
falhas=$((falhas + $(grep -c "^FALHA" <<< "$resumo")))

echo "falhas: $falhas"
[ "$falhas" -eq 0 ]
