#!/bin/bash
# Compila e submete um job com uma ou mais etapas dos experimentos do SPH na
# Atlantica, rodadas em sequencia. Rodar dentro de sph/, no no de login (ver
# scripts/experimentos.sbatch). Adaptado do submete.sh do SGD.
#
#   scripts/submete.sh teste        distribuicao e execucoes curtas   4 nos
#   scripts/submete.sh calibra      L do canal (CAL_L)                 4 nos
#   scripts/submete.sh serial       sph_serial com L_EXP               1 no
#   scripts/submete.sh comparacao   MPI 32/64 x hibrido 4x8/4x16       4 nos
#   scripts/submete.sh escala       1 a 4 nos                          4 nos
#
# Os tempos por etapa abaixo sao estimativas: com h = 0,05 e L = 32 (~175 mil
# particulas) a serial levou ~1 us por particula por passo num computador
# comum e para em ~4.500 passos, ou seja, ~15 min. Ajustar depois da calibra.
#
# Limites da conta na Atlantica (sacctmgr show assoc user=$USER):
#   - MaxJobs = 2: no maximo 2 jobs por usuario, contando os da fila;
#   - MaxTRESMins node = 960: nos x minutos por job <= 960, ou seja, no maximo
#     4 h com 4 nos e 16 h com 1 no.
#
# Nos fixos: NOS (padrao atlantica[07-10]). No T4 os atlantica03-06 tiveram
# comunicacao ~4x mais lenta. NOS= (vazio) deixa o SLURM escolher.
#
# DEPOIS=<jobid> scripts/submete.sh <etapa>   espera o job <jobid> terminar sem erro
set -e
export PATH=/LADAPPs/OpenMPI/openmpi-4.1.1/bin:$PATH

[ $# -ge 1 ] || { echo "uso: $0 <etapa> [<etapa> ...]   (teste, calibra, serial, comparacao, escala)"; exit 1; }

nos=1; horas=0
for etapa in "$@"; do
    case "$etapa" in
        teste)      n=4; h=1 ;;
        calibra)    n=4; h=2 ;;
        serial)     n=1; h=1 ;;
        comparacao) n=4; h=2 ;;
        escala)     n=4; h=3 ;;
        *) echo "etapa invalida: $etapa (teste, calibra, serial, comparacao, escala)"; exit 1 ;;
    esac
    [ $n -gt $nos ] && nos=$n
    horas=$((horas + h))
done
max_horas=$((960 / 60 / nos))
[ $horas -gt $max_horas ] && horas=$max_horas
NOS=${NOS-atlantica[07-10]}
[ -n "$NOS" ] && [ $nos -eq 1 ] && NOS=$(scontrol show hostnames "$NOS" | head -1)
etapas="$*"
nome=$(echo "$etapas" | tr ' ' '_')

# Sem "make clean": um job ja rodando usa estes binarios.
make

OUT=${OUT:-resultados/$nome}
mkdir -p "$OUT"
export ETAPA="$etapas" OUT

sbatch -J "sph_$nome" -N $nos ${NOS:+-w "$NOS"} -t "$horas:00:00" -o "$OUT/slurm-%x-%j.out" \
    ${DEPOIS:+--dependency=afterok:$DEPOIS} \
    --export=ALL scripts/experimentos.sbatch
squeue -u "$USER"
