#!/bin/bash
# Compila e submete um job com uma ou mais etapas dos experimentos na Atlantica,
# rodadas em sequencia. Rodar na raiz do projeto, no no de login (ver
# scripts/experimentos.sbatch):
#
#   scripts/submete.sh teste        distribuicao e execucoes curtas   4 nos  ~15 min
#   scripts/submete.sh calibra      escolha de b, k e lr               4 nos  ~1 h
#   scripts/submete.sh curvas       acc e div por epoca (alvo e eps)   4 nos  ~30 min
#   scripts/submete.sh escala       1 a 4 nos, hibrido e MPI puro      4 nos  ~1 h
#   scripts/submete.sh serial       sgd_serial                         1 no   ~15 min
#   scripts/submete.sh comparacao   MPI 32/64 x hibrido 4x8/4x16       4 nos  ?
#   scripts/submete.sh parametros   variando k e b                     4 nos  ?
#
# Limites da conta na Atlantica (sacctmgr show assoc user=$USER):
#   - MaxJobs = 2: no maximo 2 jobs por usuario, contando os da fila;
#   - MaxTRESMins node = 960: nos x minutos por job <= 960, ou seja, no maximo
#     4 h com 4 nos e 16 h com 1 no.
# O job pede o maior numero de nos das etapas e a soma dos tempos, cortada
# nesse limite.
#
# Nos fixos: NOS (padrao atlantica[07-10]). Medido em 20/11/2026: nos
# atlantica03-06 a troca e o Allreduce levam ~4x mais (rede mais lenta); com o
# job caindo em nos diferentes, os tempos nao seriam comparaveis. Um job com 1 no
# usa o primeiro da lista. NOS= (vazio) deixa o SLURM escolher.
#
# DEPOIS=<jobid> scripts/submete.sh <etapa>   espera o job <jobid> terminar sem
#                                             erro (--dependency=afterok)
# As variaveis do experimentos.sbatch (REPETICOES, DATA, ARGS, ...) valem aqui.
# Teste rapido:  REPETICOES=1 OUT=resultados/rapido scripts/submete.sh comparacao
set -e
export PATH=/LADAPPs/OpenMPI/openmpi-4.1.1/bin:$PATH

[ $# -ge 1 ] || { echo "uso: $0 <etapa> [<etapa> ...]   (teste, calibra, curvas, escala, serial, comparacao, parametros)"; exit 1; }

nos=1; horas=0
for etapa in "$@"; do
    case "$etapa" in
        teste)      n=4; h=1 ;;
        calibra)    n=4; h=2 ;;   # rodou em 52 min
        curvas)     n=4; h=1 ;;
        escala)     n=4; h=2 ;;
        serial)     n=1; h=1 ;;   # ~70-100 s por execucao
        comparacao) n=4; h=4 ;;
        parametros) n=4; h=4 ;;
        *) echo "etapa invalida: $etapa (teste, calibra, curvas, escala, serial, comparacao, parametros)"; exit 1 ;;
    esac
    [ $n -gt $nos ] && nos=$n
    horas=$((horas + h))
done
# Corta no limite de 960 nos x minutos por job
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
export ETAPA="$etapas" OUT      # vao ao job pelo --export=ALL

sbatch -J "sgd_$nome" -N $nos ${NOS:+-w "$NOS"} -t "$horas:00:00" -o "$OUT/slurm-%x-%j.out" \
    ${DEPOIS:+--dependency=afterok:$DEPOIS} \
    --export=ALL scripts/experimentos.sbatch
squeue -u "$USER"
