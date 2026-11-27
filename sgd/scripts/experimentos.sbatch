#!/bin/bash
# Experimentos do T4 na Atlantica (LAD/PUCRS). A variavel ETAPA tem uma ou mais
# etapas, que o job roda em sequencia. Submeter com scripts/submete.sh, que
# compila e pede os nos e o tempo.
#
#   teste       onde caem os processos (hostname) e as threads
#               (OMP_DISPLAY_AFFINITY) em cada configuracao; uma execucao curta
#               de cada
#   calibra     escolha de b, k e lr (1 repeticao, gossip): grade CAL_B x CAL_K
#               nas 4 configuracoes de 4 nos e P = 64 com cada CAL_LR
#   curvas      trajetoria de acc e div (--debug, sem parar pelo alvo) para
#               escolher alvo e eps: serial; MPI 32/64 com e sem --estratificar;
#               hibrido 4x8 e 4x16 (tempo com o avaliar paralelo)
#   escala      escalabilidade, 1 a 4 nos (ESC_NOS): hibrido N x 8 e N x 16
#               (1 processo por no) e MPI puro 8N e 16N, REPETICOES de cada;
#               rodar junto com a serial: submete.sh escala serial
#   serial      sgd_serial (1 no), a base do speedup
#   comparacao  MPI puro P = 32 e 64; hibrido P = 4 com T = 8 e 16; gossip e
#               global
#   parametros  as configuracoes da comparacao (so gossip) variando k e b
#
# Distribuicao em N nos (8 nucleos fisicos e 16 CPUs cada; README, "Experimentos"):
#   mpi8n@N     -N N -n 8N  --ntasks-per-node=8  --cpu-bind=cores    (mpi32 = mpi8n@4)
#   mpi16n@N    -N N -n 16N --ntasks-per-node=16 --cpu-bind=threads  (mpi64 = mpi16n@4)
#   hibT@N      -N N -n N   --ntasks-per-node=1  --cpus-per-task=16, OMP_NUM_THREADS=T,
#               OMP_PLACES=cores (T = 8) ou threads (T = 16), OMP_PROC_BIND=close
# Sem @N, 4 nos.
# A CONFERIR na etapa teste antes das demais.
#
# Repeticoes: REPETICOES por configuracao, intercaladas (a 1 de tudo, depois a 2...).
# Saidas em $OUT: tempos.csv e perfil.csv (anexados) e o log do job.
#SBATCH --exclusive
#SBATCH --no-requeue

REPETICOES=${REPETICOES:-5}
DATA=${DATA:-./data/fashion-mnist}
ARGS=${ARGS:-}                 # parametros extras para todos (ex.: "--lr 0.1")
LISTA_K=${LISTA_K:-"1 4 16"}
LISTA_B=${LISTA_B:-"256 512 2048"}
CAL_B=${CAL_B:-"384 576 768 1152"}    # calibra: multiplos de 192 (P = 24 e 48)
CAL_K=${CAL_K:-"1 2 4 8"}
CAL_LR=${CAL_LR:-"0.05 0.1 0.2"}
CAL_B_LR=${CAL_B_LR:-576}              # b das execucoes de lr
CAL_MAX_EPOCAS=${CAL_MAX_EPOCAS:-20}   # teto: combinacao ruim aparece como nao convergiu
CUR_B=${CUR_B:-576}                    # curvas: b fixo
CUR_K=${CUR_K:-"1 2"}
CUR_MAX_EPOCAS=${CUR_MAX_EPOCAS:-20}
ESC_NOS=${ESC_NOS:-"1 2 3 4"}          # escala: numeros de nos
ESC_TROCA=${ESC_TROCA:-gossip}         # escala: "gossip global" inclui a global

OUT=${OUT:-resultados}
mkdir -p "$OUT"

# Roda uma configuracao. Argumentos: config troca [parametros extras...]
#   config: tipo[@N], tipo em mpi8n, mpi16n, hib8, hib16 (ou mpi32 / mpi64);
#   N nos (padrao 4)
roda() {
    local config=$1 troca=$2; shift 2
    local srun_opts binario tipo=${config%@*} n=4
    [[ $config == *@* ]] && n=${config#*@}
    case "$tipo" in
        mpi32) tipo=mpi8n ;;
        mpi64) tipo=mpi16n ;;
    esac
    case "$tipo" in
        mpi8n)  binario=sgd_gossip
                srun_opts="-N $n -n $((8 * n)) --ntasks-per-node=8 --cpu-bind=cores" ;;
        mpi16n) binario=sgd_gossip
                srun_opts="-N $n -n $((16 * n)) --ntasks-per-node=16 --cpu-bind=threads" ;;
        hib8)   binario=sgd_gossip_omp
                export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
                srun_opts="-N $n -n $n --ntasks-per-node=1 --cpus-per-task=16" ;;
        hib16)  binario=sgd_gossip_omp
                export OMP_NUM_THREADS=16 OMP_PLACES=threads OMP_PROC_BIND=close
                srun_opts="-N $n -n $n --ntasks-per-node=1 --cpus-per-task=16" ;;
        *)      echo "!! config invalida: $config"; return ;;
    esac
    echo ">> $(date +%H:%M:%S) $config troca=$troca $* rep=$rep"
    # shellcheck disable=SC2086
    srun $srun_opts ./"$binario" --data "$DATA" --troca "$troca" $ARGS "$@" \
        --csv "$OUT/tempos.csv" --perfil "$OUT/perfil.csv" \
        || echo "!! FALHOU: $config troca=$troca $* (codigo $?)"
    unset OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND
}

for b in sgd_serial sgd_gossip sgd_gossip_omp; do
    [ -x "$b" ] || { echo "falta compilar $b (make)"; exit 1; }
done

echo "etapa=$ETAPA | nos: ${SLURM_JOB_NODELIST:-local} | repeticoes: $REPETICOES | args: $ARGS"

for etapa_atual in $ETAPA; do
echo "=== INICIO etapa=$etapa_atual ($(date +%H:%M:%S)) ==="
(
case "$etapa_atual" in

teste)
    OUT="$OUT/teste"; mkdir -p "$OUT"; rep=1
    export OMP_DISPLAY_AFFINITY=true
    for config in mpi32 mpi64 hib8 hib16; do
        echo ">> distribuicao $config:"
        roda "$config" gossip --max-epocas 1 --debug
    done
    ;;

calibra)
    # Uma repeticao: as rodadas ate o alvo sao deterministicas (mesma semente).
    # Primeiro o lr, na configuracao mais dificil (P = 64)
    rep=1
    for lr in $CAL_LR; do
        roda mpi64 gossip -b "$CAL_B_LR" --lr "$lr" --max-epocas "$CAL_MAX_EPOCAS"
    done
    # Grade de b e k: (b, k) por fora e as configuracoes por dentro, para um job
    # cortado no limite deixar cada combinacao completa nas 4 configuracoes
    for b in $CAL_B; do
        for k in $CAL_K; do
            for config in mpi32 mpi64 hib8 hib16; do
                roda "$config" gossip -b "$b" -k "$k" --max-epocas "$CAL_MAX_EPOCAS"
            done
        done
    done
    ;;

curvas)
    # --alvo 1: nunca para pelo criterio, roda as CUR_MAX_EPOCAS inteiras; o
    # --debug imprime acc, perda e div a cada verificacao (rank 0, no log)
    rep=1
    curva="-b $CUR_B --alvo 1 --max-epocas $CUR_MAX_EPOCAS --debug"
    echo ">> $(date +%H:%M:%S) sgd_serial $curva"
    # shellcheck disable=SC2086
    srun -N 1 -n 1 ./sgd_serial --data "$DATA" $ARGS $curva --csv "$OUT/tempos.csv" \
        || echo "!! FALHOU: sgd_serial"
    for k in $CUR_K; do
        for config in mpi32 mpi64; do
            # shellcheck disable=SC2086
            roda "$config" gossip $curva -k "$k"
            # shellcheck disable=SC2086
            roda "$config" gossip $curva -k "$k" --estratificar
        done
        for config in hib8 hib16; do
            # shellcheck disable=SC2086
            roda "$config" gossip $curva -k "$k"
        done
    done
    ;;

escala)
    # Repeticoes intercaladas; dentro de cada uma, N e as 4 configuracoes
    for rep in $(seq 1 "$REPETICOES"); do
        for n in $ESC_NOS; do
            for config in hib8 hib16 mpi8n mpi16n; do
                for troca in $ESC_TROCA; do
                    roda "$config@$n" "$troca"
                done
            done
        done
    done
    ;;

serial)
    for rep in $(seq 1 "$REPETICOES"); do
        echo ">> $(date +%H:%M:%S) sgd_serial rep=$rep"
        # shellcheck disable=SC2086
        srun -N 1 -n 1 --exclusive ./sgd_serial --data "$DATA" $ARGS \
            --csv "$OUT/tempos.csv" || echo "!! FALHOU: sgd_serial"
    done
    ;;

comparacao)
    for rep in $(seq 1 "$REPETICOES"); do
        for config in mpi32 mpi64 hib8 hib16; do
            for troca in gossip global; do
                roda "$config" "$troca"
            done
        done
    done
    ;;

parametros)
    for rep in $(seq 1 "$REPETICOES"); do
        for config in mpi32 mpi64 hib8 hib16; do
            for k in $LISTA_K; do roda "$config" gossip -k "$k"; done
            for b in $LISTA_B; do roda "$config" gossip -b "$b"; done
        done
    done
    ;;

*)
    echo "ETAPA invalida: '$etapa_atual' (teste, calibra, curvas, escala, serial, comparacao ou parametros)"
    exit 1
    ;;
esac
)
echo "=== FIM etapa=$etapa_atual ($(date +%H:%M:%S)) ==="
done
