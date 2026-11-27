#!/bin/bash
# Experimentos do SPH na Atlantica (LAD/PUCRS). A variavel ETAPA tem uma ou mais
# etapas, que o job roda em sequencia. Submeter com scripts/submete.sh (dentro
# de sph/), que compila e pede os nos e o tempo. Mesmo esquema do SGD.
#
#   teste       onde caem os processos e as threads (OMP_DISPLAY_AFFINITY) em
#               cada configuracao; uma execucao curta de cada
#   calibra     tamanho do canal: as 4 configuracoes de 4 nos com cada L de
#               CAL_L (1 repeticao), para escolher o L da comparacao
#   serial      sph_serial com L = L_EXP (1 no), a base do speedup
#   comparacao  MPI puro P = 32 e 64; hibrido P = 4 com T = 8 e 16;
#               REPETICOES de cada, intercaladas
#   escala      1 a 4 nos (ESC_NOS): hibrido N x 8 e N x 16, MPI puro 8N e 16N
#
# Distribuicao em N nos (8 nucleos fisicos e 16 CPUs cada), igual a do SGD:
#   mpi8n@N     -N N -n 8N  --ntasks-per-node=8  --cpu-bind=cores    (mpi32 = mpi8n@4)
#   mpi16n@N    -N N -n 16N --ntasks-per-node=16 --cpu-bind=threads  (mpi64 = mpi16n@4)
#   hibT@N      -N N -n N   --ntasks-per-node=1  --cpus-per-task=16, OMP_NUM_THREADS=T,
#               OMP_PLACES=cores (T = 8) ou threads (T = 16), OMP_PROC_BIND=close
# Sem @N, 4 nos.
#
# Saidas em $OUT: tempos.csv e perfil.csv (anexados) e o log do job.
#SBATCH --exclusive
#SBATCH --no-requeue

REPETICOES=${REPETICOES:-3}
L_EXP=${L_EXP:-32}              # comprimento do canal da comparacao (a calibrar)
ARGS=${ARGS:-}                  # parametros extras para todos (ex.: "-s 0.04 -t 8e-4")
CAL_L=${CAL_L:-"16 32 64"}
ESC_NOS=${ESC_NOS:-"1 2 3 4"}

OUT=${OUT:-resultados}
mkdir -p "$OUT"

# Roda uma configuracao. Argumentos: config [parametros extras...]
roda() {
    local config=$1; shift
    local srun_opts binario tipo=${config%@*} n=4
    [[ $config == *@* ]] && n=${config#*@}
    case "$tipo" in
        mpi32) tipo=mpi8n ;;
        mpi64) tipo=mpi16n ;;
    esac
    case "$tipo" in
        mpi8n)  binario=sph_fp
                srun_opts="-N $n -n $((8 * n)) --ntasks-per-node=8 --cpu-bind=cores" ;;
        mpi16n) binario=sph_fp
                srun_opts="-N $n -n $((16 * n)) --ntasks-per-node=16 --cpu-bind=threads" ;;
        hib8)   binario=sph_fp_omp
                export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
                srun_opts="-N $n -n $n --ntasks-per-node=1 --cpus-per-task=16" ;;
        hib16)  binario=sph_fp_omp
                export OMP_NUM_THREADS=16 OMP_PLACES=threads OMP_PROC_BIND=close
                srun_opts="-N $n -n $n --ntasks-per-node=1 --cpus-per-task=16" ;;
        *)      echo "!! config invalida: $config"; return ;;
    esac
    echo ">> $(date +%H:%M:%S) $config $* rep=$rep"
    # shellcheck disable=SC2086
    srun $srun_opts ./"$binario" $ARGS "$@" --csv "$OUT/tempos.csv" --perfil "$OUT/perfil.csv" \
        || echo "!! FALHOU: $config $* (codigo $?)"
    unset OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND
}

for b in sph_serial sph_fp sph_fp_omp; do
    [ -x "$b" ] || { echo "falta compilar $b (make)"; exit 1; }
done

echo "etapa=$ETAPA | nos: ${SLURM_JOB_NODELIST:-local} | repeticoes: $REPETICOES | L=$L_EXP | args: $ARGS"

for etapa_atual in $ETAPA; do
echo "=== INICIO etapa=$etapa_atual ($(date +%H:%M:%S)) ==="
(
case "$etapa_atual" in

teste)
    OUT="$OUT/teste"; mkdir -p "$OUT"; rep=1
    export OMP_DISPLAY_AFFINITY=true
    for config in mpi32 mpi64 hib8 hib16; do
        roda "$config" -L "$L_EXP" --max-passos 200 --debug 100
    done
    ;;

calibra)
    rep=1
    for L in $CAL_L; do
        for config in hib16 hib8 mpi32 mpi64; do
            roda "$config" -L "$L"
        done
    done
    ;;

serial)
    echo ">> $(date +%H:%M:%S) serial L=$L_EXP"
    # shellcheck disable=SC2086
    srun -N 1 -n 1 ./sph_serial $ARGS -L "$L_EXP" --csv "$OUT/tempos.csv" \
        || echo "!! FALHOU: serial (codigo $?)"
    ;;

comparacao)
    for rep in $(seq "$REPETICOES"); do
        for config in mpi32 mpi64 hib8 hib16; do
            roda "$config" -L "$L_EXP"
        done
    done
    ;;

escala)
    for rep in $(seq "$REPETICOES"); do
        for n in $ESC_NOS; do
            for tipo in hib8 hib16 mpi8n mpi16n; do
                roda "$tipo@$n" -L "$L_EXP"
            done
        done
    done
    ;;

*)
    echo "etapa invalida: $etapa_atual"
    ;;
esac
)
echo "=== FIM etapa=$etapa_atual ($(date +%H:%M:%S)) ==="
done
