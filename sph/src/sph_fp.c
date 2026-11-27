/* SPH no modelo de fases paralelas, por decomposicao de dominio em faixas de z.
 *
 * O mesmo fonte gera as duas versoes:
 *   sph_fp      mpicc            MPI puro, 1 thread por processo
 *   sph_fp_omp  mpicc -fopenmp   hibrido, OMP_NUM_THREADS threads por processo
 *
 * Protocolo (README, "Algoritmo"):
 *   - o dominio [0,1] x [0,1] x [0,L] e dividido em P faixas iguais de z, e o
 *     processo r e dono das particulas com z em [r L/P, (r+1) L/P).
 *   - todos geram o estado inicial inteiro (mesma funcao, sem aleatoriedade) e
 *     ficam com as suas particulas e com as "fantasmas": copias das particulas
 *     dos vizinhos que estao a menos de G = 2,1 h da faixa. Sem comunicacao.
 *   - em rodadas (um passo de tempo por rodada):
 *       fase 1  computacao local: grade de celulas, densidade das locais e das
 *               fantasmas a menos de 1,05 h (as que influenciam as locais),
 *               aceleracao e leapfrog das locais.
 *       fase 2  MPI_Allreduce da soma exata de |v|^2, do numero de particulas
 *               invalidas e do total de locais. Para quando a velocidade RMS
 *               cai abaixo de eps (depois de ja ter passado dele).
 *       fase 3  troca com os vizinhos: cada processo manda a cada vizinho as suas
 *               locais que caem na faixa estendida dele (faixa + G dos dois
 *               lados), com MPI_Sendrecv. Quem recebe fica como local com as que
 *               agora sao suas (migracao) e como fantasma com o resto. Uma troca
 *               so serve para as duas coisas.
 *   - "vizinhos" sao os processos a ate R faixas de distancia, R = teto(G / faixa).
 *     Com faixas mais grossas que G, R = 1 (so rank-1 e rank+1).
 *
 * Cada particula soma as vizinhas em ordem de id (sph_fisica.h), entao o
 * resultado e o mesmo, bit a bit, para qualquer P e qualquer numero de threads,
 * e igual ao da sph_serial.
 *
 * MPI so fora das regioes paralelas (MPI_THREAD_FUNNELED no hibrido).
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "sph_base.h"
#include "sph_fisica.h"
#include "sph_tempos.h"

#define TAG_CONTAGEM 1
#define TAG_PARTICULAS 2

// Largura da faixa de fantasmas e da parte delas que precisa de densidade, em h
#define FATOR_FANTASMAS 2.1
#define FATOR_INTERNAS 1.05
// Acima disto a simulacao explodiu (a maior velocidade fisica do tanque e ~4 m/s)
#define RMS_LIMITE 10.0

// Decomposicao: faixa de cada processo e alcance da troca
typedef struct {
    int    rank, P;
    double L, G, Gi; // comprimento, largura das fantasmas e das internas
    int    R;        // alcance da troca em processos
} Faixas;

// Vetor de particulas que cresce sob demanda
typedef struct {
    Particula *p;
    int        n, cap;
} Vetor;

static void *alocar(size_t bytes)
{
    void *ptr = malloc(bytes);
    if (!ptr) {
        fprintf(stderr, "sem memoria (%zu bytes)\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return ptr;
}

static void reservar(Vetor *v, int n)
{
    if (n > v->cap) {
        int nova = n + n / 4 + 64;
        Particula *p = alocar(sizeof(Particula) * (size_t)nova);
        if (v->n > 0) {
            memcpy(p, v->p, sizeof(Particula) * (size_t)v->n);
        }
        free(v->p);
        v->p   = p;
        v->cap = nova;
    }
}

static void anexar(Vetor *v, const Particula *q)
{
    reservar(v, v->n + 1);
    v->p[v->n++] = *q;
}

// Inicio e fim da faixa do processo r
static double faixa_ini(const Faixas *d, int r) { return d->L * r / d->P; }
static double faixa_fim(const Faixas *d, int r) { return d->L * (r + 1) / d->P; }

// Processo dono da posicao z (particulas um pouco fora do dominio ficam com a
// faixa da ponta)
static int dono(const Faixas *d, float z)
{
    int r = (int)floor((double)z * d->P / d->L);
    return r < 0 ? 0 : (r >= d->P ? d->P - 1 : r);
}

// z esta na faixa do processo r estendida de 'margem' dos dois lados?
static int na_faixa(const Faixas *d, int r, float z, double margem)
{
    return (double)z >= faixa_ini(d, r) - margem && (double)z < faixa_fim(d, r) + margem;
}

// Poe as fantasmas internas (a menos de Gi da faixa) no comeco de f[0..nf) e
// devolve quantas sao. A ordem no vetor nao importa para o resultado.
static int separar_internas(const Faixas *d, Particula *f, int nf)
{
    int ni = 0;
    for (int i = 0; i < nf; i++) {
        if (na_faixa(d, d->rank, f[i].x[2], d->Gi)) {
            Particula t = f[ni];
            f[ni++]     = f[i];
            f[i]        = t;
        }
    }
    return ni;
}

/* Fase 3. 'atual' tem as locais em [0, nl) (ja integradas neste passo), e as
 * fantasmas antigas sao descartadas. Monta em 'novo' as locais e as fantasmas
 * do proximo passo e troca os dois vetores. Devolve os bytes enviados.
 */
static double trocar(const Faixas *d, Vetor *atual, int nl, Vetor *novo, Vetor *envio,
                     Vetor *recebidas, int *nl_novo, int *ni_novo)
{
    const int rank = d->rank;
    double bytes = 0;

    // Alcance: nenhuma particula pode precisar ir alem de R processos
    for (int i = 0; i < nl; i++) {
        float z = atual->p[i].x[2];
        if (dono(d, (float)(z - d->G)) < rank - d->R || dono(d, (float)(z + d->G)) > rank + d->R) {
            fprintf(stderr, "processo %d: particula %d andou alem do alcance da troca "
                            "(passo de tempo grande demais?)\n", rank, atual->p[i].id);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Para cada distancia e sentido: manda a dest o que cai na faixa estendida
    // dele e recebe de orig (o vizinho do lado oposto)
    recebidas->n = 0;
    for (int dist = 1; dist <= d->R; dist++) {
        for (int sentido = 1; sentido >= -1; sentido -= 2) {
            int dest = rank + sentido * dist, orig = rank - sentido * dist;
            dest     = (dest >= 0 && dest < d->P) ? dest : MPI_PROC_NULL;
            orig     = (orig >= 0 && orig < d->P) ? orig : MPI_PROC_NULL;

            envio->n = 0;
            if (dest != MPI_PROC_NULL) {
                for (int i = 0; i < nl; i++) {
                    if (na_faixa(d, dest, atual->p[i].x[2], d->G)) {
                        anexar(envio, &atual->p[i]);
                    }
                }
            }
            int n_rec = 0; // continua 0 se orig for MPI_PROC_NULL
            MPI_Sendrecv(&envio->n, 1, MPI_INT, dest, TAG_CONTAGEM,
                         &n_rec, 1, MPI_INT, orig, TAG_CONTAGEM,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            reservar(recebidas, recebidas->n + n_rec);
            MPI_Sendrecv(envio->p, envio->n * (int)sizeof(Particula), MPI_BYTE, dest,
                         TAG_PARTICULAS, recebidas->p + recebidas->n,
                         n_rec * (int)sizeof(Particula), MPI_BYTE, orig, TAG_PARTICULAS,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            recebidas->n += n_rec;
            bytes += (double)envio->n * sizeof(Particula);
        }
    }

    // Locais: as minhas que continuam comigo e as recebidas que agora sao minhas
    novo->n = 0;
    reservar(novo, nl + recebidas->n);
    for (int i = 0; i < nl; i++) {
        if (dono(d, atual->p[i].x[2]) == rank) novo->p[novo->n++] = atual->p[i];
    }
    for (int i = 0; i < recebidas->n; i++) {
        if (dono(d, recebidas->p[i].x[2]) == rank) novo->p[novo->n++] = recebidas->p[i];
    }
    *nl_novo = novo->n;
    // Fantasmas: as que sairam da minha faixa mas continuam perto, e as recebidas
    // que sao de outro (todas as recebidas estao na minha faixa estendida)
    for (int i = 0; i < nl; i++) {
        const Particula *q = &atual->p[i];
        if (dono(d, q->x[2]) != rank && na_faixa(d, rank, q->x[2], d->G)) novo->p[novo->n++] = *q;
    }
    for (int i = 0; i < recebidas->n; i++) {
        if (dono(d, recebidas->p[i].x[2]) != rank) novo->p[novo->n++] = recebidas->p[i];
    }
    *ni_novo = separar_internas(d, novo->p + *nl_novo, novo->n - *nl_novo);

    Vetor t = *atual;
    *atual  = *novo;
    *novo   = t;
    return bytes;
}

int main(int argc, char **argv)
{
    int nivel;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &nivel);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

#ifdef _OPENMP
    const char *versao  = "hibrido";
    const int   threads = omp_get_max_threads();
    if (nivel < MPI_THREAD_FUNNELED) {
        if (rank == 0) fprintf(stderr, "MPI sem suporte a MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    const char *versao  = "mpi";
    const int   threads = 1;
    (void)nivel;
#endif

    Parametros par;
    if (ler_parametros(argc, argv, &par) != 0) {
        MPI_Finalize();
        return 1;
    }

    Faixas d = { .rank = rank, .P = P, .L = par.L };
    d.G  = FATOR_FANTASMAS * par.h;
    d.Gi = FATOR_INTERNAS * par.h;
    d.R  = (int)ceil(d.G / (d.L / P));

    // Estado inicial: todos geram tudo e ficam com a sua parte (sem comunicacao)
    int   N;
    float massa;
    Particula *todas = gerar_particulas(&par, &N, &massa);
    Fisica f;
    fisica_preparar(&f, &par, massa);

    Vetor atual = { 0 }, novo = { 0 }, envio = { 0 }, recebidas = { 0 };
    for (int i = 0; i < N; i++) {
        if (dono(&d, todas[i].x[2]) == rank) anexar(&atual, &todas[i]);
    }
    int nl = atual.n;
    for (int i = 0; i < N; i++) {
        if (dono(&d, todas[i].x[2]) != rank && na_faixa(&d, rank, todas[i].x[2], d.G)) {
            anexar(&atual, &todas[i]);
        }
    }
    int ni = separar_internas(&d, atual.p + nl, atual.n - nl);
    free(todas);

    Grade g;
    grade_criar(&g, par.h, par.L, (float)(faixa_ini(&d, rank) - d.G),
                (float)(faixa_fim(&d, rank) + d.G));
    if (rank == 0) {
        printf("%s: P = %d, T = %d, %d particulas, cena %s, faixa %.4g (%.2f h), "
               "alcance da troca %d\n", versao, P, threads, N, nome_cena(par.cena),
               d.L / P, d.L / P / par.h, d.R);
    }

    TemposProcesso tp = { 0 };
    long   passo = 0;
    int    moveu = 0, convergiu = 0;
    double rms = 0, soma_fantasmas = 0, bytes = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    while (passo < par.max_passos) {
        // Fase 1: computacao local
        double t = MPI_Wtime();
        if (grade_montar(&g, atual.p, atual.n) != 0) {
            fprintf(stderr, "processo %d: particula fora da grade\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        calcular_densidade(&g, atual.p, 0, nl + ni, &f);
        calcular_aceleracao(&g, atual.p, 0, nl, &f);
        if (passo == 0) {
            leapfrog_inicio(atual.p, nl, &f);
        } else {
            leapfrog_passo(atual.p, nl, &f);
        }
        passo++;
        soma_fantasmas += atual.n - nl;
        double t1 = MPI_Wtime();
        tp.t_local += t1 - t;

        // Fase 2: verificacao coletiva
        int64_t meu[3], total[3];
        meu[0] = soma_v2_quantizada(atual.p, nl, &meu[1]);
        meu[2] = nl;
        double ta = MPI_Wtime();
        MPI_Allreduce(meu, total, 3, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        tp.t_allreduce += MPI_Wtime() - ta;
        rms = velocidade_rms(total[0], N);
        if (total[2] != N || total[1] > 0 || rms > RMS_LIMITE) {
            if (rank == 0) {
                fprintf(stderr, "passo %ld: %s\n", passo, total[2] != N
                        ? "o total de particulas mudou (erro na troca)"
                        : "simulacao instavel (passo de tempo grande demais?)");
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (rank == 0 && par.debug > 0 && passo % par.debug == 0) {
            printf("passo %ld  rms %.5f  locais(r0) %d  fantasmas(r0) %d\n", passo, rms,
                   nl, atual.n - nl);
        }
        moveu |= rms >= par.eps;
        int parar = moveu && rms < par.eps;
        convergiu = parar;
        double t2 = MPI_Wtime();
        tp.t_verifica += t2 - t1;
        if (parar) {
            break;
        }

        // Fase 3: troca com os vizinhos (migracao + fantasmas)
        if (passo < par.max_passos) {
            bytes += trocar(&d, &atual, nl, &novo, &envio, &recebidas, &nl, &ni);
        }
        tp.t_troca += MPI_Wtime() - t2;
    }
    double tempo = MPI_Wtime() - t0;

    tp.fantasmas_med = soma_fantasmas / (double)passo;
    tp.kb_por_passo  = bytes / 1024.0 / (double)passo;
    tp.locais        = nl;
    Resultado r = { 0 };
    juntar_tempos(&tp, &par, versao, threads, passo, &r);

    // Posicoes finais na raiz, em ordem de id (para comparar com a serial)
    if (par.arq_saida) {
        int *cont = NULL, *desl = NULL;
        Particula *final = NULL;
        if (rank == 0) {
            cont  = alocar(sizeof(int) * (size_t)P);
            desl  = alocar(sizeof(int) * (size_t)P);
            final = alocar(sizeof(Particula) * (size_t)N);
        }
        int meus_bytes = nl * (int)sizeof(Particula);
        MPI_Gather(&meus_bytes, 1, MPI_INT, cont, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            desl[0] = 0;
            for (int q = 1; q < P; q++) desl[q] = desl[q - 1] + cont[q - 1];
        }
        MPI_Gatherv(atual.p, meus_bytes, MPI_BYTE, final, cont, desl, MPI_BYTE, 0,
                    MPI_COMM_WORLD);
        if (rank == 0) {
            ordenar_por_id(final, N);
            gravar_posicoes(par.arq_saida, final, N);
            free(final);
            free(cont);
            free(desl);
        }
    }

    if (rank == 0) {
        printf("passos %ld  convergiu %d  rms %.5f  tempo %.3f s (%.3f ms/passo)\n", passo,
               convergiu, rms, tempo, 1e3 * tempo / (double)passo);
        printf("medias por processo: local %.3f s  verifica %.3f s  troca %.3f s  "
               "fantasmas %.0f  enviados %.1f KB/passo\n", r.t_local_med, r.t_verifica_med,
               r.t_troca_med, r.fantasmas_med, r.kb_enviados_med);
        if (par.arq_csv) {
            r.versao      = versao;
            r.processos   = P;
            r.threads     = threads;
            r.n           = N;
            r.passos      = passo;
            r.convergiu   = convergiu;
            r.rms_final   = rms;
            r.tempo_total = tempo;
            gravar_csv(&par, &r);
        }
    }

    grade_liberar(&g);
    free(atual.p);
    free(novo.p);
    free(envio.p);
    free(recebidas.p);
    MPI_Finalize();
    return 0;
}
