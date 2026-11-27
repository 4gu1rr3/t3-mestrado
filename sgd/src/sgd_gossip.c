/* SGD descentralizado por gossip (D-PSGD) no modelo de fases paralelas.
 *
 * O mesmo fonte gera as duas versoes:
 *   sgd_gossip      mpicc            MPI puro, 1 thread por processo
 *   sgd_gossip_omp  mpicc -fopenmp   hibrido, OMP_NUM_THREADS threads por processo
 *
 * Protocolo (README, "Algoritmo"):
 *   - a raiz le os CSVs e envia a cada processo 1/P do treino e da validacao
 *     (MPI_Send / MPI_Recv, TAG_DADOS); o treino vai em blocos contiguos ou,
 *     com --estratificar, com cada classe repartida igualmente;
 *   - todos iniciam os mesmos pesos (mesma semente) e repetem, em rodadas:
 *       fase 1  computacao local: k passos de SGD com b/P exemplos da propria
 *               fatia e, a cada v rodadas, a avaliacao na sua fatia da validacao;
 *       fase 2  a cada v rodadas: MPI_Allreduce (SUM dos acertos e da perda,
 *               MAX da divergencia); para se acuracia >= alvo e
 *               divergencia <= eps;
 *       fase 3  gossip: MPI_Sendrecv dos pesos com os vizinhos do anel
 *               (rank-1 e rank+1) e media dos tres; ou, com --troca global,
 *               MPI_Allreduce dos pesos / P;
 *   - no fim, MPI_Allreduce dos pesos / P da o modelo unico, avaliado no teste.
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

#include "dataset.h"
#include "sgd_base.h"
#include "sgd_modelo.h"
#include "sgd_tempos.h"

#define TAG_PESOS 1
#define TAG_DADOS 2

// Fatias locais do treino e da validacao; o teste fica so na raiz
typedef struct {
    int      n_treino, n_valid, n_teste;
    float   *x_treino, *x_valid, *x_teste;
    uint8_t *y_treino, *y_valid, *y_teste;
} Fatia;

// malloc que aborta todos os processos se faltar memoria
// (os outros podem estar parados num MPI_Recv e nunca saberiam do erro)
static void *alocar(size_t bytes)
{
    void *ptr = malloc(bytes);
    if (!ptr) {
        fprintf(stderr, "sem memoria (%zu bytes)\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return ptr;
}

// Libera as fatias locais
static void liberar_fatia(Fatia *f)
{
    free(f->x_treino);
    free(f->x_valid);
    free(f->x_teste);
    free(f->y_treino);
    free(f->y_valid);
    free(f->y_teste);
}

// --estratificar: ordena os exemplos por classe e reparte em rodizio (o j-esimo vai
// para o processo j % P); cada um recebe bloco_tam exemplos, com todas as classes
static void dividir_estratificado(const uint8_t *rotulos, int n, int P, int *dono)
{
    int cont[N_CLASSES] = { 0 }, pos[N_CLASSES];
    for (int i = 0; i < n; i++) {
        cont[rotulos[i]]++;
    }

    // Posicao do proximo exemplo de cada classe na ordem por classe
    pos[0] = 0;
    for (int c = 1; c < N_CLASSES; c++) {
        pos[c] = pos[c - 1] + cont[c - 1];
    }
    for (int i = 0; i < n; i++) {
        dono[i] = pos[rotulos[i]]++ % P;
    }
}

// Monta a fatia do processo q na ordem do CSV (P = 1: o treino inteiro, como na serial)
static void juntar_fatia(const Dataset *d, const int *dono, int n, int q,
                         uint8_t *px, uint8_t *y)
{
    int j = 0;
    for (int i = 0; i < n; i++) {
        if (dono[i] == q) {
            memcpy(px + (size_t)j * N_FEAT, d->pixels + (size_t)i * N_FEAT, N_FEAT);
            y[j] = d->rotulos[i];
            j++;
        }
    }
}

// Fase 2: junta os acertos, a perda e a divergencia de todos e decide se para
static int verificar(const Parametros *p, long rodada, long acertos, double soma_perda,
                     double minha_divergencia, double *acc, double *divergencia,
                     int *convergiu, double *t_allreduce)
{
    double somas[2] = { (double)acertos, soma_perda };

    // Soma acertos e perda e pega a maior divergencia (inclui a espera pelo mais lento)
    double t = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, somas, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&minha_divergencia, divergencia, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    *t_allreduce += MPI_Wtime() - t;

    // Acuracia global: acertos de todas as copias, cada uma na sua fatia
    *acc = somas[0] / N_VALID;

    // Epocas feitas, contando os passos desta rodada
    double epocas = calcular_epocas(rodada + 1, p);

    // Criterio de parada
    int terminou = criterio_parada(p, *acc, *divergencia, epocas, convergiu);

    // --debug: so a raiz imprime
    if (p->debug) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            printf("rodada %6ld  epoca %7.3f  acc %.4f  perda %.4f  div %.3e\n",
                   rodada, epocas, *acc, somas[1] / N_VALID, *divergencia);
        }
    }
    return terminou;
}

// Fase 3 (gossip): troca os pesos com os vizinhos do anel e faz a media dos tres
// Sendrecv, porque com todos dando Send primeiro (800 KB) o anel travaria
// Devolve a divergencia local ||w - media|| / ||media||, usada na proxima fase 2
static double trocar_gossip(Modelo *m, float *buf_esq, float *buf_dir, int rank, int P)
{
    // P = 1: nao ha vizinhos
    if (P == 1) {
        return 0.0;
    }
    const int esq = (rank - 1 + P) % P;
    const int dir = (rank + 1) % P;
    const int n   = (int)m->n_pesos;
    float    *w   = m->pesos;

    // Envia os meus pesos a direita e recebe os da esquerda
    MPI_Sendrecv(w, n, MPI_FLOAT, dir, TAG_PESOS, buf_esq, n, MPI_FLOAT, esq, TAG_PESOS,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Envia os meus pesos a esquerda e recebe os da direita (com P = 2 ja recebi)
    if (P > 2) {
        MPI_Sendrecv(w, n, MPI_FLOAT, esq, TAG_PESOS, buf_dir, n, MPI_FLOAT, dir, TAG_PESOS,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Media com os vizinhos (P = 2: media de dois) e normas da divergencia, em serie
    double dif2 = 0.0, media2 = 0.0;
    for (int i = 0; i < n; i++) {
        float media = (P == 2) ? (buf_esq[i] + w[i]) / 2.0f
                               : (buf_esq[i] + w[i] + buf_dir[i]) / 3.0f;
        double d = (double)w[i] - (double)media;
        dif2   += d * d;
        media2 += (double)media * (double)media;
        w[i] = media;
    }
    return sqrt(dif2) / sqrt(media2);
}

// Fase 3 (--troca global): media exata de todos os modelos
static void trocar_global(Modelo *m, int P)
{
    // Soma os pesos de todos os processos; todos recebem a soma
    MPI_Allreduce(MPI_IN_PLACE, m->pesos, (int)m->n_pesos, MPI_FLOAT, MPI_SUM,
                  MPI_COMM_WORLD);

    // Divide por P, em serie
    for (long i = 0; i < m->n_pesos; i++) {
        m->pesos[i] /= (float)P;
    }
}

int main(int argc, char **argv)
{
#ifdef _OPENMP
    int nivel;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &nivel);

    // So a thread mestre chama o MPI: confere se a instalacao suporta FUNNELED
    if (nivel < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI sem suporte a MPI_THREAD_FUNNELED (nivel %d)\n", nivel);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const char *versao = "hibrido";
    int threads = omp_get_max_threads();
#else
    MPI_Init(&argc, &argv);
    const char *versao = "mpi";
    int threads = 1;
#endif
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    Parametros p;
    if (ler_parametros(argc, argv, 0, &p)) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (p.batch % P != 0) {
        if (rank == 0) {
            fprintf(stderr, "erro: -b %d nao e multiplo de P = %d\n", p.batch, P);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Resultado r = { .versao = versao, .processos = P, .threads = threads };

    // Distribuicao dos dados: cada processo aloca a sua fatia
    Fatia f = { 0 };
    f.n_treino = bloco_tam(N_TREINO, P, rank);
    f.n_valid  = bloco_tam(N_VALID, P, rank);
    const size_t px_treino = (size_t)f.n_treino * N_FEAT;
    const size_t px_valid  = (size_t)f.n_valid * N_FEAT;
    f.x_treino = alocar(sizeof(float) * px_treino);
    f.x_valid  = alocar(sizeof(float) * px_valid);
    f.y_treino = alocar((size_t)f.n_treino);
    f.y_valid  = alocar((size_t)f.n_valid);

    double t_ini = MPI_Wtime();

    // A raiz le os CSVs e envia a cada processo a sua fatia
    if (rank == 0) {
        Dataset treino, teste;

        // Le o dataset
        if (ler_dataset(p.dir_dados, TREINO_CSV, N_TREINO + N_VALID, &treino) ||
            ler_dataset(p.dir_dados, TESTE_CSV, N_TESTE, &teste)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Erro na leitura do dataset
        if (treino.n != N_TREINO + N_VALID || teste.n != N_TESTE) {
            fprintf(stderr, "dataset incompleto: %d linhas de treino (esperado %d) "
                            "e %d de teste (%d)\n",
                    treino.n, N_TREINO + N_VALID, teste.n, N_TESTE);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Tempo de leitura
        r.t_leitura = MPI_Wtime() - t_ini;
        t_ini = MPI_Wtime();

        // A validacao comeca na linha N_TREINO do train.csv
        const uint8_t *px_v = treino.pixels + (size_t)N_TREINO * N_FEAT;
        const uint8_t *y_v  = treino.rotulos + N_TREINO;

        // --estratificar: dono de cada exemplo e buffer para montar as fatias
        int     *dono  = NULL;
        uint8_t *px_tb = NULL, *y_tb = NULL;
        if (p.estratificar) {
            dono  = alocar(sizeof(int) * N_TREINO);
            px_tb = alocar(px_treino);
            y_tb  = alocar((size_t)f.n_treino);
            dividir_estratificado(treino.rotulos, N_TREINO, P, dono);
        }

        // Envia a cada processo q a sua fatia: 4 mensagens
        for (int q = 1; q < P; q++) {
            int ini_t = bloco_inicio(N_TREINO, P, q), n_t = bloco_tam(N_TREINO, P, q);
            int ini_v = bloco_inicio(N_VALID, P, q),  n_v = bloco_tam(N_VALID, P, q);

            // Treino: bloco contiguo ou fatia estratificada montada no buffer
            const uint8_t *px_t = treino.pixels + (size_t)ini_t * N_FEAT;
            const uint8_t *y_t  = treino.rotulos + ini_t;
            if (p.estratificar) {
                juntar_fatia(&treino, dono, N_TREINO, q, px_tb, y_tb);
                px_t = px_tb;
                y_t  = y_tb;
            }

            // Pixels e rotulos do treino, depois pixels e rotulos da validacao
            MPI_Send(px_t, n_t * N_FEAT, MPI_UINT8_T, q, TAG_DADOS, MPI_COMM_WORLD);
            MPI_Send(y_t, n_t, MPI_UINT8_T, q, TAG_DADOS, MPI_COMM_WORLD);
            MPI_Send(px_v + (size_t)ini_v * N_FEAT, n_v * N_FEAT, MPI_UINT8_T,
                     q, TAG_DADOS, MPI_COMM_WORLD);
            MPI_Send(y_v + ini_v, n_v, MPI_UINT8_T, q, TAG_DADOS, MPI_COMM_WORLD);
        }

        // Converte a fatia da propria raiz
        if (p.estratificar) {
            juntar_fatia(&treino, dono, N_TREINO, 0, px_tb, y_tb);
            converter_float(px_tb, f.x_treino, px_treino);
            memcpy(f.y_treino, y_tb, (size_t)f.n_treino);
        } else {
            converter_float(treino.pixels, f.x_treino, px_treino);
            memcpy(f.y_treino, treino.rotulos, (size_t)f.n_treino);
        }
        free(dono);
        free(px_tb);
        free(y_tb);
        converter_float(px_v, f.x_valid, px_valid);
        memcpy(f.y_valid, y_v, (size_t)f.n_valid);

        // Teste inteiro, para a avaliacao final do modelo medio
        f.n_teste = N_TESTE;
        f.x_teste = alocar(sizeof(float) * (size_t)N_TESTE * N_FEAT);
        f.y_teste = alocar(N_TESTE);
        converter_float(teste.pixels, f.x_teste, (size_t)N_TESTE * N_FEAT);
        memcpy(f.y_teste, teste.rotulos, N_TESTE);

        liberar_dataset(&treino);
        liberar_dataset(&teste);
    } else {
        uint8_t *buf_treino = alocar(px_treino);
        uint8_t *buf_valid  = alocar(px_valid);

        // Os outros recebem a sua fatia, na mesma ordem dos envios
        MPI_Recv(buf_treino, (int)px_treino, MPI_UINT8_T, 0, TAG_DADOS, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Recv(f.y_treino, f.n_treino, MPI_UINT8_T, 0, TAG_DADOS, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Recv(buf_valid, (int)px_valid, MPI_UINT8_T, 0, TAG_DADOS, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Recv(f.y_valid, f.n_valid, MPI_UINT8_T, 0, TAG_DADOS, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);

        // Converte so depois de receber tudo, para nao atrasar a raiz
        converter_float(buf_treino, f.x_treino, px_treino);
        converter_float(buf_valid, f.x_valid, px_valid);
        free(buf_treino);
        free(buf_valid);
    }

    // Espera todos terem a sua fatia: t_distribui inclui o processo mais lento
    MPI_Barrier(MPI_COMM_WORLD);
    r.t_distribui = MPI_Wtime() - t_ini;

    // Modelo: mesma semente em todos os processos, mesmos pesos iniciais
    Modelo m;
    if (modelo_criar(&m, p.oculta)) {
        fprintf(stderr, "rank %d: sem memoria para o modelo\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    modelo_iniciar(&m, p.semente);

    // Minibatch local: b/P exemplos por passo, sorteados da propria fatia
    const int nb = p.batch / P;
    if (nb > f.n_treino) {
        fprintf(stderr, "rank %d: b/P = %d maior que a fatia (%d)\n", rank, nb, f.n_treino);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Buffers do passo e amostrador (semente + 1 + rank: o rank 0 usa a da serial)
    Trabalho   trab;
    Amostrador amostras;
    if (trabalho_criar(&trab, &m, nb) ||
        amostrador_criar(&amostras, f.n_treino, p.semente + 1 + (uint64_t)rank)) {
        fprintf(stderr, "rank %d: sem memoria para o treino\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Buffers da fase 3: pesos dos vizinhos da esquerda e da direita
    float *buf_esq = alocar(sizeof(float) * (size_t)m.n_pesos);
    float *buf_dir = alocar(sizeof(float) * (size_t)m.n_pesos);

    TemposProcesso tempos = { 0 };
    long   rodada = 0;
    int    terminou = 0;
    double divergencia_local = 0.0, acc = 0.0, divergencia = 0.0;

    // Todos comecam a contar o tempo juntos
    MPI_Barrier(MPI_COMM_WORLD);

    // Inicio do tempo_total
    double t0 = MPI_Wtime();
    while (!terminou) {
        double t = MPI_Wtime();

        // Fase 1: k passos de SGD locais, sem comunicacao (OpenMP dentro do passo_sgd)
        for (int passo = 0; passo < p.passos_locais; passo++) {
            const int *lote = amostrador_lote(&amostras, nb);
            passo_sgd(&m, &trab, f.x_treino, f.y_treino, lote, nb, p.lr);
        }
        tempos.t_local += MPI_Wtime() - t;

        // Fase 1: a cada v rodadas, avalia o meu modelo na minha fatia da validacao
        const int verifica = rodada % p.intervalo_verif == 0;
        long   acertos     = 0;
        double soma_perda  = 0.0;
        if (verifica) {
            t = MPI_Wtime();
            avaliar(&m, f.x_valid, f.y_valid, f.n_valid, &acertos, &soma_perda);
            tempos.t_avalia += MPI_Wtime() - t;
        }

        // Fase 2: junta as avaliacoes de todos e decide se para
        if (verifica) {
            t = MPI_Wtime();
            terminou = verificar(&p, rodada, acertos, soma_perda, divergencia_local, &acc,
                                 &divergencia, &r.convergiu, &tempos.t_allreduce);
            tempos.t_verifica += MPI_Wtime() - t;
        }

        // Fase 3: se nao terminou, troca os pesos em busca de convergencia
        if (!terminou) {
            t = MPI_Wtime();
            if (p.troca == TROCA_GOSSIP) {
                divergencia_local = trocar_gossip(&m, buf_esq, buf_dir, rank, P);
            } else {
                trocar_global(&m, P);
            }
            tempos.t_troca += MPI_Wtime() - t;
        }
        rodada++;
    }
    r.tempo_total = MPI_Wtime() - t0;
    r.rodadas     = rodada;
    r.epocas      = calcular_epocas(rodada, &p);
    r.acc_valid   = acc;
    r.divergencia = divergencia;

    // Final, fora do tempo_total: a media exata das copias e o modelo unico
    trocar_global(&m, P);

    // Junta os tempos de todos na raiz
    juntar_tempos(&tempos, &p, versao, threads, rodada, &r);

    // A raiz avalia o modelo medio no teste e grava os resultados
    int erro = 0;
    if (rank == 0) {
        long   acertos;
        double soma_perda;
        avaliar(&m, f.x_teste, f.y_teste, f.n_teste, &acertos, &soma_perda);
        r.acc_teste = (double)acertos / f.n_teste;

        printf("sgd_gossip (%s, %s, P = %d, T = %d): %ld rodadas, %.2f epocas, %s; "
               "acc valid %.4f, teste %.4f; divergencia %.2e; tempo %.3f s\n",
               versao, p.troca == TROCA_GLOBAL ? "global" : "gossip", P, threads,
               r.rodadas, r.epocas, r.convergiu ? "convergiu" : "NAO convergiu",
               r.acc_valid, r.acc_teste, r.divergencia, r.tempo_total);

        if (p.arq_saida) {
            erro |= salvar_pesos(&m, p.arq_saida);
        }
        if (p.arq_csv) {
            erro |= escrever_csv(p.arq_csv, &p, &r);
        }
    }

    free(buf_esq);
    free(buf_dir);
    amostrador_liberar(&amostras);
    trabalho_liberar(&trab);
    modelo_liberar(&m);
    liberar_fatia(&f);
    MPI_Finalize();
    return erro;
}
