/* Versao sequencial: SGD com minibatch b no conjunto de treino inteiro.
 *
 * E a referencia de corretude (sgd_gossip com P = 1 tem que dar os mesmos pesos)
 * e a base do speedup. Faz o mesmo laco do sgd_gossip com um processo so: k
 * passos por rodada, verificacao na validacao inteira a cada v rodadas, e
 * nenhuma troca. Para quando a acuracia passa de --alvo (a divergencia e 0 com
 * um modelo so) ou no --max-epocas.
 *
 * C puro (gcc, sem MPI nem OpenMP); tempo com clock_gettime(CLOCK_MONOTONIC).
 * A semente do embaralhamento e --semente + 1 + 0, a mesma do rank 0.
 *
 * Tempos (README, "Medicoes"):
 *   t_leitura    leitura dos CSVs;
 *   t_distribui  conversao para float (o que cada processo MPI faz depois de
 *                receber a sua fatia; aqui nao ha distribuicao);
 *   tempo_total  laco de treino, ate a decisao de parar;
 *   t_local_med / t_avalia_med / t_verifica_med  passos de SGD / avaliacoes
 *                na validacao / criterio de parada (como nas versoes MPI).
 */
#define _POSIX_C_SOURCE 199309L   // clock_gettime com -std=c11
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "dataset.h"
#include "sgd_base.h"
#include "sgd_modelo.h"

static double agora(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    Parametros p;
    if (ler_parametros(argc, argv, 1, &p)) {
        return 1;
    }

    Resultado r = { .versao = "serial", .processos = 1, .threads = 1, .nos = 1 };

    // 1. Leitura: train.csv tem o treino e depois a validacao; test.csv e o teste
    double  t = agora();
    Dataset treino, teste;
    if (ler_dataset(p.dir_dados, TREINO_CSV, N_TREINO + N_VALID, &treino)) {
        return 1;
    }
    if (ler_dataset(p.dir_dados, TESTE_CSV, N_TESTE, &teste)) {
        return 1;
    }
    if (treino.n != N_TREINO + N_VALID || teste.n != N_TESTE) {
        fprintf(stderr, "dataset incompleto: %d linhas de treino (esperado %d) e %d de teste (%d)\n",
                treino.n, N_TREINO + N_VALID, teste.n, N_TESTE);
        return 1;
    }
    r.t_leitura = agora() - t;

    // 2. Conversao para float (pixel / 255)
    t = agora();
    float *x_treino = malloc(sizeof(float) * (size_t)treino.n * N_FEAT);
    float *x_teste  = malloc(sizeof(float) * (size_t)teste.n * N_FEAT);
    if (!x_treino || !x_teste) {
        fprintf(stderr, "sem memoria para os dados\n");
        return 1;
    }
    converter_float(treino.pixels, x_treino, (size_t)treino.n * N_FEAT);
    converter_float(teste.pixels, x_teste, (size_t)teste.n * N_FEAT);
    r.t_distribui = agora() - t;

    const float   *x_valid = x_treino + (size_t)N_TREINO * N_FEAT;
    const uint8_t *y_valid = treino.rotulos + N_TREINO;

    // 3. Modelo (mesma semente das versoes MPI), buffers e amostrador
    Modelo     m;
    Trabalho   trab;
    Amostrador amostras;
    if (modelo_criar(&m, p.oculta) || trabalho_criar(&trab, &m, p.batch) ||
        amostrador_criar(&amostras, N_TREINO, p.semente + 1)) {
        fprintf(stderr, "sem memoria para o modelo\n");
        return 1;
    }
    modelo_iniciar(&m, p.semente);

    // 4. Laco de treino: o do sgd_gossip com P = 1 (fase 1 e fase 2, sem fase 3)
    long   rodada   = 0;
    int    terminou = 0;
    double t_local = 0.0, t_avalia = 0.0, t_verifica = 0.0;

    double t0 = agora();
    while (!terminou) {
        t = agora();
        for (int passo = 0; passo < p.passos_locais; passo++) {
            const int *lote = amostrador_lote(&amostras, p.batch);
            passo_sgd(&m, &trab, x_treino, treino.rotulos, lote, p.batch, p.lr);
        }
        t_local += agora() - t;

        if (rodada % p.intervalo_verif == 0) {
            t = agora();
            long   acertos;
            double soma_perda;
            avaliar(&m, x_valid, y_valid, N_VALID, &acertos, &soma_perda);
            t_avalia += agora() - t;

            t = agora();
            r.acc_valid = (double)acertos / N_VALID;
            double epocas = calcular_epocas(rodada + 1, &p);
            terminou = criterio_parada(&p, r.acc_valid, 0.0, epocas, &r.convergiu);
            t_verifica += agora() - t;

            if (p.debug) {
                printf("rodada %6ld  epoca %7.3f  acc %.4f  perda %.4f\n",
                       rodada, epocas, r.acc_valid, soma_perda / N_VALID);
            }
        }
        rodada++;
    }
    r.tempo_total    = agora() - t0;
    r.rodadas        = rodada;
    r.epocas         = calcular_epocas(rodada, &p);
    r.divergencia    = 0.0;
    r.t_local_med    = t_local;
    r.t_avalia_med   = t_avalia;
    r.t_verifica_med = t_verifica;
    r.t_troca_med    = 0.0;

    // 5. Fora do tempo: teste, pesos e CSV
    long   acertos;
    double soma_perda;
    avaliar(&m, x_teste, teste.rotulos, N_TESTE, &acertos, &soma_perda);
    r.acc_teste = (double)acertos / N_TESTE;

    printf("sgd_serial: %ld rodadas, %.2f epocas, %s; acc valid %.4f, teste %.4f; "
           "tempo %.3f s (local %.3f, avalia %.3f, verifica %.3f)\n",
           r.rodadas, r.epocas, r.convergiu ? "convergiu" : "NAO convergiu",
           r.acc_valid, r.acc_teste, r.tempo_total, t_local, t_avalia, t_verifica);

    int erro = 0;
    if (p.arq_saida) {
        erro |= salvar_pesos(&m, p.arq_saida);
    }
    if (p.arq_csv) {
        erro |= escrever_csv(p.arq_csv, &p, &r);
    }

    amostrador_liberar(&amostras);
    trabalho_liberar(&trab);
    modelo_liberar(&m);
    free(x_treino);
    free(x_teste);
    liberar_dataset(&treino);
    liberar_dataset(&teste);
    return erro;
}
