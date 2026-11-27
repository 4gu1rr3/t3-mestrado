/* Teste numerico do gradiente do passo_sgd (diferencas finitas centrais).
 *
 * Num modelo pequeno (H = 6) e num minibatch aleatorio de 4 exemplos, compara o
 * gradiente da backpropagation (t.gradiente depois de um passo com lr = 0) com
 *   (perda(w + h) - perda(w - h)) / 2h
 * para cada um dos pesos, onde perda e a entropia cruzada media do minibatch,
 * calculada por avaliar(). Nao usa o dataset. Sai com 1 se algum peso falhar.
 *
 * A ReLU nao e derivavel em 0: se algum z1 = b1[j] + W1[j] . x ficar a menos de
 * h da quina, a diferenca finita atravessa a quina e da outro valor. Mudar um
 * peso em h muda z1 em no maximo h (pixels em [0, 1]), entao os dados sao
 * sorteados de novo ate todo |z1| passar de 2h.
 *
 * Uso: ./teste_gradiente
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "sgd_base.h"
#include "sgd_modelo.h"

#define H_TESTE  6
#define NB_TESTE 4
#define PASSO_H  1e-2f    // perturbacao (em float, h pequeno demais so mede ruido)
#define TOL_ABS  2e-3     // erro aceito: TOL_ABS + TOL_REL * |gradiente|
#define TOL_REL  2e-2

static double perda_media(const Modelo *m, const float *x, const uint8_t *y)
{
    long   acertos;
    double soma;
    avaliar(m, x, y, NB_TESTE, &acertos, &soma);
    return soma / NB_TESTE;
}

// Menor |z1| entre todos os neuronios e exemplos (calculado em double)
static double menor_z1(const Modelo *m, const float *x)
{
    double menor = INFINITY;
    for (int j = 0; j < m->oculta; j++) {
        for (int e = 0; e < NB_TESTE; e++) {
            double z = m->b1[j];
            for (int i = 0; i < N_FEAT; i++) {
                z += (double)m->W1[(size_t)j * N_FEAT + i] * x[(size_t)e * N_FEAT + i];
            }
            menor = fabs(z) < menor ? fabs(z) : menor;
        }
    }
    return menor;
}

int main(void)
{
    Modelo   m;
    Trabalho t;
    if (modelo_criar(&m, H_TESTE) || trabalho_criar(&t, &m, NB_TESTE)) {
        fprintf(stderr, "sem memoria\n");
        return 1;
    }
    modelo_iniciar(&m, 7);

    static float x[NB_TESTE * N_FEAT];
    uint8_t      y[NB_TESTE];
    int          idx[NB_TESTE];
    uint64_t     semente = 100;
    do {
        // Vieses aleatorios, para o gradiente deles tambem ser testado
        Rng r;
        rng_iniciar(&r, ++semente);
        for (int j = 0; j < H_TESTE; j++) {
            m.b1[j] = (float)(0.1 * rng_normal(&r));
        }
        for (int c = 0; c < N_CLASSES; c++) {
            m.b2[c] = (float)(0.1 * rng_normal(&r));
        }
        // Minibatch: pixels em [0, 1] e rotulos aleatorios, contiguos (idx = 0..nb-1)
        for (int i = 0; i < NB_TESTE * N_FEAT; i++) {
            x[i] = (float)rng_uniforme(&r);
        }
        for (int e = 0; e < NB_TESTE; e++) {
            y[e]   = (uint8_t)(rng_proximo(&r) % N_CLASSES);
            idx[e] = e;
        }
    } while (menor_z1(&m, x) < 2.0 * PASSO_H);

    // Gradiente analitico: passo com lr = 0 deixa os pesos e preenche t.gradiente
    passo_sgd(&m, &t, x, y, idx, NB_TESTE, 0.0f);

    int    falhas = 0;
    double pior   = 0.0;
    long   i_pior = -1;
    for (long i = 0; i < m.n_pesos; i++) {
        float w = m.pesos[i];
        m.pesos[i] = w + PASSO_H;
        double mais = perda_media(&m, x, y);
        m.pesos[i] = w - PASSO_H;
        double menos = perda_media(&m, x, y);
        m.pesos[i] = w;

        double numerico = (mais - menos) / (2.0 * PASSO_H);
        double analitico = t.gradiente[i];
        double erro = fabs(numerico - analitico);
        if (erro > TOL_ABS + TOL_REL * fabs(analitico)) {
            if (falhas < 10) {
                printf("peso %6ld: analitico %+.6f numerico %+.6f\n", i, analitico, numerico);
            }
            falhas++;
        }
        if (erro > pior) {
            pior   = erro;
            i_pior = i;
        }
    }

    printf("teste_gradiente: semente %llu, %ld pesos, maior erro absoluto %.2e (peso %ld), "
           "falhas %d\n", (unsigned long long)semente, m.n_pesos, pior, i_pior, falhas);
    trabalho_liberar(&t);
    modelo_liberar(&m);
    return falhas > 0;
}
