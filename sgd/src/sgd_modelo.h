/* MLP 784 -> H -> 10 (ReLU, softmax, entropia cruzada), o passo de SGD e a
 * avaliacao.
 *
 * Os pesos ficam num vetor so (W1 | b1 | W2 | b2), para a fase 3 trocar o modelo
 * inteiro numa mensagem:
 *   W1: H x N_FEAT   (linha j = pesos de entrada do neuronio escondido j)
 *   b1: H
 *   W2: N_CLASSES x H
 *   b2: N_CLASSES
 *
 * OpenMP (so no hibrido e so na fase 1, a computacao local; sem -fopenmp os
 * pragmas sao ignorados): no passo_sgd o trabalho e dividido por NEURONIO
 * (linha de W1); no avaliar, por EXEMPLO, com as somas feitas depois em serie.
 * Cada soma de ponto flutuante e feita inteira por uma thread, na mesma ordem
 * que a serial, entao os resultados nao dependem do numero de threads
 * (README, "Versoes").
 */
#ifndef SGD_MODELO_H
#define SGD_MODELO_H

#include "sgd_base.h"

typedef struct {
    int    oculta;    // H
    long   n_pesos;   // H*N_FEAT + H + N_CLASSES*H + N_CLASSES
    float *pesos;     // vetor unico com W1, b1, W2, b2
    float *W1, *b1, *W2, *b2;   // apontam para dentro de pesos
} Modelo;

// Buffers de um passo (ativacoes, deltas e gradiente), alocados uma vez
typedef struct {
    int    max_batch;
    float *escondida;  // max_batch x H (saida da ReLU)
    float *saida;      // max_batch x N_CLASSES (probabilidades)
    float *delta_esc;  // max_batch x H
    float *gradiente;  // n_pesos
} Trabalho;

int  modelo_criar(Modelo *m, int oculta);
void modelo_liberar(Modelo *m);

// Inicializacao He com a semente: todos os processos geram os mesmos pesos
void modelo_iniciar(Modelo *m, uint64_t semente);

int  trabalho_criar(Trabalho *t, const Modelo *m, int max_batch);
void trabalho_liberar(Trabalho *t);

// Um passo de SGD nos exemplos idx[0..nb): forward, backprop e w <- w - lr * gradiente
void passo_sgd(Modelo *m, Trabalho *t, const float *x, const uint8_t *y,
               const int *idx, int nb, float lr);

// Avalia o modelo em n exemplos: acertos e soma da perda (entropia cruzada)
void avaliar(const Modelo *m, const float *x, const uint8_t *y, int n,
             long *acertos, double *soma_perda);

// Grava os pesos em binario (--saida); retorna 0 se ok
int salvar_pesos(const Modelo *m, const char *arq);

#endif
