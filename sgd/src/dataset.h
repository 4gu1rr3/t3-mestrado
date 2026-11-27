/* Leitura do Fashion-MNIST em CSV (trazida do T2 do mestrado).
 *
 * Formato: uma linha de cabecalho; depois uma imagem por linha, com p0..p783 (0-255)
 * e o rotulo (0-9) na ultima coluna. O CSV e lido uma vez para uint8; a conversao
 * para float ([0, 1], pixel / 255.0f) fica com quem vai calcular.
 * So a raiz (ou a serial) le os arquivos.
 */
#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>
#include <stdint.h>

#define TREINO_CSV "train.csv"
#define TESTE_CSV  "test.csv"

typedef struct {
    int      n;        // numero de amostras
    uint8_t *pixels;   // n x N_FEAT
    uint8_t *rotulos;  // n
} Dataset;

// Le as max_linhas primeiras amostras de dir/arquivo. Retorna 0 se ok.
int  ler_dataset(const char *dir, const char *arquivo, int max_linhas, Dataset *d);
void liberar_dataset(Dataset *d);

// Converte n_valores pixels uint8 para float em [0, 1]
void converter_float(const uint8_t *origem, float *destino, size_t n_valores);

#endif
