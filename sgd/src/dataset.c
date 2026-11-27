/* Leitura do Fashion-MNIST em CSV. Interface em dataset.h.
 */
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "sgd_base.h"

#define TAM_LINHA 8192

static int ler_campo(const char **s)
{
    const char *c = *s;
    if (*c < '0' || *c > '9') {
        return -1;
    }
    int v = 0;
    while (*c >= '0' && *c <= '9' && v < 1000) {
        v = v * 10 + (*c++ - '0');
    }
    *s = c;
    return v;
}

int ler_dataset(const char *dir, const char *arquivo, int max_linhas, Dataset *d)
{
    char caminho[4096];
    snprintf(caminho, sizeof caminho, "%s/%s", dir, arquivo);

    FILE *f = fopen(caminho, "r");
    if (!f) {
        perror(caminho);
        return 1;
    }

    static char linha[TAM_LINHA];
    if (!fgets(linha, sizeof linha, f)) {
        fprintf(stderr, "%s: arquivo vazio\n", caminho);
        fclose(f);
        return 1;
    }

    int cap = max_linhas < 1024 ? max_linhas : 1024;
    d->n       = 0;
    d->pixels  = malloc((size_t)cap * N_FEAT);
    d->rotulos = malloc((size_t)cap);

    while (d->n < max_linhas && fgets(linha, sizeof linha, f)) {
        if (linha[0] == '\n' || linha[0] == '\r') {
            continue;
        }

        if (d->n == cap) {
            cap = cap * 2 < max_linhas ? cap * 2 : max_linhas;
            d->pixels  = realloc(d->pixels, (size_t)cap * N_FEAT);
            d->rotulos = realloc(d->rotulos, (size_t)cap);
        }

        uint8_t    *px = d->pixels + (size_t)d->n * N_FEAT;
        const char *s  = linha;
        int ok = 1;
        for (int j = 0; j < N_FEAT && ok; j++) {
            int v = ler_campo(&s);
            ok = v >= 0 && v <= 255 && *s++ == ',';
            px[j] = (uint8_t)v;
        }
        int r = ok ? ler_campo(&s) : -1;
        if (r < 0 || r >= N_CLASSES || (*s != '\n' && *s != '\r' && *s != '\0')) {
            fprintf(stderr, "%s: linha %d invalida\n", caminho, d->n + 2);
            fclose(f);
            liberar_dataset(d);
            return 1;
        }
        d->rotulos[d->n++] = (uint8_t)r;
    }

    fclose(f);
    return 0;
}

void liberar_dataset(Dataset *d)
{
    free(d->pixels);
    free(d->rotulos);
    d->pixels  = NULL;
    d->rotulos = NULL;
    d->n       = 0;
}

void converter_float(const uint8_t *origem, float *destino, size_t n_valores)
{
    for (size_t i = 0; i < n_valores; i++) {
        destino[i] = origem[i] / 255.0f;
    }
}
