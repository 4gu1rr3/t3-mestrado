/* MLP e passo de SGD. Interface, layout dos pesos e regra do OpenMP em
 * sgd_modelo.h.
 *
 * Regra do OpenMP (invariante do README): so a computacao local da fase 1 e
 * paralela, o passo_sgd e o avaliar. No passo, paralelizar por neuronio
 * escondido (linhas de W1), por exemplo independente ou por peso; no avaliar,
 * por exemplo. Sempre schedule(static) e nunca reduction em float ou double:
 * cada soma e feita inteira por uma thread, sempre na mesma ordem, entao o
 * resultado nao depende do numero de threads.
 *
 * Notacao do passo (nb exemplos do minibatch, H neuronios escondidos):
 *   z1 = W1 x + b1,  h = ReLU(z1),  z2 = W2 h + b2,  prob = softmax(z2)
 *   perda = media de -log prob[y]
 *   delta_saida = (prob - one_hot(y)) / nb          (derivada da perda em z2)
 *   delta_esc   = (W2^T delta_saida) * [z1 > 0]     (derivada em z1)
 *   gW2 = soma_e delta_saida h^T,  gW1 = soma_e delta_esc x^T
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "sgd_modelo.h"

int modelo_criar(Modelo *m, int oculta)
{
    m->oculta  = oculta;
    m->n_pesos = (long)oculta * N_FEAT + oculta + (long)N_CLASSES * oculta + N_CLASSES;
    m->pesos   = calloc((size_t)m->n_pesos, sizeof(float));
    if (!m->pesos) {
        return 1;
    }
    m->W1 = m->pesos;
    m->b1 = m->W1 + (long)oculta * N_FEAT;
    m->W2 = m->b1 + oculta;
    m->b2 = m->W2 + (long)N_CLASSES * oculta;
    return 0;
}

void modelo_liberar(Modelo *m)
{
    free(m->pesos);
    m->pesos = m->W1 = m->b1 = m->W2 = m->b2 = NULL;
}

void modelo_iniciar(Modelo *m, uint64_t semente)
{
    // He: W1 ~ N(0, sqrt(2/N_FEAT)), W2 ~ N(0, sqrt(2/H)), vieses em 0
    // Sorteio em serie, na ordem do vetor: mesma semente, mesmos pesos em todos
    Rng r;
    rng_iniciar(&r, semente);
    const int H = m->oculta;

    double desvio = sqrt(2.0 / N_FEAT);
    for (long i = 0; i < (long)H * N_FEAT; i++) {
        m->W1[i] = (float)(desvio * rng_normal(&r));
    }
    desvio = sqrt(2.0 / H);
    for (long i = 0; i < (long)N_CLASSES * H; i++) {
        m->W2[i] = (float)(desvio * rng_normal(&r));
    }
    memset(m->b1, 0, sizeof(float) * (size_t)H);
    memset(m->b2, 0, sizeof(float) * N_CLASSES);
}

int trabalho_criar(Trabalho *t, const Modelo *m, int max_batch)
{
    t->max_batch = max_batch;
    t->escondida = malloc(sizeof(float) * (size_t)max_batch * m->oculta);
    t->saida     = malloc(sizeof(float) * (size_t)max_batch * N_CLASSES);
    t->delta_esc = malloc(sizeof(float) * (size_t)max_batch * m->oculta);
    t->gradiente = malloc(sizeof(float) * (size_t)m->n_pesos);
    return !(t->escondida && t->saida && t->delta_esc && t->gradiente);
}

void trabalho_liberar(Trabalho *t)
{
    free(t->escondida);
    free(t->saida);
    free(t->delta_esc);
    free(t->gradiente);
}

// Produto escalar com 8 acumuladores, somados no fim em ordem fixa
// (deixa o laco vetorizar sem -ffast-math, e o resultado nao muda entre execucoes)
static float produto_escalar(const float *a, const float *b, int n)
{
    float s[8] = { 0 };
    int   i    = 0;
    for (; i + 8 <= n; i += 8) {
        for (int l = 0; l < 8; l++) {
            s[l] += a[i + l] * b[i + l];
        }
    }
    float total = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; i < n; i++) {
        total += a[i] * b[i];
    }
    return total;
}

// Neuronio escondido j para um exemplo: ReLU(b1[j] + W1[j] . x)
// O passo e a avaliacao usam a mesma funcao, para calcularem exatamente igual
static float neuronio_escondido(const Modelo *m, int j, const float *x)
{
    float z = m->b1[j] + produto_escalar(m->W1 + (size_t)j * N_FEAT, x, N_FEAT);
    return z > 0.0f ? z : 0.0f;
}

// Logits da saida para um exemplo: z[c] = b2[c] + W2[c] . h
static void camada_saida(const Modelo *m, const float *h, float *z)
{
    for (int c = 0; c < N_CLASSES; c++) {
        z[c] = m->b2[c] + produto_escalar(m->W2 + (size_t)c * m->oculta, h, m->oculta);
    }
}

void passo_sgd(Modelo *m, Trabalho *t, const float *x, const uint8_t *y,
               const int *idx, int nb, float lr)
{
    const int H     = m->oculta;
    float    *esc   = t->escondida;   // nb x H: h de cada exemplo
    float    *dsai  = t->saida;       // nb x N_CLASSES: prob, depois delta_saida
    float    *desc  = t->delta_esc;   // nb x H
    float    *gW1   = t->gradiente;   // mesmo layout de m->pesos
    float    *gb1   = gW1 + (size_t)H * N_FEAT;
    float    *gW2   = gb1 + H;
    float    *gb2   = gW2 + (size_t)N_CLASSES * H;

    // 1. Forward da camada escondida, dividido por neuronio
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < H; j++) {
        for (int e = 0; e < nb; e++) {
            esc[(size_t)e * H + j] = neuronio_escondido(m, j, x + (size_t)idx[e] * N_FEAT);
        }
    }

    // 2. Saida, softmax e delta_saida = (prob - one_hot) / nb, por exemplo
    const float escala = 1.0f / (float)nb;
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nb; e++) {
        float *z = dsai + (size_t)e * N_CLASSES;
        camada_saida(m, esc + (size_t)e * H, z);

        float maximo = z[0];   // subtrai o maximo para o expf nao estourar
        for (int c = 1; c < N_CLASSES; c++) {
            maximo = z[c] > maximo ? z[c] : maximo;
        }
        float soma = 0.0f;
        for (int c = 0; c < N_CLASSES; c++) {
            z[c] = expf(z[c] - maximo);
            soma += z[c];
        }
        for (int c = 0; c < N_CLASSES; c++) {
            z[c] /= soma;   // probabilidade
        }
        z[y[idx[e]]] -= 1.0f;
        for (int c = 0; c < N_CLASSES; c++) {
            z[c] *= escala;
        }
    }

    // 3. Gradiente de b2: 10 somas pequenas, em serie
    for (int c = 0; c < N_CLASSES; c++) {
        float s = 0.0f;
        for (int e = 0; e < nb; e++) {
            s += dsai[(size_t)e * N_CLASSES + c];
        }
        gb2[c] = s;
    }

    // 4. Backprop por neuronio j: tudo o que depende de j fica com uma thread so
    // (coluna j de W2, delta_esc[.][j], linha j de W1 e b1[j])
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < H; j++) {
        // gW2[c][j] = soma_e delta_saida[e][c] * h[e][j]
        for (int c = 0; c < N_CLASSES; c++) {
            float s = 0.0f;
            for (int e = 0; e < nb; e++) {
                s += dsai[(size_t)e * N_CLASSES + c] * esc[(size_t)e * H + j];
            }
            gW2[(size_t)c * H + j] = s;
        }

        // delta_esc[e][j] = (W2[.][j] . delta_saida[e]) * [h > 0]; gb1[j] = soma_e
        float sb = 0.0f;
        for (int e = 0; e < nb; e++) {
            float d = 0.0f;
            if (esc[(size_t)e * H + j] > 0.0f) {
                for (int c = 0; c < N_CLASSES; c++) {
                    d += m->W2[(size_t)c * H + j] * dsai[(size_t)e * N_CLASSES + c];
                }
            }
            desc[(size_t)e * H + j] = d;
            sb += d;
        }
        gb1[j] = sb;

        // gW1[j][.] = soma_e delta_esc[e][j] * x[e], exemplo a exemplo (em ordem)
        float *g = gW1 + (size_t)j * N_FEAT;
        memset(g, 0, sizeof(float) * N_FEAT);
        for (int e = 0; e < nb; e++) {
            float d = desc[(size_t)e * H + j];
            if (d == 0.0f) {
                continue;   // neuronio inativo neste exemplo
            }
            const float *xe = x + (size_t)idx[e] * N_FEAT;
            for (int i = 0; i < N_FEAT; i++) {
                g[i] += d * xe[i];
            }
        }
    }

    // 5. Atualizacao: w <- w - lr * gradiente, dividida por peso
    float       *w = m->pesos;
    const float *g = t->gradiente;
    const long   n = m->n_pesos;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) {
        w[i] -= lr * g[i];
    }
}

void avaliar(const Modelo *m, const float *x, const uint8_t *y, int n,
             long *acertos, double *soma_perda)
{
    // Paralelo por exemplo: cada thread grava o acerto e a perda dos seus exemplos
    // As somas ficam para o fim, em serie, entao o resultado nao depende das threads
    const int H = m->oculta;
#ifdef _OPENMP
    const int n_threads = omp_get_max_threads();
#else
    const int n_threads = 1;
#endif
    // Camada escondida: um vetor de H floats por thread
    float   *h_todas  = malloc(sizeof(float) * (size_t)H * (size_t)n_threads);
    uint8_t *acertou  = malloc((size_t)n);
    double  *perda    = malloc(sizeof(double) * (size_t)n);
    if (!h_todas || !acertou || !perda) {
        fprintf(stderr, "avaliar: sem memoria\n");
        exit(1);
    }

    #pragma omp parallel
    {
#ifdef _OPENMP
        float *h = h_todas + (size_t)omp_get_thread_num() * H;
#else
        float *h = h_todas;
#endif
        float z[N_CLASSES];

        #pragma omp for schedule(static)
        for (int e = 0; e < n; e++) {
            const float *xe = x + (size_t)e * N_FEAT;
            for (int j = 0; j < H; j++) {
                h[j] = neuronio_escondido(m, j, xe);
            }
            camada_saida(m, h, z);

            int   classe = 0;   // argmax (o primeiro em caso de empate)
            float maximo = z[0];
            for (int c = 1; c < N_CLASSES; c++) {
                if (z[c] > maximo) {
                    maximo = z[c];
                    classe = c;
                }
            }
            // -log softmax(z)[y] = log(soma exp(z - max)) - (z[y] - max)
            float soma = 0.0f;
            for (int c = 0; c < N_CLASSES; c++) {
                soma += expf(z[c] - maximo);
            }
            acertou[e] = classe == y[e];
            perda[e]   = (double)logf(soma) - (double)(z[y[e]] - maximo);
        }
    }

    // Somas em serie, na ordem dos exemplos
    long   a = 0;
    double s = 0.0;
    for (int e = 0; e < n; e++) {
        a += acertou[e];
        s += perda[e];
    }
    free(h_todas);
    free(acertou);
    free(perda);

    *acertos    = a;
    *soma_perda = s;
}

int salvar_pesos(const Modelo *m, const char *arq)
{
    FILE *f = fopen(arq, "wb");
    if (!f) {
        perror(arq);
        return 1;
    }
    size_t escritos = fwrite(m->pesos, sizeof(float), (size_t)m->n_pesos, f);
    int    erro     = fclose(f) != 0 || escritos != (size_t)m->n_pesos;
    if (erro) {
        fprintf(stderr, "%s: erro ao gravar os pesos\n", arq);
    }
    return erro;
}
