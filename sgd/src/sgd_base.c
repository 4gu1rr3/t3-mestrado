/* Codigo comum: parametros, gerador aleatorio, embaralhamento, divisao em
 * blocos, amostragem dos minibatches, criterio de parada e CSV. Interface e
 * papel de cada funcao em sgd_base.h.
 */
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sgd_base.h"

static void imprimir_uso(const char *prog, int eh_serial)
{
    fprintf(stderr,
            "uso: %s [opcoes]\n"
            "  -H <int>            neuronios da camada escondida (256)\n"
            "  -b <int>            minibatch global, multiplo de P (576)\n"
            "  -k <int>            passos locais por rodada (2)\n"
            "  -v <int>            rodadas entre verificacoes (10)\n"
            "  --lr <float>        taxa de aprendizado (0.1)\n"
            "  --alvo <float>      acuracia de validacao para parar (0.80)\n"
            "  --eps <float>       divergencia maxima para parar (0.02)\n"
            "  --max-epocas <int>  teto de epocas (30)\n"
            "%s"
            "  --semente <int>     semente (42)\n"
            "  --data <dir>        diretorio do Fashion-MNIST (./data/fashion-mnist)\n"
            "  --csv <arq>         anexa uma linha de resultados\n"
            "%s"
            "  --saida <arq>       grava os pesos finais (float, binario)\n"
            "  --debug             imprime cada verificacao\n",
            prog,
            eh_serial ? "" : "  --troca gossip|global  fase 3 (gossip)\n"
                             "  --estratificar      fatias do treino com as classes na mesma proporcao\n",
            eh_serial ? "" : "  --perfil <arq>      anexa uma linha por processo\n");
}

// Converte s para inteiro >= minimo; devolve 0 se ok
static int ler_int(const char *s, long minimo, long *v)
{
    char *fim;
    errno = 0;
    *v = strtol(s, &fim, 10);
    return errno != 0 || *fim != '\0' || fim == s || *v < minimo || *v > 1000000000L;
}

// Converte s para double > 0 (ou >= 0 se pode_zero); devolve 0 se ok
static int ler_real(const char *s, int pode_zero, double *v)
{
    char *fim;
    errno = 0;
    *v = strtod(s, &fim);
    return errno != 0 || *fim != '\0' || fim == s || !isfinite(*v) ||
           *v < 0.0 || (*v == 0.0 && !pode_zero);
}

int ler_parametros(int argc, char **argv, int eh_serial, Parametros *p)
{
    p->oculta          = 256;
    p->batch           = 576;   // multiplo de 4, 8, 16, 24, 32, 48 e 64
    p->passos_locais   = 2;
    p->intervalo_verif = 10;
    p->lr              = 0.1f;
    p->alvo            = 0.80;  // calibrados na etapa curvas (README)
    p->eps             = 0.02;
    p->max_epocas      = 30;
    p->troca           = TROCA_GOSSIP;
    p->estratificar    = 0;
    p->semente         = 42;
    p->dir_dados       = "./data/fashion-mnist";
    p->arq_csv         = NULL;
    p->arq_perfil      = NULL;
    p->arq_saida       = NULL;
    p->debug           = 0;

    for (int i = 1; i < argc; i++) {
        const char *op  = argv[i];
        const char *val = i + 1 < argc ? argv[i + 1] : NULL;
        long   n;
        double x;
        int    erro = 0;

        if (strcmp(op, "--debug") == 0) {
            p->debug = 1;
            continue;
        }
        if (!eh_serial && strcmp(op, "--estratificar") == 0) {
            p->estratificar = 1;
            continue;
        }
        if (strcmp(op, "-h") == 0 || strcmp(op, "--help") == 0) {
            imprimir_uso(argv[0], eh_serial);
            return 1;
        }
        if (!val) {
            fprintf(stderr, "%s: falta o valor de %s\n", argv[0], op);
            imprimir_uso(argv[0], eh_serial);
            return 1;
        }
        i++;

        if (strcmp(op, "-H") == 0) {
            erro = ler_int(val, 1, &n);
            p->oculta = (int)n;
        } else if (strcmp(op, "-b") == 0) {
            erro = ler_int(val, 1, &n);
            p->batch = (int)n;
        } else if (strcmp(op, "-k") == 0) {
            erro = ler_int(val, 1, &n);
            p->passos_locais = (int)n;
        } else if (strcmp(op, "-v") == 0) {
            erro = ler_int(val, 1, &n);
            p->intervalo_verif = (int)n;
        } else if (strcmp(op, "--lr") == 0) {
            erro = ler_real(val, 0, &x);
            p->lr = (float)x;
        } else if (strcmp(op, "--alvo") == 0) {
            erro = ler_real(val, 1, &x) || x > 1.0;
            p->alvo = x;
        } else if (strcmp(op, "--eps") == 0) {
            erro = ler_real(val, 1, &x);
            p->eps = x;
        } else if (strcmp(op, "--max-epocas") == 0) {
            erro = ler_int(val, 1, &n);
            p->max_epocas = (int)n;
        } else if (strcmp(op, "--semente") == 0) {
            erro = ler_int(val, 0, &n);
            p->semente = (uint64_t)n;
        } else if (strcmp(op, "--data") == 0) {
            p->dir_dados = val;
        } else if (strcmp(op, "--csv") == 0) {
            p->arq_csv = val;
        } else if (strcmp(op, "--saida") == 0) {
            p->arq_saida = val;
        } else if (!eh_serial && strcmp(op, "--troca") == 0) {
            if (strcmp(val, "gossip") == 0) {
                p->troca = TROCA_GOSSIP;
            } else if (strcmp(val, "global") == 0) {
                p->troca = TROCA_GLOBAL;
            } else {
                erro = 1;
            }
        } else if (!eh_serial && strcmp(op, "--perfil") == 0) {
            p->arq_perfil = val;
        } else {
            fprintf(stderr, "%s: opcao desconhecida: %s\n", argv[0], op);
            imprimir_uso(argv[0], eh_serial);
            return 1;
        }

        if (erro) {
            fprintf(stderr, "%s: valor invalido para %s: %s\n", argv[0], op, val);
            return 1;
        }
    }

    if (p->batch > N_TREINO) {
        fprintf(stderr, "%s: -b %d maior que o treino (%d)\n", argv[0], p->batch, N_TREINO);
        return 1;
    }
    return 0;
}

void rng_iniciar(Rng *r, uint64_t semente)
{
    r->estado = semente;
}

uint64_t rng_proximo(Rng *r)
{
    uint64_t z = (r->estado += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double rng_uniforme(Rng *r)
{
    return (rng_proximo(r) >> 11) * (1.0 / 9007199254740992.0);
}

double rng_normal(Rng *r)
{
    double u1 = 1.0 - rng_uniforme(r);
    double u2 = rng_uniforme(r);
    const double DOIS_PI = 6.283185307179586;   // M_PI nao existe com -std=c11
    return sqrt(-2.0 * log(u1)) * cos(DOIS_PI * u2);
}

void embaralhar(int *idx, int n, Rng *r)
{
    // Fisher-Yates (o vies do modulo e de ordem n / 2^64, desprezivel)
    for (int i = n - 1; i > 0; i--) {
        int j   = (int)(rng_proximo(r) % (uint64_t)(i + 1));
        int tmp = idx[i];
        idx[i]  = idx[j];
        idx[j]  = tmp;
    }
}

int bloco_inicio(int n, int P, int rank)
{
    int base = n / P, resto = n % P;
    return rank * base + (rank < resto ? rank : resto);
}

int bloco_tam(int n, int P, int rank)
{
    return n / P + (rank < n % P ? 1 : 0);
}

int amostrador_criar(Amostrador *a, int n, uint64_t semente)
{
    a->n   = n;
    a->pos = 0;
    a->idx = malloc(sizeof(int) * (size_t)n);
    if (!a->idx) {
        return 1;
    }
    for (int i = 0; i < n; i++) {
        a->idx[i] = i;
    }
    rng_iniciar(&a->rng, semente);
    embaralhar(a->idx, n, &a->rng);
    return 0;
}

const int *amostrador_lote(Amostrador *a, int nb)
{
    // Acabou a fatia: a sobra fica de fora e reembaralha (chamador garante nb <= n)
    if (a->pos + nb > a->n) {
        embaralhar(a->idx, a->n, &a->rng);
        a->pos = 0;
    }
    const int *lote = a->idx + a->pos;
    a->pos += nb;
    return lote;
}

void amostrador_liberar(Amostrador *a)
{
    free(a->idx);
    a->idx = NULL;
}

double calcular_epocas(long rodadas, const Parametros *p)
{
    return (double)rodadas * p->passos_locais * p->batch / N_TREINO;
}

int criterio_parada(const Parametros *p, double acc, double divergencia,
                    double epocas, int *convergiu)
{
    *convergiu = acc >= p->alvo && divergencia <= p->eps;
    return *convergiu || epocas >= p->max_epocas;
}

int escrever_csv(const char *arq, const Parametros *p, const Resultado *r)
{
    FILE *f = fopen(arq, "a");
    if (!f) {
        perror(arq);
        return 1;
    }
    if (ftell(f) == 0) {
        fprintf(f, "versao,troca,processos,threads,H,b,k,v,lr,alvo,eps,semente,"
                   "rodadas,epocas,convergiu,acc_valid,acc_teste,divergencia,"
                   "t_leitura,t_distribui,tempo_total,"
                   "t_local_med,t_avalia_med,t_verifica_med,t_allreduce_med,t_troca_med,"
                   "estratificado,nos\n");
    }

    const char *troca = strcmp(r->versao, "serial") == 0 ? "-"
                      : p->troca == TROCA_GLOBAL         ? "global"
                                                         : "gossip";
    fprintf(f, "%s,%s,%d,%d,%d,%d,%d,%d,%g,%g,%g,%llu,"
               "%ld,%.4f,%d,%.6f,%.6f,%.6e,"
               "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d\n",
            r->versao, troca, r->processos, r->threads, p->oculta, p->batch,
            p->passos_locais, p->intervalo_verif, p->lr, p->alvo, p->eps,
            (unsigned long long)p->semente,
            r->rodadas, r->epocas, r->convergiu, r->acc_valid, r->acc_teste,
            r->divergencia, r->t_leitura, r->t_distribui, r->tempo_total,
            r->t_local_med, r->t_avalia_med, r->t_verifica_med, r->t_allreduce_med, r->t_troca_med,
            p->estratificar, r->nos);

    int erro = ferror(f);
    erro |= fclose(f) != 0;
    if (erro) {
        fprintf(stderr, "%s: erro ao gravar\n", arq);
    }
    return erro;
}
