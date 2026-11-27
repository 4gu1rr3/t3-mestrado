/* Funcoes comuns as versoes do SPH. Interface em sph_base.h.
 *
 * ler_parametros segue original/params.c (mesmas letras e padroes para a
 * fisica: -s, -t, -d, -k, -v, -g) e acrescenta as opcoes longas das versoes
 * paralelas. As opcoes de saida de quadros do original (-o, -F, -f) nao existem
 * aqui: o tamanho da execucao e definido pelo criterio de parada.
 */
#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sph_base.h"

static void padroes(Parametros *p)
{
    memset(p, 0, sizeof(*p));
    // Fisica: padroes do original (params.c, default_params), menos o dt: o
    // original usa 1e-4 e roda quadros fixos, e aqui a execucao vai ate o fluido
    // parar, o que levaria ~40 mil passos. Com h = 0,05, 1e-3 e estavel e 2e-3 nao.
    p->dt   = 1e-3f;
    p->h    = 5e-2f;
    p->rho0 = 1000.0f;
    p->k    = 1e3f;
    p->mu   = 0.1f;
    p->g    = 9.8f;
    // Novos
    p->razao      = 1.3f;
    p->L          = 1.0f;
    p->cena       = CENA_TANQUE;
    p->eps        = 0.05;
    p->max_passos = 100000;
}

const char *nome_cena(Cena c)
{
    switch (c) {
    case CENA_CAIXA: return "caixa";
    case CENA_GOTA:  return "gota";
    default:         return "tanque";
    }
}

static void uso(const char *prog)
{
    Parametros p;
    padroes(&p);
    fprintf(stderr,
            "uso: %s [opcoes]\n"
            "Fisica (como no original):\n"
            "  -s <float>  raio de interacao h (%g)\n"
            "  -t <float>  passo de tempo (%g)\n"
            "  -d <float>  densidade de referencia (%g)\n"
            "  -k <float>  modulo volumetrico (%g)\n"
            "  -v <float>  viscosidade (%g)\n"
            "  -g <float>  gravidade (%g)\n"
            "Geometria:\n"
            "  --razao <float>       h / espacamento inicial; controla as vizinhas\n"
            "                        por particula, ou seja, a carga de calculo (%g)\n"
            "  -L, --comprimento <f> comprimento do dominio em z (%g)\n"
            "  --cena <nome>         tanque, caixa ou gota (%s)\n"
            "Parada:\n"
            "  --eps <float>         velocidade RMS (m/s) que indica fluido parado (%g)\n"
            "  --max-passos <int>    limite de passos (%ld)\n"
            "Saidas:\n"
            "  --csv <arq>           anexa uma linha de resultado\n"
            "  --perfil <arq>        tempos por processo (versoes MPI)\n"
            "  --saida <arq>         posicoes finais (binario, ordem de id)\n"
            "  --debug <int>         imprime o estado a cada n passos\n",
            prog, p.h, p.dt, p.rho0, p.k, p.mu, p.g, p.razao, p.L,
            nome_cena(p.cena), p.eps, p.max_passos);
}

int ler_parametros(int argc, char **argv, Parametros *p)
{
    enum { OPT_RAZAO = 256, OPT_CENA, OPT_EPS, OPT_MAX_PASSOS, OPT_CSV, OPT_PERFIL,
           OPT_SAIDA, OPT_DEBUG };
    static const struct option longas[] = {
        { "razao",       required_argument, 0, OPT_RAZAO },
        { "comprimento", required_argument, 0, 'L' },
        { "cena",        required_argument, 0, OPT_CENA },
        { "eps",         required_argument, 0, OPT_EPS },
        { "max-passos",  required_argument, 0, OPT_MAX_PASSOS },
        { "csv",         required_argument, 0, OPT_CSV },
        { "perfil",      required_argument, 0, OPT_PERFIL },
        { "saida",       required_argument, 0, OPT_SAIDA },
        { "debug",       required_argument, 0, OPT_DEBUG },
        { "help",        no_argument,       0, 'h' },
        { 0, 0, 0, 0 }
    };

    padroes(p);
    int c;
    while ((c = getopt_long(argc, argv, "hs:t:d:k:v:g:L:", longas, NULL)) != -1) {
        switch (c) {
        case 's': p->h    = (float)atof(optarg); break;
        case 't': p->dt   = (float)atof(optarg); break;
        case 'd': p->rho0 = (float)atof(optarg); break;
        case 'k': p->k    = (float)atof(optarg); break;
        case 'v': p->mu   = (float)atof(optarg); break;
        case 'g': p->g    = (float)atof(optarg); break;
        case 'L': p->L    = (float)atof(optarg); break;
        case OPT_RAZAO:      p->razao      = (float)atof(optarg); break;
        case OPT_EPS:        p->eps        = atof(optarg); break;
        case OPT_MAX_PASSOS: p->max_passos = atol(optarg); break;
        case OPT_CSV:        p->arq_csv    = optarg; break;
        case OPT_PERFIL:     p->arq_perfil = optarg; break;
        case OPT_SAIDA:      p->arq_saida  = optarg; break;
        case OPT_DEBUG:      p->debug      = atoi(optarg); break;
        case OPT_CENA:
            if (strcmp(optarg, "tanque") == 0)      p->cena = CENA_TANQUE;
            else if (strcmp(optarg, "caixa") == 0)  p->cena = CENA_CAIXA;
            else if (strcmp(optarg, "gota") == 0)   p->cena = CENA_GOTA;
            else {
                fprintf(stderr, "cena desconhecida: %s\n", optarg);
                return 1;
            }
            break;
        default:
            uso(argv[0]);
            return 1;
        }
    }
    if (p->h <= 0 || p->dt <= 0 || p->razao <= 0 || p->L < p->h || p->max_passos < 1) {
        fprintf(stderr, "parametros invalidos (h, dt e razao > 0; L >= h; max-passos >= 1)\n");
        return 1;
    }
    return 0;
}

int64_t soma_v2_quantizada(const Particula *p, int n, int64_t *invalidas)
{
    int64_t soma = 0, ruins = 0;
    // Soma inteira: a reducao do OpenMP e exata (nao e soma de ponto flutuante)
    #pragma omp parallel for reduction(+ : soma, ruins) schedule(static)
    for (int i = 0; i < n; i++) {
        double v2 = (double)p[i].v[0] * p[i].v[0] + (double)p[i].v[1] * p[i].v[1]
                  + (double)p[i].v[2] * p[i].v[2];
        if (!isfinite(v2) || v2 > 1e9) {
            ruins++;
        } else {
            soma += (int64_t)llround(v2 * 1e9);
        }
    }
    *invalidas = ruins;
    return soma;
}

double velocidade_rms(int64_t soma, int n_total)
{
    return sqrt((double)soma * 1e-9 / (double)n_total);
}

static int compara_id(const void *a, const void *b)
{
    int32_t x = ((const Particula *)a)->id, y = ((const Particula *)b)->id;
    return (x > y) - (x < y);
}

void ordenar_por_id(Particula *p, int n)
{
    qsort(p, (size_t)n, sizeof(Particula), compara_id);
}

int gravar_posicoes(const char *arq, const Particula *p, int n)
{
    FILE *f = fopen(arq, "wb");
    if (!f) {
        perror(arq);
        return 1;
    }
    int erro = 0;
    for (int i = 0; i < n && !erro; i++) {
        erro = fwrite(p[i].x, sizeof(float), 3, f) != 3;
    }
    erro |= fclose(f) != 0;
    if (erro) {
        fprintf(stderr, "%s: erro ao gravar\n", arq);
    }
    return erro;
}

void gravar_csv(const Parametros *p, const Resultado *r)
{
    FILE *f = fopen(p->arq_csv, "a");
    if (!f) {
        perror(p->arq_csv);
        return;
    }
    if (ftell(f) == 0) {
        fprintf(f, "versao,cena,processos,threads,nos,n,h,razao,L,dt,eps,passos,convergiu,"
                   "rms_final,tempo_total,t_local_med,t_verifica_med,t_allreduce_med,"
                   "t_troca_med,locais_min,locais_max,fantasmas_med,kb_enviados_med\n");
    }
    fprintf(f, "%s,%s,%d,%d,%d,%d,%g,%g,%g,%g,%g,%ld,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
               "%d,%d,%.1f,%.3f\n",
            r->versao, nome_cena(p->cena), r->processos, r->threads, r->nos, r->n,
            p->h, p->razao, p->L, p->dt, p->eps, r->passos, r->convergiu, r->rms_final,
            r->tempo_total, r->t_local_med, r->t_verifica_med, r->t_allreduce_med,
            r->t_troca_med, r->locais_min, r->locais_max, r->fantasmas_med,
            r->kb_enviados_med);
    int erro = ferror(f);
    erro |= fclose(f) != 0;
    if (erro) {
        fprintf(stderr, "%s: erro ao gravar\n", p->arq_csv);
    }
}
