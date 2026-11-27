/* SPH sequencial: referencia de corretude e base do speedup.
 *
 * E o main do original (sph.c) com a grade de celulas e o criterio de parada
 * das versoes paralelas: em vez de um numero fixo de quadros, roda ate o fluido
 * parar (velocidade RMS < eps, depois de ja ter passado de eps) ou ate
 * --max-passos. Sem MPI e sem OpenMP (gcc), mede com clock_gettime.
 *
 * Cada passo: grade, densidade, aceleracao e leapfrog (o primeiro passo usa o
 * leapfrog_inicio, como no original), depois a energia para o criterio.
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "sph_base.h"
#include "sph_fisica.h"

// Acima disto a simulacao explodiu (a maior velocidade fisica do tanque e ~4 m/s)
#define RMS_LIMITE 10.0

static double agora(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv)
{
    Parametros par;
    if (ler_parametros(argc, argv, &par) != 0) {
        return 1;
    }

    int   n;
    float massa;
    Particula *p = gerar_particulas(&par, &n, &massa);
    Fisica f;
    fisica_preparar(&f, &par, massa);
    Grade g;
    grade_criar(&g, par.h, par.L, 0.0f, par.L);
    printf("serial: %d particulas, cena %s, massa %g\n", n, nome_cena(par.cena), massa);

    long   passo = 0;
    int    moveu = 0, convergiu = 0;
    double rms = 0, t_calculo = 0, t_verifica = 0;
    double t0 = agora();
    while (passo < par.max_passos) {
        double t = agora();
        grade_montar(&g, p, n);
        calcular_densidade(&g, p, 0, n, &f);
        calcular_aceleracao(&g, p, 0, n, &f);
        if (passo == 0) {
            leapfrog_inicio(p, n, &f);
        } else {
            leapfrog_passo(p, n, &f);
        }
        passo++;
        double t1 = agora();
        t_calculo += t1 - t;

        int64_t ruins, soma = soma_v2_quantizada(p, n, &ruins);
        rms = velocidade_rms(soma, n);
        t_verifica += agora() - t1;
        if (ruins > 0 || rms > RMS_LIMITE) {
            fprintf(stderr, "passo %ld: simulacao instavel (passo de tempo grande "
                            "demais?)\n", passo);
            return 1;
        }
        if (par.debug > 0 && passo % par.debug == 0) {
            printf("passo %ld  rms %.5f\n", passo, rms);
        }
        moveu |= rms >= par.eps;
        if (moveu && rms < par.eps) {
            convergiu = 1;
            break;
        }
    }
    double tempo = agora() - t0;

    printf("passos %ld  convergiu %d  rms %.5f  tempo %.3f s (%.3f ms/passo)\n",
           passo, convergiu, rms, tempo, 1e3 * tempo / (double)passo);

    if (par.arq_csv) {
        Resultado r = { 0 };
        r.versao = "serial";
        r.processos = r.threads = r.nos = 1;
        r.n = n;
        r.passos = passo;
        r.convergiu = convergiu;
        r.rms_final = rms;
        r.tempo_total = tempo;
        r.t_local_med = t_calculo;
        r.t_verifica_med = t_verifica;
        r.locais_min = r.locais_max = n;
        gravar_csv(&par, &r);
    }
    if (par.arq_saida) {
        ordenar_por_id(p, n); // ja esta em ordem; mantido por clareza
        gravar_posicoes(par.arq_saida, p, n);
    }

    grade_liberar(&g);
    free(p);
    return 0;
}
