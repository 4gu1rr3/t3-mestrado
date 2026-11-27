/* Juncao dos tempos por processo na raiz (MPI_Gather) e escrita do --perfil.
 * Interface em sph_tempos.h. Adaptado do sgd_tempos.c do SGD.
 *
 * A struct TemposProcesso vai como MPI_BYTE: funciona porque todos os processos
 * rodam o mesmo binario na mesma arquitetura. O nome do no (host) vai junto,
 * com MPI_Get_processor_name, para conferir a distribuicao.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sph_tempos.h"

void juntar_tempos(const TemposProcesso *meus, const Parametros *p, const char *versao,
                   int threads, long passos, Resultado *r)
{
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // Nome do no, zerado antes para o buffer inteiro ir definido no Gather
    char host[MPI_MAX_PROCESSOR_NAME] = { 0 };
    int  tam_host;
    MPI_Get_processor_name(host, &tam_host);

    TemposProcesso *todos = NULL;
    char           *hosts = NULL;
    if (rank == 0) {
        todos = malloc(sizeof(TemposProcesso) * (size_t)P);
        hosts = malloc((size_t)P * MPI_MAX_PROCESSOR_NAME);
        if (!todos || !hosts) {
            fprintf(stderr, "juntar_tempos: sem memoria\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    MPI_Gather(meus, (int)sizeof(TemposProcesso), MPI_BYTE,
               todos, (int)sizeof(TemposProcesso), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        return;
    }

    // Nos distintos: conta cada host na primeira vez que aparece
    r->nos = 0;
    for (int q = 0; q < P; q++) {
        const char *h = hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME;
        int repetido  = 0;
        for (int o = 0; o < q && !repetido; o++) {
            repetido = strcmp(h, hosts + (size_t)o * MPI_MAX_PROCESSOR_NAME) == 0;
        }
        r->nos += !repetido;
    }

    // Medias dos processos e extremos da carga, para o --csv
    double local = 0, verifica = 0, allreduce = 0, troca = 0, fantasmas = 0, kb = 0;
    r->locais_min = r->locais_max = todos[0].locais;
    for (int q = 0; q < P; q++) {
        local     += todos[q].t_local;
        verifica  += todos[q].t_verifica;
        allreduce += todos[q].t_allreduce;
        troca     += todos[q].t_troca;
        fantasmas += todos[q].fantasmas_med;
        kb        += todos[q].kb_por_passo;
        if (todos[q].locais < r->locais_min) r->locais_min = todos[q].locais;
        if (todos[q].locais > r->locais_max) r->locais_max = todos[q].locais;
    }
    r->t_local_med     = local / P;
    r->t_verifica_med  = verifica / P;
    r->t_allreduce_med = allreduce / P;
    r->t_troca_med     = troca / P;
    r->fantasmas_med   = fantasmas / P;
    r->kb_enviados_med = kb / P;

    // --perfil: uma linha por processo, anexada (cabecalho se o arquivo for novo)
    if (p->arq_perfil) {
        FILE *f = fopen(p->arq_perfil, "a");
        if (!f) {
            perror(p->arq_perfil);
        } else {
            if (ftell(f) == 0) {
                fprintf(f, "versao,cena,processos,threads,L,h,rank,host,passos,t_local,"
                           "t_verifica,t_allreduce,t_troca,locais,fantasmas_med,"
                           "kb_por_passo\n");
            }
            for (int q = 0; q < P; q++) {
                fprintf(f, "%s,%s,%d,%d,%g,%g,%d,%s,%ld,%.6f,%.6f,%.6f,%.6f,%d,%.1f,%.3f\n",
                        versao, nome_cena(p->cena), P, threads, p->L, p->h, q,
                        hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME, passos,
                        todos[q].t_local, todos[q].t_verifica, todos[q].t_allreduce,
                        todos[q].t_troca, todos[q].locais, todos[q].fantasmas_med,
                        todos[q].kb_por_passo);
            }
            int erro = ferror(f);
            erro |= fclose(f) != 0;
            if (erro) {
                fprintf(stderr, "%s: erro ao gravar\n", p->arq_perfil);
            }
        }
    }

    free(todos);
    free(hosts);
}
