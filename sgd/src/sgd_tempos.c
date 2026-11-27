/* Juncao dos tempos por processo na raiz (MPI_Gather) e escrita do --perfil.
 * Interface em sgd_tempos.h.
 *
 * A struct TemposProcesso vai como MPI_BYTE: funciona porque todos os processos
 * rodam o mesmo binario na mesma arquitetura (como no T3). O nome do no (host)
 * vai junto, com MPI_Get_processor_name, para conferir a distribuicao.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sgd_tempos.h"

void juntar_tempos(const TemposProcesso *meus, const Parametros *p,
                   const char *versao, int threads, long rodadas, Resultado *r)
{
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // Nome do no; zerado antes para o buffer inteiro ir definido no Gather
    char host[MPI_MAX_PROCESSOR_NAME] = { 0 };
    int  tam_host;
    MPI_Get_processor_name(host, &tam_host);

    // So a raiz recebe: um TemposProcesso e um nome de no por processo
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

    // Medias dos processos, para o --csv (o maximo e a distribuicao ficam no perfil)
    double local = 0.0, avalia = 0.0, verifica = 0.0, allreduce = 0.0, troca = 0.0;
    for (int q = 0; q < P; q++) {
        local     += todos[q].t_local;
        avalia    += todos[q].t_avalia;
        verifica  += todos[q].t_verifica;
        allreduce += todos[q].t_allreduce;
        troca     += todos[q].t_troca;
    }
    r->t_local_med     = local / P;
    r->t_avalia_med    = avalia / P;
    r->t_verifica_med  = verifica / P;
    r->t_allreduce_med = allreduce / P;
    r->t_troca_med     = troca / P;

    // --perfil: uma linha por processo, anexada (cabecalho se o arquivo for novo)
    if (p->arq_perfil) {
        FILE *f = fopen(p->arq_perfil, "a");
        if (!f) {
            perror(p->arq_perfil);
        } else {
            if (ftell(f) == 0) {
                fprintf(f, "versao,troca,processos,threads,b,k,rank,host,rodadas,"
                           "t_local,t_avalia,t_verifica,t_allreduce,t_troca\n");
            }
            const char *nome_troca = p->troca == TROCA_GLOBAL ? "global" : "gossip";
            for (int q = 0; q < P; q++) {
                fprintf(f, "%s,%s,%d,%d,%d,%d,%d,%s,%ld,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        versao, nome_troca, P, threads, p->batch, p->passos_locais, q,
                        hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME, rodadas,
                        todos[q].t_local, todos[q].t_avalia, todos[q].t_verifica,
                        todos[q].t_allreduce, todos[q].t_troca);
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
