/* Tempos por processo das versoes MPI: cada processo mede as suas tres fases e
 * a raiz junta tudo com MPI_Gather, calcula as medias do CSV e grava o --perfil
 * (uma linha por processo). Formato no README, secao "Medicoes".
 */
#ifndef SGD_TEMPOS_H
#define SGD_TEMPOS_H

#include "sgd_base.h"

typedef struct {
    double t_local;     // fase 1: passos de SGD
    double t_avalia;    // fase 1: avaliacao na fatia da validacao (a cada v rodadas)
    double t_verifica;  // fase 2: Allreduce + criterio de parada
    double t_allreduce; // fase 2: so os dois MPI_Allreduce (parte de t_verifica)
    double t_troca;     // fase 3: Sendrecv (com a espera) + media
} TemposProcesso;

// Coletiva: a raiz junta os tempos de todos, calcula as medias e grava o --perfil
void juntar_tempos(const TemposProcesso *meus, const Parametros *p,
                   const char *versao, int threads, long rodadas, Resultado *r);

#endif
